/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/joint_mapping/joint_mapping.h"

namespace isaac::os {

namespace {
const std::vector<std::string> kJointOrder{"elbow", "wrist"};
const JointGroups kJointGroups{{"arm", {"wrist", "elbow"}}};
}  // namespace

TEST(JointMapping, AcceptsScalarPerJointAndOmittedGains) {
  EXPECT_TRUE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups,
                                    {{"arm", {10.0}}}, {{"arm", {1.0, 2.0}}}, "test model"));
  EXPECT_TRUE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, {}, {},
                                    "test model"));
}

TEST(JointMapping, RejectsUnknownStateAndActionJoints) {
  const JointGroups unknown{{"arm", {"missing"}}};
  EXPECT_FALSE(
      validate_joint_groups(kJointOrder, unknown, kJointOrder, kJointGroups, {}, {}, "test model"));
  EXPECT_FALSE(
      validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, unknown, {}, {}, "test model"));
}

TEST(JointMapping, RejectsUnnamedAndEmptyStateAndActionGroups) {
  for (const JointGroups groups : {JointGroups{{"", {"elbow"}}}, JointGroups{{"arm", {}}}}) {
    EXPECT_FALSE(validate_joint_groups(kJointOrder, groups, kJointOrder, kJointGroups, {}, {},
                                       "test model"));
    EXPECT_FALSE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, groups, {}, {},
                                       "test model"));
  }
}

TEST(JointMapping, RejectsIncorrectGainLengthsForEitherGain) {
  for (const std::vector<double> values :
       {std::vector<double>{}, std::vector<double>{1.0, 2.0, 3.0}}) {
    const JointGains gains{{"arm", values}};
    EXPECT_FALSE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, gains,
                                       {}, "test model"));
    EXPECT_FALSE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, {},
                                       gains, "test model"));
  }
}

TEST(JointMapping, RejectsNonfiniteAndOutOfFloatRangeGains) {
  const double limit = std::numeric_limits<float>::max();
  for (const double value :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::nextafter(limit, std::numeric_limits<double>::infinity()),
        std::nextafter(-limit, -std::numeric_limits<double>::infinity())}) {
    SCOPED_TRACE(value);
    const JointGains gains{{"arm", {0.0, value}}};
    EXPECT_FALSE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, gains,
                                       {}, "test model"));
    EXPECT_FALSE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, {},
                                       gains, "test model"));
  }
}

TEST(JointMapping, AcceptsExactFloatLimitsAndIgnoresUnmappedGainGroups) {
  const double limit = std::numeric_limits<float>::max();
  const JointGains gains{{"arm", {-limit, limit}},
                         {"unused", {std::numeric_limits<double>::quiet_NaN()}}};
  EXPECT_TRUE(validate_joint_groups(kJointOrder, kJointGroups, kJointOrder, kJointGroups, gains,
                                    gains, "test model"));
  const auto indices = resolve_joint_indices(kJointOrder, kJointGroups);
  EXPECT_EQ(expand_joint_gains(kJointOrder.size(), indices, gains),
            (std::vector<float>{static_cast<float>(limit), static_cast<float>(-limit)}));
}

TEST(JointMapping, PreservesModelOrderAndScattersGainsToSparseRobotRows) {
  const std::vector<std::string> robot{"wrist", "elbow", "hip", "thumb", "index"};
  const JointGroups groups{{"arm", {"elbow", "wrist"}}, {"hand", {"index", "thumb"}}};
  const auto indices = resolve_joint_indices(robot, groups);
  EXPECT_EQ(indices.at("arm"), (std::vector<int>{1, 0}));
  EXPECT_EQ(indices.at("hand"), (std::vector<int>{4, 3}));
  EXPECT_EQ(expand_joint_gains(robot.size(), indices, {{"arm", {20.0, 5.0}}, {"hand", {2.0}}}),
            (std::vector<float>{5.0F, 20.0F, 0.0F, 2.0F, 2.0F}));
}

TEST(JointMapping, RejectsDuplicateStateOrderNamesEvenWithoutGroups) {
  const std::vector<std::string> order{"elbow", "wrist", "elbow"};
  const auto result = validate_joint_groups(order, {}, kJointOrder, {}, {}, {}, "test model");
  ASSERT_FALSE(result);
  EXPECT_NE(result.error().message.find("state"), std::string::npos);
  EXPECT_NE(result.error().message.find("elbow"), std::string::npos);
}

TEST(JointMapping, RejectsDuplicateActionOrderNamesEvenWithoutGroups) {
  const std::vector<std::string> order{"elbow", "wrist", "elbow"};
  const auto result = validate_joint_groups(kJointOrder, {}, order, {}, {}, {}, "test model");
  ASSERT_FALSE(result);
  EXPECT_NE(result.error().message.find("action"), std::string::npos);
  EXPECT_NE(result.error().message.find("elbow"), std::string::npos);
}

TEST(JointMapping, RejectsAmbiguousRobotOrdersForDirectResolution) {
  const std::vector<std::string> order{"a", "b", "a"};
  const JointGroups groups{{"arm", {"a", "b"}}};
  EXPECT_THROW(static_cast<void>(resolve_joint_indices(order, groups)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(resolve_joint_indices(order, {})), std::invalid_argument);
}

TEST(JointMapping, AllowsSharedAndRepeatedGroupMembershipWithUniqueOrders) {
  const JointGroups groups{{"arm", {"wrist", "elbow", "wrist"}}, {"hand", {"wrist"}}};
  EXPECT_TRUE(
      validate_joint_groups(kJointOrder, groups, kJointOrder, groups, {}, {}, "test model"));
  const auto indices = resolve_joint_indices(kJointOrder, groups);
  EXPECT_EQ(indices.at("arm"), (std::vector<int>{1, 0, 1}));
  EXPECT_EQ(indices.at("hand"), (std::vector<int>{1}));
}

}  // namespace isaac::os
