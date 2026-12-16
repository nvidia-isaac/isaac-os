/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "joint_command_cpu_schema_traits.h"
#include "joint_state_cpu_schema_traits.h"
#include "operators/joint_layout/joint_layout_ops.h"

namespace isaac::os::ops {
namespace {

isaac::JointStateCpuT state(std::vector<float> position, std::vector<float> velocity) {
  isaac::JointStateCpuT result;
  result.position = std::move(position);
  result.velocity = std::move(velocity);
  return result;
}

isaac::JointCommandCpuT command(std::vector<float> position) {
  isaac::JointCommandCpuT result;
  const std::size_t count = position.size();
  result.position = std::move(position);
  result.velocity.assign(count, 0.5F);
  result.effort.assign(count, 0.25F);
  result.kp.assign(count, 60.0F);
  result.kd.assign(count, 1.0F);
  return result;
}

TEST(JointLayout, JoinsTheHandsAfterTheBody) {
  auto body = state({1.0F, 2.0F}, {0.1F, 0.2F});
  body.effort = {5.0F, 6.0F};
  auto hands = state({3.0F, 4.0F, 5.0F}, {0.3F, 0.4F, 0.5F});

  auto joined = join_joint_states(body, hands, 2U, 3U);

  ASSERT_TRUE(joined);
  EXPECT_EQ(joined->position, (std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F}));
  EXPECT_EQ(joined->velocity, (std::vector<float>{0.1F, 0.2F, 0.3F, 0.4F, 0.5F}));
  // Effort is joined only when both halves carry it.
  EXPECT_TRUE(joined->effort.empty());
}

TEST(JointLayout, RefusesStatesOfTheWrongSize) {
  const auto body = state({1.0F, 2.0F}, {0.1F, 0.2F});
  EXPECT_FALSE(join_joint_states(body, state({3.0F}, {0.3F}), 2U, 3U));
  EXPECT_FALSE(join_joint_states(state({1.0F}, {0.1F, 0.2F}), state({3.0F}, {0.3F}), 2U, 1U));
}

TEST(JointLayout, ExtendsACommandWithAHeldTail) {
  auto extended = extend_joint_command(command({1.0F, 2.0F}), 2U, 3U, 0.0F, 3.0F, 0.1F);

  ASSERT_TRUE(extended);
  EXPECT_EQ(extended->position, (std::vector<float>{1.0F, 2.0F, 0.0F, 0.0F, 0.0F}));
  EXPECT_EQ(extended->velocity, (std::vector<float>{0.5F, 0.5F, 0.0F, 0.0F, 0.0F}));
  EXPECT_EQ(extended->effort, (std::vector<float>{0.25F, 0.25F, 0.0F, 0.0F, 0.0F}));
  EXPECT_EQ(extended->kp, (std::vector<float>{60.0F, 60.0F, 3.0F, 3.0F, 3.0F}));
  EXPECT_EQ(extended->kd, (std::vector<float>{1.0F, 1.0F, 0.1F, 0.1F, 0.1F}));
  EXPECT_FALSE(extend_joint_command(command({1.0F}), 2U, 3U, 0.0F, 3.0F, 0.1F));
}

TEST(JointLayout, SplitsACommandIntoBodyAndHands) {
  auto parts = split_joint_command(command({1.0F, 2.0F, 3.0F}), 1U, 2U);

  ASSERT_TRUE(parts);
  EXPECT_EQ(parts->first.position, (std::vector<float>{1.0F}));
  EXPECT_EQ(parts->first.kp, (std::vector<float>{60.0F}));
  EXPECT_EQ(parts->second.position, (std::vector<float>{2.0F, 3.0F}));
  EXPECT_EQ(parts->second.kd, (std::vector<float>{1.0F, 1.0F}));
  EXPECT_EQ(parts->second.velocity.size(), 2U);
  EXPECT_EQ(parts->second.effort.size(), 2U);
  EXPECT_FALSE(split_joint_command(command({1.0F, 2.0F}), 1U, 2U));
}

TEST(JointLayout, RejectsOverflowingSplitCounts) {
  constexpr auto max_count = std::numeric_limits<std::size_t>::max();
  const auto empty = command({});

  EXPECT_FALSE(split_joint_command(empty, max_count, 1U));
  EXPECT_FALSE(split_joint_command(empty, 1U, max_count));
  EXPECT_FALSE(split_joint_command(empty, max_count, max_count));
  EXPECT_FALSE(split_joint_command(empty, max_count, 0U));
  EXPECT_FALSE(split_joint_command(empty, 0U, max_count));
}

TEST(JointLayout, AcceptsEmptyAndOneSidedSplits) {
  const auto empty = split_joint_command(command({}), 0U, 0U);
  ASSERT_TRUE(empty);
  EXPECT_TRUE(empty->first.position.empty());
  EXPECT_TRUE(empty->second.position.empty());

  const auto body_only = split_joint_command(command({1.0F, 2.0F}), 2U, 0U);
  ASSERT_TRUE(body_only);
  EXPECT_EQ(body_only->first.position, (std::vector<float>{1.0F, 2.0F}));
  EXPECT_TRUE(body_only->second.position.empty());

  const auto hands_only = split_joint_command(command({1.0F, 2.0F}), 0U, 2U);
  ASSERT_TRUE(hands_only);
  EXPECT_TRUE(hands_only->first.position.empty());
  EXPECT_EQ(hands_only->second.position, (std::vector<float>{1.0F, 2.0F}));
}

}  // namespace
}  // namespace isaac::os::ops
