/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "operators/wuji_hands/wuji_frame_decoding.h"

namespace isaac::os::wuji_hands {
namespace {

/// Every joint's node id, in a shuffled order, with values that identify the joint.
std::vector<WujiJointStateEntry> all_joints() {
  std::vector<WujiJointStateEntry> entries;
  for (std::uint8_t node_id = 24U; node_id >= 1U; --node_id) {
    if (const auto index = dense_index_from_node_id(node_id); index.has_value()) {
      const auto value = static_cast<float>(*index);
      entries.push_back(
          {.nid = node_id, .position = value, .velocity = -value, .effort = 2 * value});
    }
  }
  return entries;
}

WujiJointStateFrame frame_of(std::vector<WujiJointStateEntry>& entries) {
  WujiJointStateFrame frame{};
  frame.num_joints = static_cast<std::uint8_t>(entries.size());
  frame.joints = entries.data();
  frame.joints_len = entries.size();
  return frame;
}

TEST(WujiFrameDecoding, MapsNodeIdsToDenseJoints) {
  EXPECT_EQ(dense_index_from_node_id(1U), 0U);
  EXPECT_EQ(dense_index_from_node_id(4U), 3U);
  EXPECT_EQ(dense_index_from_node_id(6U), 4U);
  EXPECT_EQ(dense_index_from_node_id(24U), 19U);
  for (const std::uint8_t reserved : {0U, 5U, 10U, 15U, 20U, 25U, 26U}) {
    EXPECT_FALSE(dense_index_from_node_id(reserved)) << static_cast<int>(reserved);
  }
}

TEST(WujiFrameDecoding, DecodesACompleteFrameRegardlessOfEntryOrder) {
  std::vector<WujiJointStateEntry> entries = all_joints();
  ASSERT_EQ(entries.size(), kJointsPerHand);
  HandJoints state{};
  ASSERT_TRUE(decode_joint_state_frame(frame_of(entries), state));
  for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
    EXPECT_FLOAT_EQ(state.position[joint], static_cast<float>(joint));
    EXPECT_FLOAT_EQ(state.velocity[joint], -static_cast<float>(joint));
    EXPECT_FLOAT_EQ(state.effort[joint], 2.0F * static_cast<float>(joint));
  }
}

TEST(WujiFrameDecoding, RejectsIncompleteOrInvalidFrames) {
  HandJoints state{};
  state.position.fill(7.0F);

  std::vector<WujiJointStateEntry> missing = all_joints();
  missing.pop_back();
  EXPECT_FALSE(decode_joint_state_frame(frame_of(missing), state));

  std::vector<WujiJointStateEntry> duplicated = all_joints();
  duplicated.back().nid = duplicated.front().nid;
  EXPECT_FALSE(decode_joint_state_frame(frame_of(duplicated), state));

  std::vector<WujiJointStateEntry> reserved = all_joints();
  reserved.back().nid = 10U;
  EXPECT_FALSE(decode_joint_state_frame(frame_of(reserved), state));

  std::vector<WujiJointStateEntry> not_finite = all_joints();
  not_finite.front().velocity = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(decode_joint_state_frame(frame_of(not_finite), state));

  // A rejected frame leaves the previous state untouched.
  EXPECT_FLOAT_EQ(state.position[0], 7.0F);
}

}  // namespace
}  // namespace isaac::os::wuji_hands
