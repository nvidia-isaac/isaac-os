/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_FRAME_DECODING_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_FRAME_DECODING_H

#include <wuji_sdk.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "operators/wuji_hands/wuji_hands_sdk.h"

namespace isaac::os::wuji_hands {

static_assert(WUJI_HAND_2_JOINT_COUNT == kJointsPerHand,
              "The Wuji SDK must describe a 20-joint Wuji Hand 2.");

/// Every joint of one hand, as a bit per dense joint index.
inline constexpr std::uint32_t kAllJointsOnline = (1U << kJointsPerHand) - 1U;

/// Maps a firmware node id to the SDK's dense joint index.
///
/// Node ids are 1-based: joints sit at 1 to 24, four per bus, and every multiple of 5 is a
/// non-joint bus slot. Verified on a physical Wuji Hand 2 Beta 2 with SDK 2026.8.17.
[[nodiscard]] inline std::optional<std::size_t> dense_index_from_node_id(std::uint8_t node_id) {
  const std::size_t bus = node_id / 5U;
  const std::size_t slot = node_id % 5U;
  if (bus >= 5U || slot == 0U) {
    return std::nullopt;
  }
  return bus * 4U + slot - 1U;
}

/// Decodes a joint state frame into `state` only if it holds every joint exactly once, with
/// finite values. Frames list only the joints online at the time, keyed by node id.
[[nodiscard]] inline bool decode_joint_state_frame(const WujiJointStateFrame& frame,
                                                   HandJoints& state) {
  if (frame.num_joints != kJointsPerHand || frame.joints_len != kJointsPerHand ||
      frame.joints == nullptr) {
    return false;
  }
  HandJoints candidate{};
  std::uint32_t seen = 0U;
  for (std::size_t entry = 0; entry < frame.joints_len; ++entry) {
    const WujiJointStateEntry& joint = frame.joints[entry];
    const std::optional<std::size_t> index = dense_index_from_node_id(joint.nid);
    if (!index || (seen & (1U << *index)) != 0U || !std::isfinite(joint.position) ||
        !std::isfinite(joint.velocity) || !std::isfinite(joint.effort)) {
      return false;
    }
    seen |= 1U << *index;
    candidate.position[*index] = joint.position;
    candidate.velocity[*index] = joint.velocity;
    candidate.effort[*index] = joint.effort;
  }
  if (seen != kAllJointsOnline) {
    return false;
  }
  state = candidate;
  return true;
}

}  // namespace isaac::os::wuji_hands

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_FRAME_DECODING_H
