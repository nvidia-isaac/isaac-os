/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_JOINTS_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_JOINTS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace isaac::os::wuji_hands {

inline constexpr std::size_t kJointsPerHand = 20U;
inline constexpr std::size_t kHandCount = 2U;
/// Joints of both hands: the left hand's 20, then the right hand's 20.
inline constexpr std::size_t kHandJointCount = kJointsPerHand * kHandCount;

enum class HandSide : std::uint8_t {
  kLeft = 0U,
  kRight = 1U,
};

inline constexpr std::array<HandSide, kHandCount> kHandSides{HandSide::kLeft, HandSide::kRight};

[[nodiscard]] constexpr std::string_view hand_name(HandSide side) {
  return side == HandSide::kLeft ? "left" : "right";
}

/// The open pose every hand joint holds, in radians, and its MIT gains. They match the open pose
/// and gains in operators/start_up/config/wuji_hands_start_up.yaml.
inline constexpr float kOpenHoldPosition = 0.0F;
inline constexpr float kOpenHoldKp = 5.0F;
inline constexpr float kOpenHoldKd = 0.1F;

/// Joint names of both hands in the order every hand state and command on the graph uses.
///
/// Within a hand, joints follow the SDK's dense joint order (thumb, index, middle, ring, pinky;
/// four joints each).

inline constexpr std::array<std::string_view, kHandJointCount> kHandJointNames{
    "l_thumb_cmc_flex",
    "l_thumb_cmc_abd",
    "l_thumb_mcp",
    "l_thumb_ip",
    "l_index_finger_mcp_flex",
    "l_index_finger_mcp_abd",
    "l_index_finger_pip",
    "l_index_finger_dip",
    "l_middle_finger_mcp_flex",
    "l_middle_finger_mcp_abd",
    "l_middle_finger_pip",
    "l_middle_finger_dip",
    "l_ring_finger_mcp_flex",
    "l_ring_finger_mcp_abd",
    "l_ring_finger_pip",
    "l_ring_finger_dip",
    "l_pinky_mcp_flex",
    "l_pinky_mcp_abd",
    "l_pinky_pip",
    "l_pinky_dip",
    "r_thumb_cmc_flex",
    "r_thumb_cmc_abd",
    "r_thumb_mcp",
    "r_thumb_ip",
    "r_index_finger_mcp_flex",
    "r_index_finger_mcp_abd",
    "r_index_finger_pip",
    "r_index_finger_dip",
    "r_middle_finger_mcp_flex",
    "r_middle_finger_mcp_abd",
    "r_middle_finger_pip",
    "r_middle_finger_dip",
    "r_ring_finger_mcp_flex",
    "r_ring_finger_mcp_abd",
    "r_ring_finger_pip",
    "r_ring_finger_dip",
    "r_pinky_mcp_flex",
    "r_pinky_mcp_abd",
    "r_pinky_pip",
    "r_pinky_dip",
};

/// Position of a hand's first joint in kHandJointNames.
[[nodiscard]] constexpr std::size_t first_joint(HandSide side) {
  return static_cast<std::size_t>(side) * kJointsPerHand;
}

}  // namespace isaac::os::wuji_hands

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_JOINTS_H
