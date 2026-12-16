/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_JOINT_MAPPING_JOINT_MAPPING_H
#define ISAAC_OS_COMMON_JOINT_MAPPING_JOINT_MAPPING_H

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace isaac::os {

using JointGroups = std::map<std::string, std::vector<std::string>>;
using JointIndices = std::map<std::string, std::vector<int>>;
using JointGains = std::map<std::string, std::vector<double>>;

/// Validate state groups, then action groups and their proportional and derivative gains.
/// Each group must have a nonempty name and at least one joint.
/// Every listed joint must occur in its corresponding order.
/// Empty group maps, repeated group members, and overlapping groups are allowed.
/// Gains for an action group are optional. Supplied gains must have one value or one per joint.
/// Each gain must be finite and within the float32 range. Gains for unknown groups are ignored.
/// After these checks, reject repeated names within either robot joint order, even without groups.
/// The same joint may occur in both the state order and the action order.
/// The context name labels error messages. Return the first error, or success with no value.
[[nodiscard]] holoscan::expected<void, holoscan::Error> validate_joint_groups(
    const std::vector<std::string>& state_order, const JointGroups& state_groups,
    const std::vector<std::string>& action_order, const JointGroups& action_groups,
    const JointGains& kp, const JointGains& kd, std::string_view context_name);

/// Resolve indices while preserving each group's listed joint order.
/// The robot joint order must have unique names. Throw std::invalid_argument for a repeated name,
/// an unknown group joint, or an order whose size exceeds the int index range.
[[nodiscard]] JointIndices resolve_joint_indices(const std::vector<std::string>& order,
                                                 const JointGroups& groups);

/// Expand scalar or per-joint gains into robot joint order. Unmapped joints receive zero.
/// Ignore gain groups absent from the index map. Later assignments to the same joint win:
/// groups follow gain-map key order, and entries follow their listed index order.
/// Call validate_joint_groups first to check numeric gain values. This function checks only
/// mapped gain lengths and index bounds. It throws std::invalid_argument for a mismatched gain
/// length and std::out_of_range for an index outside [0, joint_count).
[[nodiscard]] std::vector<float> expand_joint_gains(std::size_t joint_count,
                                                    const JointIndices& indices,
                                                    const JointGains& gains);

}  // namespace isaac::os

#endif  // ISAAC_OS_COMMON_JOINT_MAPPING_JOINT_MAPPING_H
