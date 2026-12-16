/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/joint_mapping/joint_mapping.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace isaac::os {
namespace {
bool contains_unknown_joint(const std::vector<std::string>& order,
                            const std::vector<std::string>& joints) {
  return std::ranges::any_of(joints, [&order](const auto& joint) {
    return std::ranges::find(order, joint) == order.end();
  });
}

bool is_valid_gain(double value) {
  return std::isfinite(value) && value >= std::numeric_limits<float>::lowest() &&
         value <= std::numeric_limits<float>::max();
}

holoscan::expected<void, holoscan::Error> invalid(std::string message) {
  return holoscan::make_unexpected(
      holoscan::Error{holoscan::ErrorCode::kInvalidArgument, std::move(message)});
}

std::optional<std::string_view> find_duplicate_joint(const std::vector<std::string>& order) {
  std::unordered_set<std::string_view> names;
  for (const auto& joint : order) {
    if (!names.insert(joint).second) return joint;
  }
  return std::nullopt;
}

holoscan::expected<void, holoscan::Error> validate_joint_orders(
    const std::vector<std::string>& state_order, const std::vector<std::string>& action_order,
    const std::string& name) {
  if (const auto joint = find_duplicate_joint(state_order)) {
    return invalid("The " + name + " state joint order repeats joint '" + std::string{*joint} +
                   "'. Each joint must appear only once.");
  }
  if (const auto joint = find_duplicate_joint(action_order)) {
    return invalid("The " + name + " action joint order repeats joint '" + std::string{*joint} +
                   "'. Each joint must appear only once.");
  }
  return {};
}
}  // namespace

holoscan::expected<void, holoscan::Error> validate_joint_groups(
    const std::vector<std::string>& state_order, const JointGroups& state_groups,
    const std::vector<std::string>& action_order, const JointGroups& action_groups,
    const JointGains& kp, const JointGains& kd, std::string_view context_name) {
  const std::string name{context_name};
  for (const auto& [group, joints] : state_groups) {
    if (group.empty() || joints.empty())
      return invalid("Each " + name + " state group must contain at least one joint.");
    if (contains_unknown_joint(state_order, joints))
      return invalid("A " + name + " state group contains an unknown SDK joint.");
  }
  for (const auto& [group, joints] : action_groups) {
    if (group.empty() || joints.empty())
      return invalid("Each " + name + " action group must contain at least one joint.");
    if (contains_unknown_joint(action_order, joints))
      return invalid("A " + name + " action group contains an unknown output joint.");
    for (const auto* gains : {&kp, &kd}) {
      const auto values = gains->find(group);
      if (values == gains->end()) continue;
      if (values->second.size() != 1U && values->second.size() != joints.size())
        return invalid(name + " gains must contain one value or one value per group joint.");
      if (!std::ranges::all_of(values->second, is_valid_gain))
        return invalid(name + " gains must be finite values representable as float32.");
    }
  }
  return validate_joint_orders(state_order, action_order, name);
}

JointIndices resolve_joint_indices(const std::vector<std::string>& order,
                                   const JointGroups& groups) {
  if (order.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("The robot joint count exceeds the supported index range.");
  std::unordered_map<std::string, int> rows;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (!rows.try_emplace(order[i], static_cast<int>(i)).second) {
      throw std::invalid_argument("The robot joint order repeats joint '" + order[i] +
                                  "'. Each joint must appear only once.");
    }
  }
  JointIndices result;
  for (const auto& [group, joints] : groups) {
    auto& indices = result[group];
    for (const auto& joint : joints) {
      const auto row = rows.find(joint);
      if (row == rows.end())
        throw std::invalid_argument("Joint group '" + group + "' names unknown joint '" + joint +
                                    "'.");
      indices.push_back(row->second);
    }
  }
  return result;
}

std::vector<float> expand_joint_gains(std::size_t joint_count, const JointIndices& indices,
                                      const JointGains& gains) {
  std::vector<float> result(joint_count);
  for (const auto& [group, values] : gains) {
    const auto mapped = indices.find(group);
    if (mapped == indices.end()) continue;
    const auto& rows = mapped->second;
    if (values.size() != 1 && values.size() != rows.size())
      throw std::invalid_argument("Supply one gain or one per joint for group '" + group + "'.");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      result.at(static_cast<std::size_t>(rows[i])) =
          static_cast<float>(values[values.size() == 1 ? 0 : i]);
    }
  }
  return result;
}

}  // namespace isaac::os
