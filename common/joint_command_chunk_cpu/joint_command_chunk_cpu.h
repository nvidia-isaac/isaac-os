/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_JOINT_COMMAND_CHUNK_CPU_JOINT_COMMAND_CHUNK_CPU_H
#define ISAAC_OS_COMMON_JOINT_COMMAND_CHUNK_CPU_JOINT_COMMAND_CHUNK_CPU_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

#include "joint_command_chunk_cpu_generated.h"

namespace isaac::os {

[[nodiscard]] inline holoscan::expected<isaac::JointCommandChunkCpuT, holoscan::Error>
make_joint_command_chunk_cpu(std::span<const float> position, std::span<const float> effort,
                             std::span<const float> kp, std::span<const float> kd,
                             std::uint32_t joint_count, std::uint32_t action_count,
                             std::int64_t image_capture_time_ns) {
  if (joint_count == 0U || action_count == 0U ||
      joint_count > std::numeric_limits<std::size_t>::max() / action_count) {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
  }
  const std::size_t value_count = static_cast<std::size_t>(joint_count) * action_count;
  if (position.size() != value_count || effort.size() != value_count || kp.size() != joint_count ||
      kd.size() != joint_count) {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
  }
  isaac::JointCommandChunkCpuT result;
  result.position.assign(position.begin(), position.end());
  result.effort.assign(effort.begin(), effort.end());
  result.kp.assign(kp.begin(), kp.end());
  result.kd.assign(kd.begin(), kd.end());
  result.joint_count = joint_count;
  result.action_count = action_count;
  result.image_capture_time_ns = image_capture_time_ns;
  return result;
}

[[nodiscard]] inline bool validate_joint_command_chunk(
    const isaac::JointCommandChunkCpuT& message) noexcept {
  if (message.joint_count == 0U || message.action_count == 0U ||
      message.joint_count > std::numeric_limits<std::size_t>::max() / message.action_count) {
    return false;
  }
  const std::size_t value_count =
      static_cast<std::size_t>(message.joint_count) * message.action_count;
  return message.position.size() == value_count && message.effort.size() == value_count &&
         message.kp.size() == message.joint_count && message.kd.size() == message.joint_count;
}

}  // namespace isaac::os

#endif  // ISAAC_OS_COMMON_JOINT_COMMAND_CHUNK_CPU_JOINT_COMMAND_CHUNK_CPU_H
