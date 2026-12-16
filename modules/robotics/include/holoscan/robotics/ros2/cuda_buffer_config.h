/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

#include <holoscan/core/errors.hpp>
#include <holoscan/robotics/ros2/ros2_topic_spec.h>

namespace isaac::os::ros2_bridge {

// True when this build of the bridge has CUDA buffer support enabled.
#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
inline constexpr bool kCudaBufferBackendBuiltIn = true;
#else
inline constexpr bool kCudaBufferBackendBuiltIn = false;
#endif

// Throws when a topic asks for device memory in a build that cannot provide it, so the check
// runs when the topic is wired instead of failing confusingly later. A RuntimeError, so that Core
// keeps the message when this is thrown from inside a graph's compose().
inline void RequireCudaBufferBackend(const Ros2TopicSpec& spec,
                                     bool built_in = kCudaBufferBackendBuiltIn) {
  if (spec.memory_kind == Ros2MemoryKind::kCudaDevice && !built_in) {
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kNotSupported,
        "ROS2 bridge topic '" + spec.port_name +
            "' requests device memory (kCudaDevice), but CUDA buffer support is disabled in this "
            "build. Use host memory, or rebuild with CUDA buffer support enabled and the "
            "cuda_buffer package installed.");
  }
}

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::kCudaBufferBackendBuiltIn;
}  // namespace holoscan::robotics::ros2
