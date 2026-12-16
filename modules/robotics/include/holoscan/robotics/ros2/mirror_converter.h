/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <rosidl_runtime_cpp/traits.hpp>
#include <string>
#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace isaac::os::ros2_bridge {

// The converter for a message mirrored by isaac_add_ros2_msg_schema. The generated header declares
// mirror_to_hsdk() and mirror_to_ros2() next to the generated type, which are called unqualified,
// so argument-dependent lookup on HsdkT finds them, and names this template for the message as
// ros2::<pkg>::<Name>Converter, the type to pass to from_ros2/to_ros2.
template <typename Ros2T, typename HsdkT>
struct MirrorConverter {
  using Ros2Type = Ros2T;
  using HsdkType = HsdkT;

  static HsdkT to_hsdk(const Ros2T& msg) {
    HsdkT out;
    mirror_to_hsdk(msg, out);
    return out;
  }

  static holoscan::expected<Ros2T, holoscan::Error> to_ros2(const HsdkT& msg) {
    Ros2T out;
    if (auto error = mirror_to_ros2(msg, out); !error.empty()) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                          std::string(rosidl_generator_traits::name<Ros2T>()) + ": " + error});
    }
    return out;
  }
};

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::MirrorConverter;
}  // namespace holoscan::robotics::ros2
