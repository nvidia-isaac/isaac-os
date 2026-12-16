/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#if ROBOTICS_CONSUMER_POSE
#include <holoscan/robotics/pose_tree/pose_tree.hpp>
#endif

#if ROBOTICS_CONSUMER_ROS2
#include <holoscan/robotics/ros2/cuda_buffer_config.h>
#include <holoscan/robotics/ros2/default_converters.h>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#endif

#if ROBOTICS_CONSUMER_SCHEMAS
#include <array>

#include <holoscan/robotics/schemas/camera_info.hpp>
#include <holoscan/robotics/schemas/geometry.hpp>
#include <holoscan/robotics/schemas/image.hpp>
#include <holoscan/robotics/schemas/joint.hpp>
#include <holoscan/robotics/schemas/math.hpp>
#include <holoscan/robotics/schemas/wire.hpp>
#endif

static_assert(__cplusplus >= 202002L, "Installed targets must propagate C++20");

#if ROBOTICS_CONSUMER_CUSTOM_SCHEMA
bool custom_schema_roundtrip();
#endif

int main() {
#if ROBOTICS_CONSUMER_POSE
  namespace pt = holoscan::robotics::pose_tree;
  pt::PoseTree tree;
  if (!tree.init()) return 1;
  auto odom = tree.find_or_create_frame("odom");
  auto rig = tree.find_or_create_frame("rig");
  if (!odom || !rig) return 2;
  if (!tree.create_edges(*odom, *rig)) return 3;
  if (!tree.set(*odom, *rig, 1.0, pt::Pose3d::identity())) return 4;
  if (!tree.get(*odom, *rig, 1.0)) return 5;
#endif

#if ROBOTICS_CONSUMER_SCHEMAS
  // These types come from two different generation paths. The image function
  // also requires a symbol from a compiled schema library, not just headers.
  static_assert(sizeof(isaac::JointCommand) > 0);
  static_assert(sizeof(isaac::JointStateCpu) > 0);
  auto bytes = holoscan::robotics::schemas::bytes_per_pixel(holoscan::schema::ImageEncoding_RGB8);
  if (!bytes || *bytes != 3) return 6;
  const isaac::Matrix3x4d packed(std::array<double, 12>{});
  if (flatbuffers::UnPack(packed)(0, 0) != 0.0) return 7;
#endif

#if ROBOTICS_CONSUMER_ROS2
  // Check the public types without creating a ROS context or requiring DDS
  // traffic. Runtime bridge behavior is covered by its existing unit suites.
  static_assert(sizeof(holoscan::robotics::ros2::Ros2Bridge) > 0);
  static_assert(sizeof(holoscan::robotics::ros2::JointStateConverter) > 0);
  static_assert(holoscan::robotics::ros2::kCudaBufferBackendBuiltIn ==
                static_cast<bool>(ROBOTICS_EXPECT_ROS2_CUDA));
#endif
#if ROBOTICS_CONSUMER_CUSTOM_SCHEMA
  if (!custom_schema_roundtrip()) return 8;
#endif
  return 0;
}
