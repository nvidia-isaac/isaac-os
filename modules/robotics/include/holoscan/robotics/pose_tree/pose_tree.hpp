/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef HOLOSCAN_ROBOTICS_POSE_TREE_POSE_TREE_HPP
#define HOLOSCAN_ROBOTICS_POSE_TREE_POSE_TREE_HPP

#include <holoscan/robotics/detail/pose_tree/pose_tree.hpp>

namespace holoscan::robotics::pose_tree {

// These aliases preserve the implementation types while exposing the supported module API.
// Headers under detail/ are installed for the type definitions, not as a stable public API.
using isaac::os::pose_tree::Pose2;
using isaac::os::pose_tree::Pose2d;
using isaac::os::pose_tree::Pose2f;
using isaac::os::pose_tree::Pose3;
using isaac::os::pose_tree::Pose3d;
using isaac::os::pose_tree::Pose3f;
using isaac::os::pose_tree::PoseTree;
using isaac::os::pose_tree::PoseTreeEdgeHistory;
using isaac::os::pose_tree::Quaternion;
using isaac::os::pose_tree::Quaterniond;
using isaac::os::pose_tree::Quaternionf;
using isaac::os::pose_tree::SO2;
using isaac::os::pose_tree::SO2d;
using isaac::os::pose_tree::SO2f;
using isaac::os::pose_tree::SO3;
using isaac::os::pose_tree::SO3d;
using isaac::os::pose_tree::SO3f;
using isaac::os::pose_tree::Vector2;
using isaac::os::pose_tree::Vector2d;
using isaac::os::pose_tree::Vector2f;
using isaac::os::pose_tree::Vector3;
using isaac::os::pose_tree::Vector3d;
using isaac::os::pose_tree::Vector3f;

}  // namespace holoscan::robotics::pose_tree

#endif  // HOLOSCAN_ROBOTICS_POSE_TREE_POSE_TREE_HPP
