/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holoscan/robotics/ros2/converter.h>
#include <holoscan/robotics/ros2/tensor_converter.h>

namespace isaac::os::ros2_bridge {

// The converters that ship with the bridge, one per (ROS2 type, Isaac OS type) pair. Name one as
// the template argument of Ros2Bridge::from_ros2()/to_ros2(), for example
// `bridge.from_ros2<ImuConverter>(graph, input, spec)`. A converter of your own is named the same
// way: any type with the members the bridge checks for (see README.md's "Adding a custom
// converter").
using JointStateConverter = Converter<sensor_msgs::msg::JointState, isaac::JointStateCpuT>;
using ImuConverter = Converter<sensor_msgs::msg::Imu, holoscan::schema::ImuT>;
using PoseConverter = Converter<geometry_msgs::msg::Pose, isaac::PoseCpuT>;
using PoseStampedConverter = Converter<geometry_msgs::msg::PoseStamped, isaac::PoseCpuT>;
using TwistConverter = Converter<geometry_msgs::msg::Twist, isaac::TwistCpuT>;
using TwistStampedConverter = Converter<geometry_msgs::msg::TwistStamped, isaac::TwistCpuT>;
using TransformConverter = Converter<geometry_msgs::msg::Transform, isaac::TransformCpuT>;
using TransformStampedConverter =
    Converter<geometry_msgs::msg::TransformStamped, isaac::TransformCpuT>;
using OdometryConverter = Converter<nav_msgs::msg::Odometry, isaac::OdometryCpuT>;
using CameraInfoConverter = Converter<sensor_msgs::msg::CameraInfo, isaac::CameraInfoCpuT>;
using ImageConverter = TensorConverter<sensor_msgs::msg::Image, holoscan::schema::ImageT>;

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::CameraInfoConverter;
using ::isaac::os::ros2_bridge::ImageConverter;
using ::isaac::os::ros2_bridge::ImuConverter;
using ::isaac::os::ros2_bridge::JointStateConverter;
using ::isaac::os::ros2_bridge::OdometryConverter;
using ::isaac::os::ros2_bridge::PoseConverter;
using ::isaac::os::ros2_bridge::PoseStampedConverter;
using ::isaac::os::ros2_bridge::TransformConverter;
using ::isaac::os::ros2_bridge::TransformStampedConverter;
using ::isaac::os::ros2_bridge::TwistConverter;
using ::isaac::os::ros2_bridge::TwistStampedConverter;
}  // namespace holoscan::robotics::ros2
