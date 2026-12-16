/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/logger/logger.hpp>

#include "ros2_geometry_msgs_pose_stamped_schema_traits.h"

namespace isaac::os::ros2_bridge_reference {

// Emits a ros2::geometry_msgs::PoseStampedT every tick describing constant-speed circular motion in
// the XY plane -- deliberately the only signal in this app, since the point is to exercise
// ros2_bridge's to_ros2/from_ros2 round trip, not to showcase every convertible message type (see
// mcap_logger_reference's CircularMotionOp for that). PoseStampedT is the generated mirror of
// geometry_msgs/PoseStamped, so the stamp the ROS 2 message carries is the header this op fills in.
class PoseGeneratorOp final : public holoscan::Operator<> {
 public:
  static constexpr auto kPeriod = std::chrono::milliseconds(50);  // 20 Hz.
  static constexpr double kRadiusM = 2.0;
  static constexpr double kAngularFrequency = std::numbers::pi;  // rad/s (0.5 Hz revolution).
  static constexpr std::int64_t kNanosecondsPerSecond = 1000000000;

  void setup(holoscan::OperatorSpec& spec) override { spec.output(out_pose, "out_pose"); }

  // Logs the delivery tally at graph teardown, alongside PoseLoggerOp::stop()'s own count --
  // together the two lines are the evidence that everything sent made it through the round trip.
  void stop() override { HOLOSCAN_LOG_INFO("PoseGeneratorOp sent {} poses.", sent_count_); }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract contract;
    contract.trigger(holoscan::OnClock{.period = kPeriod});
    return contract;
  }

  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    const double elapsed_s =
        static_cast<double>(tick_count_) * std::chrono::duration<double>(kPeriod).count();
    const double theta = kAngularFrequency * elapsed_s;
    ++tick_count_;

    const std::int64_t wall_clock_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::system_clock::now().time_since_epoch())
                                           .count();

    ros2::geometry_msgs::PoseStampedT pose;
    pose.header = std::make_shared<ros2::std_msgs::HeaderT>();
    pose.header->frame_id = "world";
    pose.header->stamp = std::make_shared<ros2::builtin_interfaces::TimeT>();
    pose.header->stamp->sec = static_cast<std::int32_t>(wall_clock_ns / kNanosecondsPerSecond);
    pose.header->stamp->nanosec = static_cast<std::uint32_t>(wall_clock_ns % kNanosecondsPerSecond);

    pose.pose = std::make_shared<ros2::geometry_msgs::PoseT>();
    pose.pose->position = std::make_shared<ros2::geometry_msgs::PointT>();
    pose.pose->position->x = kRadiusM * std::cos(theta);
    pose.pose->position->y = kRadiusM * std::sin(theta);
    pose.pose->position->z = 0.0;
    // Yaw quaternion facing the direction of travel: tangent leads position by 90 degrees for
    // CCW motion.
    const double yaw = theta + (std::numbers::pi / 2.0);
    pose.pose->orientation = std::make_shared<ros2::geometry_msgs::QuaternionT>();
    pose.pose->orientation->x = 0.0;
    pose.pose->orientation->y = 0.0;
    pose.pose->orientation->z = std::sin(yaw / 2.0);
    pose.pose->orientation->w = std::cos(yaw / 2.0);
    auto result = out_pose.emit(pose);
    if (result) ++sent_count_;
    return result;
  }

  holoscan::Output<ros2::geometry_msgs::PoseStampedT> out_pose;

 private:
  std::uint64_t tick_count_ = 0;
  std::uint64_t sent_count_ = 0;
};

}  // namespace isaac::os::ros2_bridge_reference
