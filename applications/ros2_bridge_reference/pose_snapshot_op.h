/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>

#include "pose_cpu_schema_traits.h"

namespace isaac::os::ros2_bridge_reference {

// Answers each service request with a pose, standing in for an operator that reads sensor or robot
// state when it is asked. It is a plain operator: it knows nothing about ROS2 or services, only
// that a message arrives on in_request and one is emitted on out_response.
class PoseSnapshotOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(in_request, "in_request");
    spec.output(out_response, "out_response");
  }

  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto request = in_request.receive();
    if (!request) {
      return holoscan::make_unexpected(request.error());
    }
    ++served_count_;
    isaac::PoseCpuT pose;
    pose.position = holoscan::schema::Vector3d(static_cast<double>(served_count_), 0.0, 0.0);
    pose.orientation = holoscan::schema::Quaterniond(0.0, 0.0, 0.0, 1.0);
    pose.header = std::make_shared<holoscan::schema::HeaderT>();
    pose.header->frame_id = "world";
    return out_response.emit(pose);
  }

  holoscan::Input<isaac::PoseCpuT> in_request;
  holoscan::Output<isaac::PoseCpuT> out_response;

 private:
  std::uint64_t served_count_ = 0;
};

}  // namespace isaac::os::ros2_bridge_reference
