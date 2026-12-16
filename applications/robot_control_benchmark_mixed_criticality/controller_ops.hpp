/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Declares the serial control loop and periodic target-pose operators.

#pragma once

#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator.hpp>

#include "common/robot_control_benchmark/motion_backend.hpp"
#include "controller_state.hpp"

namespace isaac::os::ops {
class ReceiveJointsOp final : public holoscan::Operator<> {
  Shared& s;
  int queue;
  Target cached;
  holoscan::LifecycleStatus begin(holoscan::LifecycleContext&) noexcept;
  holoscan::LifecycleStatus end(holoscan::LifecycleContext&) noexcept;

 public:
  holoscan::Output<Flow> out;
  ReceiveJointsOp(SharedHandle state, int q);
  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override;
};

class MotionPlannerOp final : public holoscan::Operator<> {
  Shared& s;
  std::unique_ptr<isaac::os::benchmark::MotionBackend> backend;
  bool stream_verified = false;
  holoscan::LifecycleStatus begin(holoscan::LifecycleContext& ctx) noexcept;
  holoscan::LifecycleStatus end(holoscan::LifecycleContext&) noexcept;

 public:
  holoscan::Input<Flow> in;
  holoscan::Output<Flow> out;
  explicit MotionPlannerOp(SharedHandle state);
  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& ctx) override;
};

class JointLimiterOp final : public holoscan::Operator<> {
  Shared& s;
  isaac::os::benchmark::JointSafety safety;

 public:
  holoscan::Input<Flow> in;
  holoscan::Output<Flow> out;
  explicit JointLimiterOp(SharedHandle state);
  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override;
};

class WriteJointsOp final : public holoscan::Operator<> {
  Shared& s;

 public:
  holoscan::Input<Flow> in;
  explicit WriteJointsOp(SharedHandle state);
  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override;
};

class TargetPoseOp final : public holoscan::Operator<> {
  Shared& s;
  Supervisor cached;
  State joints;
  uint64_t epoch = 0, last_slot = 0;

 public:
  explicit TargetPoseOp(SharedHandle state);
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& ctx) override;
};

}  // namespace isaac::os::ops
