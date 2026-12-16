/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_JOINT_LAYOUT_JOINT_LAYOUT_OPS_H
#define ISAAC_OS_OPERATORS_JOINT_LAYOUT_JOINT_LAYOUT_OPS_H

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "joint_command_cpu_schema_traits.h"
#include "joint_state_cpu_schema_traits.h"

namespace isaac::os::ops {

struct JointCommandCombinerParams {
  std::vector<std::string> joint_order;
  std::vector<std::string> joint_names_from_primary;
  std::vector<std::string> joint_names_from_overlay;
  double overlay_startup_delay_s{5.0};
};

HOLOSCAN_PARAM_SCHEMA(JointCommandCombinerParams,
                      holoscan::param_schema("com.nvidia.isaac.JointCommandCombinerParams", 1),
                      holoscan::field<&JointCommandCombinerParams::joint_order>("joint_order"),
                      holoscan::field<&JointCommandCombinerParams::joint_names_from_primary>(
                          "joint_names_from_primary"),
                      holoscan::field<&JointCommandCombinerParams::joint_names_from_overlay>(
                          "joint_names_from_overlay"),
                      holoscan::field<&JointCommandCombinerParams::overlay_startup_delay_s>(
                          "overlay_startup_delay_s"));

/// Replaces selected joints in each primary command with values from the latest overlay command.
/// Marks the primary-only fallback degraded until the configured overlay is applied.
class JointCommandCombinerOp final : public holoscan::Operator<JointCommandCombinerParams> {
 public:
  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<isaac::JointCommandCpuT> primary_command;
  holoscan::Input<isaac::JointCommandCpuT> overlay_command;
  holoscan::Output<isaac::JointCommandCpuT> command;

 private:
  [[nodiscard]] bool command_size_is_valid(const isaac::JointCommandCpuT& command) const noexcept;

  std::vector<bool> take_from_overlay_;
  isaac::JointCommandCpuT cached_overlay_command_;
  holoscan::SampleFlags cached_overlay_flags_{holoscan::SampleFlags::kNone};
  bool overlay_seen_{};
  std::chrono::steady_clock::time_point first_tick_time_{};
  bool first_tick_seen_{};
};

/// Require one position and velocity per joint in body-then-hand order. Join effort if complete.
[[nodiscard]] std::optional<isaac::JointStateCpuT> join_joint_states(
    const isaac::JointStateCpuT& body, const isaac::JointStateCpuT& hands, std::size_t body_count,
    std::size_t hand_count);

/// Append fixed-position joints if the input has exactly `command_count` joints.
[[nodiscard]] std::optional<isaac::JointCommandCpuT> extend_joint_command(
    const isaac::JointCommandCpuT& command, std::size_t command_count, std::size_t count,
    float position, float kp, float kd);

/// Split at `head_count` if the input contains exactly `head_count + tail_count` joints.
[[nodiscard]] std::optional<std::pair<isaac::JointCommandCpuT, isaac::JointCommandCpuT>>
split_joint_command(const isaac::JointCommandCpuT& command, std::size_t head_count,
                    std::size_t tail_count);

/// Publishes the body state joined with the newest hand state, once per body state.
class JointStateJoinOp final : public holoscan::Operator<> {
 public:
  JointStateJoinOp(std::size_t body_count, std::size_t hand_count,
                   std::chrono::nanoseconds max_hand_age)
      : body_count_(body_count), hand_count_(hand_count), max_hand_age_(max_hand_age) {}

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<isaac::JointStateCpuT> body_state;
  holoscan::Input<isaac::JointStateCpuT> hand_state;
  holoscan::Output<isaac::JointStateCpuT> joint_state;

 private:
  std::size_t body_count_;
  std::size_t hand_count_;
  std::chrono::nanoseconds max_hand_age_;
};

/// Hold the hands at a fixed position until the policy supplies targets.
class JointCommandExtendOp final : public holoscan::Operator<> {
 public:
  JointCommandExtendOp(std::size_t command_count, std::size_t count, float position, float kp,
                       float kd)
      : command_count_(command_count), count_(count), position_(position), kp_(kp), kd_(kd) {}

  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<isaac::JointCommandCpuT> command;
  holoscan::Output<isaac::JointCommandCpuT> extended_command;

 private:
  std::size_t command_count_;
  std::size_t count_;
  float position_;
  float kp_;
  float kd_;
};

/// Splits each whole-robot command into its body and hand commands.
class JointCommandSplitOp final : public holoscan::Operator<> {
 public:
  JointCommandSplitOp(std::size_t body_count, std::size_t hand_count)
      : body_count_(body_count), hand_count_(hand_count) {}

  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<isaac::JointCommandCpuT> command;
  holoscan::Output<isaac::JointCommandCpuT> body_command;
  holoscan::Output<isaac::JointCommandCpuT> hand_command;

 private:
  std::size_t body_count_;
  std::size_t hand_count_;
};

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_JOINT_LAYOUT_JOINT_LAYOUT_OPS_H
