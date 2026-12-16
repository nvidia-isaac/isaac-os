/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_STATE_SUBSCRIBER_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_STATE_SUBSCRIBER_H

#include <array>
#include <chrono>
#include <memory>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "joint_state_cpu_schema_traits.h"
#include "operators/wuji_hands/wuji_hands_session.h"

namespace isaac::os::ops {

/// Publishes both Wuji hands' joint state onto the graph, in wuji_hands::kHandJointNames order.
///
/// Each tick takes the newest accepted complete feedback. Native effort is motor current (A),
/// not joint torque, so the optional JointStateCpu effort vector is left empty. When the session
/// fails, it attempts motor disable and the graph stops with the reason. Disable can fail;
/// inspect the diagnostics and confirm the hands' physical power state.
class WujiHandsStateSubscriberOp final : public holoscan::Operator<> {
 public:
  explicit WujiHandsStateSubscriberOp(std::shared_ptr<wuji_hands::WujiHandsSession> session,
                                      std::chrono::nanoseconds period = std::chrono::milliseconds{
                                          20});

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Output<isaac::JointStateCpuT> joint_state;

 private:
  std::shared_ptr<wuji_hands::WujiHandsSession> session_;
  std::chrono::nanoseconds period_;

  isaac::JointStateCpuT joint_state_message_;
  std::array<float, wuji_hands::kHandJointCount> current_{};
};

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_STATE_SUBSCRIBER_H
