/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_COMMAND_PUBLISHER_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_COMMAND_PUBLISHER_H

#include <memory>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "joint_command_cpu_schema_traits.h"
#include "operators/wuji_hands/wuji_hands_session.h"

namespace isaac::os::ops {

/// Writes joint commands to both Wuji hands, in wuji_hands::kHandJointNames order.
///
/// The hands are powered by the first command with positive gains on every joint, from a hold at
/// their measured pose; stopping the operator attempts motor disable. Confirm the physical
/// outcome separately. Nonzero graph effort (joint torque) is rejected because the native SDK
/// expects amperes and no calibrated conversion is available. Gains use A/rad and A.s/rad.
class WujiHandsCommandPublisherOp final : public holoscan::Operator<> {
 public:
  explicit WujiHandsCommandPublisherOp(std::shared_ptr<wuji_hands::WujiHandsSession> session);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void stop() override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<isaac::JointCommandCpuT> command;

 private:
  std::shared_ptr<wuji_hands::WujiHandsSession> session_;
};

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_COMMAND_PUBLISHER_H
