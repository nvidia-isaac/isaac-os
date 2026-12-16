/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/wuji_hands/wuji_hands_command_publisher.h"

#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/logger/logger.hpp>

namespace isaac::os::ops {

WujiHandsCommandPublisherOp::WujiHandsCommandPublisherOp(
    std::shared_ptr<wuji_hands::WujiHandsSession> session)
    : session_(std::move(session)) {
  if (!session_) {
    throw std::invalid_argument("The Wuji hands command publisher requires a hands session.");
  }
}

void WujiHandsCommandPublisherOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(command, "in_joint_command");
}

holoscan::Contract WujiHandsCommandPublisherOp::contract() const {
  holoscan::Contract contract;
  contract.trigger(holoscan::OnEach{command});
  return contract;
}

void WujiHandsCommandPublisherOp::stop() {
  const bool was_enabled = session_->enabled();
  if (!session_->release()) {
    HOLOSCAN_LOG_ERROR("{} Keep clear of the hands until they are powered off.",
                       session_->last_error_message());
  } else if (was_enabled) {
    HOLOSCAN_LOG_INFO(
        "The Wuji SDK accepted motor-disable requests for both hands. Confirm their power "
        "state on the robot.");
  }
}

holoscan::expected<void, holoscan::Error> WujiHandsCommandPublisherOp::compute(
    holoscan::ExecutionContext&) {
  auto received = command.receive();
  if (!received) {
    return holoscan::make_unexpected(std::move(received).error());
  }

  const isaac::JointCommandCpuT& hands_command = received->data;
  const bool was_enabled = session_->enabled();
  if (!session_->write({.position = hands_command.position,
                        .velocity = hands_command.velocity,
                        .effort = hands_command.effort,
                        .kp = hands_command.kp,
                        .kd = hands_command.kd})) {
    const std::string reason = session_->last_error_message();
    HOLOSCAN_LOG_ERROR("Stopping the graph because of the Wuji hands. {}", reason);
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure, reason});
  }
  if (!was_enabled && session_->enabled()) {
    HOLOSCAN_LOG_INFO(
        "The Wuji SDK accepted motor-enable requests from a hold at the measured pose. "
        "Confirm the hands' power state on the robot.");
  }
  return {};
}

}  // namespace isaac::os::ops
