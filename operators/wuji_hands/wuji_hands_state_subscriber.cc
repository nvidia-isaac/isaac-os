/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/wuji_hands/wuji_hands_state_subscriber.h"

#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/logger/logger.hpp>

namespace isaac::os::ops {

WujiHandsStateSubscriberOp::WujiHandsStateSubscriberOp(
    std::shared_ptr<wuji_hands::WujiHandsSession> session, std::chrono::nanoseconds period)
    : session_(std::move(session)), period_(period) {
  if (!session_) {
    throw std::invalid_argument("The Wuji hands state subscriber requires a hands session.");
  }
}

void WujiHandsStateSubscriberOp::setup(holoscan::OperatorSpec& spec) {
  spec.output(joint_state, "out_joint_state");
}

holoscan::Contract WujiHandsStateSubscriberOp::contract() const {
  holoscan::Contract contract;
  contract.trigger(holoscan::OnClock{.period = period_});
  return contract;
}

void WujiHandsStateSubscriberOp::start() {
  joint_state_message_.position.assign(wuji_hands::kHandJointCount, 0.0F);
  joint_state_message_.velocity.assign(wuji_hands::kHandJointCount, 0.0F);
  // No calibrated current-to-torque conversion is available. Omit unknown joint torque.
  joint_state_message_.effort.clear();
}

holoscan::expected<void, holoscan::Error> WujiHandsStateSubscriberOp::compute(
    holoscan::ExecutionContext& context) {
  const wuji_hands::HandsReadStatus status =
      session_->read({.position = joint_state_message_.position,
                      .velocity = joint_state_message_.velocity,
                      .current = current_});
  if (status == wuji_hands::HandsReadStatus::kFailed) {
    const std::string reason = session_->last_error_message();
    HOLOSCAN_LOG_ERROR("Stopping the graph because of the Wuji hands. {}", reason);
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure, reason});
  }
  if (status == wuji_hands::HandsReadStatus::kNoNewSample) {
    // The hands report on their own clock; a tick without a new state simply emits nothing.
    return {};
  }

  auto capture_time = context.clock().now();
  if (!capture_time) {
    return holoscan::make_unexpected(std::move(capture_time).error());
  }
  return joint_state.emit(joint_state_message_,
                          holoscan::EmitOptions{.capture_time = *capture_time});
}

}  // namespace isaac::os::ops
