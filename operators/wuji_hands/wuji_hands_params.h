/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_PARAMS_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_PARAMS_H

#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

#include <holoscan/core/parameter_schema.hpp>

#include "operators/wuji_hands/wuji_hands_session.h"

namespace isaac::os::ops {

/// Runtime configuration of a pair of Wuji Hand 2 devices. Applications decode it once, build the
/// shared session from it, and hand that session to the state and command operators.
struct WujiHandsParams {
  /// Optional serial overrides. Empty values select a unique discovered hand of each side.
  std::string left_serial_number;
  std::string right_serial_number;
  /// Seconds for initial complete-state waiting after SDK connection and for runtime feedback
  /// freshness. Expiry faults the session and attempts to disable both hands.
  double state_timeout{1.0};
  /// Seconds of command silence allowed after the first accepted hold and enable.
  double command_timeout{1.0};
  /// Motor current limit for every joint, in amperes.
  double effort_limit{1.5};
};

HOLOSCAN_PARAM_SCHEMA(WujiHandsParams,
                      holoscan::param_schema("com.nvidia.isaac.WujiHandsParams", 2),
                      holoscan::field<&WujiHandsParams::left_serial_number>("left_serial_number"),
                      holoscan::field<&WujiHandsParams::right_serial_number>("right_serial_number"),
                      holoscan::field<&WujiHandsParams::state_timeout>("state_timeout"),
                      holoscan::field<&WujiHandsParams::command_timeout>("command_timeout"),
                      holoscan::field<&WujiHandsParams::effort_limit>("effort_limit"));

/// Converts the decoded parameters into the session's configuration.
inline wuji_hands::WujiHandsConfig to_wuji_hands_config(const WujiHandsParams& params) {
  constexpr auto max_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::duration::max());
  if (const std::chrono::duration<long double> timeout{params.state_timeout};
      !std::isfinite(params.state_timeout) || timeout < std::chrono::milliseconds{1} ||
      timeout > max_timeout) {
    throw std::invalid_argument(std::format(
        "Unable to configure the Wuji hands: the state timeout must be finite and between 1 "
        "and {} milliseconds.",
        max_timeout.count()));
  }
  if (const std::chrono::duration<long double> timeout{params.command_timeout};
      !std::isfinite(params.command_timeout) || timeout < std::chrono::milliseconds{1} ||
      timeout > max_timeout) {
    throw std::invalid_argument(std::format(
        "Unable to configure the Wuji hands: the command timeout must be finite and between 1 "
        "and {} milliseconds.",
        max_timeout.count()));
  }
  if (!std::isfinite(params.effort_limit) || params.effort_limit <= 0.0 ||
      params.effort_limit > std::numeric_limits<float>::max()) {
    throw std::invalid_argument(
        "Unable to configure the Wuji hands: the motor current limit must be positive, finite, "
        "and fit a single-precision value in amperes.");
  }
  const float effort_limit = static_cast<float>(params.effort_limit);
  if (effort_limit == 0.0F) {
    throw std::invalid_argument(
        "Unable to configure the Wuji hands: the motor current limit is too small to represent "
        "in amperes.");
  }
  return {
      .left_serial_number = params.left_serial_number,
      .right_serial_number = params.right_serial_number,
      .state_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::duration<double>(params.state_timeout)),
      .command_timeout = std::chrono::ceil<std::chrono::milliseconds>(
          std::chrono::duration<double>(params.command_timeout)),
      .effort_limit = effort_limit,
  };
}

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_PARAMS_H
