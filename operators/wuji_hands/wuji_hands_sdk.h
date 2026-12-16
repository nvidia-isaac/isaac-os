/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_H

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "operators/wuji_hands/wuji_hands_joints.h"

namespace isaac::os::wuji_hands {

/// Native SDK values in dense joint order: position in rad, velocity in rad/s, and effort in
/// amperes (feedback current or feedforward current). This is not a torque-valued graph message.
struct HandJoints {
  std::array<float, kJointsPerHand> position{};
  std::array<float, kJointsPerHand> velocity{};
  std::array<float, kJointsPerHand> effort{};
};

using HandGains = std::array<float, kJointsPerHand>;

struct DiscoveredHand {
  std::string serial_number;
  HandSide side;
};

enum class StateStream : std::uint8_t {
  /// No complete state has arrived yet.
  kWaiting,
  /// A complete state has arrived; the reported arrival time says how fresh it is.
  kLive,
  /// The device ended or broke the stream; no further state will arrive.
  kEnded,
};

/// The Wuji SDK calls the hands session makes, so the session can run against simulated hands.
///
/// Calls that can fail return false and describe the failure in `error`.
class WujiHandsSdk {
 public:
  virtual ~WujiHandsSdk() = default;

  /// Finds Wuji Hand 2 devices and queries their handedness without enabling motors.
  virtual bool discover(std::vector<DiscoveredHand>& hands, std::string& error) = 0;

  /// Connects to the hand with this serial number and starts its state stream, after checking
  /// that it is a Wuji Hand 2 of the expected handedness with all 20 joints online.
  virtual bool connect(HandSide side, const std::string& serial_number, std::string& error) = 0;
  /// Copies the newest complete state of a connected hand and when it arrived.
  virtual StateStream latest_state(HandSide side, HandJoints& state,
                                   std::chrono::steady_clock::time_point& received_at) = 0;
  /// Sets every joint's MIT gains and the motor current limit, in amperes.
  virtual bool set_gains(HandSide side, const HandGains& kp, const HandGains& kd,
                         float effort_limit, std::string& error) = 0;
  virtual bool send(HandSide side, const HandJoints& command, std::string& error) = 0;
  /// Requests motor enable. Success means the SDK accepted the call, not a physical-state check.
  virtual bool enable(HandSide side, std::string& error) = 0;
  /// Requests motor disable. Confirm the physical power state separately even after success.
  virtual bool disable(HandSide side, std::string& error) = 0;
};

}  // namespace isaac::os::wuji_hands

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_H
