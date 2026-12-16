/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_ADAPTER_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_ADAPTER_H

#include <memory>

#include "operators/wuji_hands/wuji_hands_sdk.h"

namespace isaac::os::wuji_hands {

/// Talks to physical Wuji Hand 2 devices over USB through the Wuji SDK.
///
/// Constructing it initializes the SDK, which starts the SDK's worker threads. Threads inherit the
/// signal mask of the thread that creates them, so construct it only after the application has
/// blocked its shutdown signals. Destruction closes every stream and device and shuts the SDK
/// down. WujiHandsSession attempts motor disable first; closing SDK connections does not confirm
/// that either hand is physically unpowered.
class WujiHandsSdkAdapter final : public WujiHandsSdk {
 public:
  /// Throws std::runtime_error if the SDK cannot be initialized.
  WujiHandsSdkAdapter();
  ~WujiHandsSdkAdapter() override;

  WujiHandsSdkAdapter(const WujiHandsSdkAdapter&) = delete;
  WujiHandsSdkAdapter& operator=(const WujiHandsSdkAdapter&) = delete;
  WujiHandsSdkAdapter(WujiHandsSdkAdapter&&) = delete;
  WujiHandsSdkAdapter& operator=(WujiHandsSdkAdapter&&) = delete;

  bool discover(std::vector<DiscoveredHand>& hands, std::string& error) override;
  bool connect(HandSide side, const std::string& serial_number, std::string& error) override;
  StateStream latest_state(HandSide side, HandJoints& state,
                           std::chrono::steady_clock::time_point& received_at) override;
  bool set_gains(HandSide side, const HandGains& kp, const HandGains& kd, float effort_limit,
                 std::string& error) override;
  bool send(HandSide side, const HandJoints& command, std::string& error) override;
  bool enable(HandSide side, std::string& error) override;
  bool disable(HandSide side, std::string& error) override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace isaac::os::wuji_hands

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SDK_ADAPTER_H
