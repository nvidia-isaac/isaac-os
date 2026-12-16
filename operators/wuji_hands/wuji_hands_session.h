/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SESSION_H
#define ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SESSION_H

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include "operators/wuji_hands/wuji_hands_joints.h"
#include "operators/wuji_hands/wuji_hands_sdk.h"

namespace isaac::os::wuji_hands {

/// Gains above these are refused. They bound this deployment's hold and teleoperation gains
/// (kOpenHoldKp, kOpenHoldKd); they are not the manufacturer's stability limits.
inline constexpr float kMaxKp = 5.0F;
inline constexpr float kMaxKd = 0.2F;
static_assert(kOpenHoldKp <= kMaxKp && kOpenHoldKd <= kMaxKd,
              "The open hold gains must lie within the Wuji hands gain envelope.");
/// A hand is enabled only from a hold within this distance of its measured pose, in radians.
inline constexpr float kMaxStartupPositionError = 0.1F;

struct WujiHandsConfig {
  /// Empty serials enable discovery by handedness; nonempty values select specific devices.
  std::string left_serial_number;
  std::string right_serial_number;
  /// Initial complete-state wait after SDK connection, and runtime age limit of each hand's
  /// last accepted complete frame. Expiry faults the session and attempts motor disable.
  std::chrono::milliseconds state_timeout{1000};
  /// Maximum silence between accepted command batches after the first hold and enable.
  std::chrono::milliseconds command_timeout{1000};
  /// Motor current limit for every joint, in amperes.
  float effort_limit{1.5F};
};

/// Native feedback in kHandJointNames order. Position is rad, velocity rad/s, and current A.
/// Current cannot be published as JointStateCpu effort, whose units are N.m or N.
struct HandsState {
  std::span<float> position;
  std::span<float> velocity;
  std::span<float> current;
};

/// Both hands' graph command in kHandJointNames order. Position is rad and velocity rad/s.
/// Effort represents joint torque (N.m); only zero is supported without a calibrated conversion
/// to motor current. Gains retain the native Wuji units: kp A/rad and kd A.s/rad.
struct HandsCommand {
  std::span<const float> position;
  std::span<const float> velocity;
  std::span<const float> effort;
  std::span<const float> kp;
  std::span<const float> kd;
};

enum class HandsReadStatus : std::uint8_t {
  /// A hand reported a state newer than the last one read.
  kNewSample,
  /// Neither hand has reported anything new yet, within the state timeout.
  kNoNewSample,
  /// The session failed; last_error_message() describes why.
  kFailed,
};

/// Owns a left and a right Wuji Hand 2 through the Wuji SDK.
///
/// connect() checks both devices and waits for their state without sending motor-enable calls.
/// A command with positive gains on every joint requests enable from a hold at the measured
/// pose, and only if the command lies within kMaxStartupPositionError of it. Faults, release(),
/// and destruction attempt to disable both hands. A failed disable is reported and remains
/// pending for cleanup retries; a hand may still be powered. Even an accepted SDK call does not
/// independently confirm physical power state. Faults latch and prevent further commands.
/// Each accepted SDK connection requires cleanup even before this session enables motors.
/// Successful release clears that responsibility. A later write reclaims it before validation.
///
/// The state subscriber and command publisher share one session, so every call is serialized.
class WujiHandsSession {
 public:
  using Clock = std::function<std::chrono::steady_clock::time_point()>;
  using Sleep = std::function<void(std::chrono::milliseconds)>;

  /// Validates configuration without creating SDK threads or connecting hardware.
  explicit WujiHandsSession(WujiHandsConfig config, Clock now = {}, Sleep sleep = {});
  /// Attaches the SDK once, after graph compilation and before any I/O.
  void initialize(std::unique_ptr<WujiHandsSdk> sdk);

  WujiHandsSession(std::unique_ptr<WujiHandsSdk> sdk, WujiHandsConfig config, Clock now = {},
                   Sleep sleep = {});
  ~WujiHandsSession();

  WujiHandsSession(const WujiHandsSession&) = delete;
  WujiHandsSession& operator=(const WujiHandsSession&) = delete;
  WujiHandsSession(WujiHandsSession&&) = delete;
  WujiHandsSession& operator=(WujiHandsSession&&) = delete;

  /// Resolves empty serials by handedness, connects both hands, and waits for their state.
  bool connect();

  /// Reads both hands' newest native feedback into `state`, with kHandJointCount values per field
  /// and are unchanged unless a sample is new.
  HandsReadStatus read(const HandsState& state);

  /// Writes a command, requesting enable on the first command with positive gains.
  /// Returns false on failure and attempts to disable both hands. Check last_error_message()
  /// for disable failures and confirm the physical power state before approaching the hands.
  bool write(const HandsCommand& command);

  /// Attempts to disable both hands. Returns true if no disable was needed or all calls were
  /// accepted by the SDK, not independent physical confirmation. Failed calls return false,
  /// record diagnostics, and remain pending for retry during later release() or destruction.
  bool release();

  /// Tracks accepted enable/disable calls for both hands. False does not establish that both
  /// hands are physically unpowered; one hand can remain enabled after a partial disable failure.
  [[nodiscard]] bool enabled() const;
  /// Describes the last failure in a complete sentence.
  [[nodiscard]] std::string last_error_message() const;

 private:
  struct Hand {
    HandJoints state{};
    std::chrono::steady_clock::time_point received_at{};
    std::optional<std::chrono::steady_clock::time_point> last_read_arrival;
    HandGains applied_kp{};
    HandGains applied_kd{};
    bool enabled{false};
    /// A successful connection may find a powered hand. Cleared only after accepted disable.
    bool needs_disable{false};
  };

  // These helpers run while connect() holds mutex_.
  bool resolve_serial_numbers();
  bool wait_for_initial_state();
  bool check_startup_pose(const HandsCommand& command);
  bool check_command_timeout(std::chrono::steady_clock::time_point now);
  bool write_hand(HandSide side, const HandsCommand& command);
  bool fail(std::string message);
  bool release_locked();
  /// Refreshes both hands' cached state; returns false after failing the session.
  bool refresh_state(std::chrono::steady_clock::time_point now);

  mutable std::mutex mutex_;
  std::unique_ptr<WujiHandsSdk> sdk_;
  WujiHandsConfig config_;
  Clock now_;
  Sleep sleep_;

  std::array<Hand, kHandCount> hands_{};
  /// Start of the last accepted two-hand command batch; absent before enable or after release.
  std::optional<std::chrono::steady_clock::time_point> last_command_at_;
  bool connected_{false};
  bool faulted_{false};
  std::string last_error_;
};

}  // namespace isaac::os::wuji_hands

#endif  // ISAAC_OS_OPERATORS_WUJI_HANDS_WUJI_HANDS_SESSION_H
