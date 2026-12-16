/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/wuji_hands/wuji_hands_session.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <format>
#include <functional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace isaac::os::wuji_hands {
namespace {

using SteadyTime = std::chrono::steady_clock::time_point;

constexpr std::chrono::milliseconds kConnectPollInterval{10};

bool all_finite(std::span<const float> values) {
  return std::ranges::all_of(values, [](float value) { return std::isfinite(value); });
}

bool all_gains_positive(const HandsCommand& command) {
  const auto positive = [](float gain) { return gain > 0.0F; };
  return std::ranges::all_of(command.kp, positive) && std::ranges::all_of(command.kd, positive);
}

void complete_error_sentence(std::string& message) {
  // An empty SDK detail leaves the caller's separator at the end of the message.
  const auto end = message.find_last_not_of(" \t\r\n\f\v:");
  if (end == std::string::npos) {
    message.clear();
    return;
  }
  message.erase(end + 1U);
  if (message.back() != '.' && message.back() != '!' && message.back() != '?') {
    message += '.';
  }
}

std::set<std::string, std::less<>> candidate_serials(const std::vector<DiscoveredHand>& discovered,
                                                     HandSide side, std::string_view excluded) {
  std::set<std::string, std::less<>> candidates;
  for (const DiscoveredHand& hand : discovered) {
    if (hand.side == side && !hand.serial_number.empty() && hand.serial_number != excluded) {
      candidates.insert(hand.serial_number);
    }
  }
  return candidates;
}

std::string describe_candidates(const std::set<std::string, std::less<>>& candidates) {
  std::string detected;
  for (const std::string& candidate : candidates) {
    detected += (detected.empty() ? "" : ", ") + candidate;
  }
  return detected.empty() ? "none" : detected;
}

}  // namespace

WujiHandsSession::WujiHandsSession(std::unique_ptr<WujiHandsSdk> sdk, WujiHandsConfig config,
                                   Clock now, Sleep sleep)
    : WujiHandsSession(std::move(config), std::move(now), std::move(sleep)) {
  initialize(std::move(sdk));
}

WujiHandsSession::WujiHandsSession(WujiHandsConfig config, Clock now, Sleep sleep)
    : config_(std::move(config)),
      now_(now ? std::move(now) : Clock{[] { return std::chrono::steady_clock::now(); }}),
      sleep_(sleep ? std::move(sleep) : Sleep{[](std::chrono::milliseconds duration) {
        std::this_thread::sleep_for(duration);
      }}) {
  if (constexpr auto max_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::duration::max());
      config_.state_timeout < std::chrono::milliseconds{1} || config_.state_timeout > max_timeout) {
    throw std::invalid_argument(std::format(
        "Unable to configure the Wuji hands: the state timeout must be between 1 and {} "
        "milliseconds.",
        max_timeout.count()));
  }
  if (constexpr auto max_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::duration::max());
      config_.command_timeout < std::chrono::milliseconds{1} ||
      config_.command_timeout > max_timeout) {
    throw std::invalid_argument(std::format(
        "Unable to configure the Wuji hands: the command timeout must be between 1 and {} "
        "milliseconds.",
        max_timeout.count()));
  }
  if (!std::isfinite(config_.effort_limit) || config_.effort_limit <= 0.0F) {
    throw std::invalid_argument("The Wuji hands current limit must be positive.");
  }
}

void WujiHandsSession::initialize(std::unique_ptr<WujiHandsSdk> sdk) {
  const std::lock_guard lock(mutex_);
  if (!sdk) {
    throw std::invalid_argument("The Wuji hands session requires an SDK connection.");
  }
  if (sdk_ || faulted_) {
    throw std::logic_error(
        "The Wuji hands session cannot replace its connection or restart after a fault.");
  }
  sdk_ = std::move(sdk);
}

WujiHandsSession::~WujiHandsSession() {
  try {
    const std::lock_guard lock(mutex_);
    if (!release_locked()) {
      std::fprintf(
          stderr,
          "Unable to power off the hands during cleanup; keep clear until they are powered off. "
          "%s\n",
          last_error_.c_str());
    }
  } catch (const std::exception& error) {
    std::fprintf(
        stderr,
        "Unable to power off the hands during cleanup; keep clear until they are powered off. %s\n",
        error.what());
  } catch (...) {
    std::fputs(
        "Unable to power off the hands during cleanup; keep clear until they are powered off.\n",
        stderr);
  }
}

bool WujiHandsSession::connect() {
  const std::lock_guard lock(mutex_);
  if (faulted_) {
    return false;
  }
  if (!sdk_) {
    return fail("The hands connection has not been initialized.");
  }
  if (connected_) {
    return true;
  }
  if (!resolve_serial_numbers()) {
    return false;
  }
  for (const HandSide side : kHandSides) {
    const std::string& serial =
        side == HandSide::kLeft ? config_.left_serial_number : config_.right_serial_number;
    std::string error;
    try {
      if (sdk_->connect(side, serial, error)) {
        // A connected hand may already be powered, before any state or command is validated.
        hands_[static_cast<std::size_t>(side)].needs_disable = true;
        continue;
      }
    } catch (const std::exception& exception) {
      error = exception.what();
    } catch (...) {
      error = "An unknown error occurred.";
    }
    return fail(std::format("Unable to connect the {} Wuji hand with serial number {}: {}",
                            hand_name(side), serial, error));
  }
  try {
    if (!wait_for_initial_state()) {
      return false;
    }
  } catch (const std::exception& error) {
    return fail(std::format("Unable to read the Wuji hands' initial state: {}", error.what()));
  } catch (...) {
    return fail("Unable to read the Wuji hands' initial state: an unknown error occurred.");
  }
  connected_ = true;
  std::fprintf(stdout, "Connected Wuji hands: left %s, right %s.\n",
               config_.left_serial_number.c_str(), config_.right_serial_number.c_str());
  return true;
}

bool WujiHandsSession::resolve_serial_numbers() {
  if (!config_.left_serial_number.empty() &&
      config_.left_serial_number == config_.right_serial_number) {
    return fail(
        "The Wuji hands need two different serial numbers, one for each hand; set them in the "
        "application configuration.");
  }

  if (!config_.left_serial_number.empty() && !config_.right_serial_number.empty()) {
    return true;
  }
  std::vector<DiscoveredHand> discovered;
  if (std::string error; !sdk_->discover(discovered, error)) {
    return fail("Unable to discover the Wuji hands: " + error);
  }
  for (const HandSide side : kHandSides) {
    std::string& serial =
        side == HandSide::kLeft ? config_.left_serial_number : config_.right_serial_number;
    if (!serial.empty()) {
      continue;
    }
    const std::string& other =
        side == HandSide::kLeft ? config_.right_serial_number : config_.left_serial_number;
    const auto candidates = candidate_serials(discovered, side, other);
    if (candidates.size() != 1U) {
      return fail(std::format(
          "Found {} {} Wuji Hand 2 devices ({}); exactly one is required. Connect one hand "
          "of each side or set explicit serial numbers in the application configuration.",
          candidates.size(), hand_name(side), describe_candidates(candidates)));
    }
    serial = *candidates.begin();
  }
  return true;
}

bool WujiHandsSession::wait_for_initial_state() {
  const SteadyTime started_at = now_();
  while (true) {
    const SteadyTime now = now_();
    bool both_live = true;
    for (const HandSide side : kHandSides) {
      Hand& hand = hands_[static_cast<std::size_t>(side)];
      SteadyTime received_at{};
      const StateStream stream = sdk_->latest_state(side, hand.state, received_at);
      if (stream == StateStream::kEnded) {
        return fail(std::format("The {} Wuji hand ended its state stream while connecting.",
                                hand_name(side)));
      }
      if (stream == StateStream::kLive && now - received_at <= config_.state_timeout) {
        hand.received_at = received_at;
      } else {
        both_live = false;
      }
    }
    if (both_live) {
      return true;
    }
    if (now - started_at >= config_.state_timeout) {
      return fail(std::format(
          "The Wuji hands did not both report a complete state within {} ms of connecting.",
          config_.state_timeout.count()));
    }
    sleep_(kConnectPollInterval);
  }
}

HandsReadStatus WujiHandsSession::read(const HandsState& state) {
  const std::lock_guard lock(mutex_);
  if (faulted_) {
    return HandsReadStatus::kFailed;
  }
  if (!connected_) {
    fail("The Wuji hands were read before they were connected.");
    return HandsReadStatus::kFailed;
  }
  if (state.position.size() != kHandJointCount || state.velocity.size() != kHandJointCount ||
      state.current.size() != kHandJointCount) {
    fail(std::format("The Wuji hands state needs room for {} values in every field.",
                     kHandJointCount));
    return HandsReadStatus::kFailed;
  }
  const auto now = now_();
  if (!check_command_timeout(now) || !refresh_state(now)) {
    return HandsReadStatus::kFailed;
  }

  if (!std::ranges::any_of(hands_, [](const Hand& hand) {
        return !hand.last_read_arrival || hand.received_at > *hand.last_read_arrival;
      })) {
    return HandsReadStatus::kNoNewSample;
  }
  for (const HandSide side : kHandSides) {
    Hand& hand = hands_[static_cast<std::size_t>(side)];
    const std::size_t first = first_joint(side);
    std::ranges::copy(hand.state.position, state.position.begin() + first);
    std::ranges::copy(hand.state.velocity, state.velocity.begin() + first);
    std::ranges::copy(hand.state.effort, state.current.begin() + first);
    hand.last_read_arrival = hand.received_at;
  }
  return HandsReadStatus::kNewSample;
}

bool WujiHandsSession::write(const HandsCommand& command) {
  const std::lock_guard lock(mutex_);
  if (faulted_) {
    return false;
  }
  if (!connected_) {
    return fail("A Wuji hands command arrived before the hands were connected.");
  }
  // Late traffic cannot revive a session whose command deadline has already expired.
  if (!check_command_timeout(now_())) {
    return false;
  }
  // A successful release clears cleanup responsibility. Any new write reclaims it before
  // validation, because either connected hand may have been powered outside this session.
  for (Hand& hand : hands_) {
    if (!hand.enabled) {
      hand.needs_disable = true;
    }
  }
  if (const auto sized =
          [](std::span<const float> values) { return values.size() == kHandJointCount; };
      !sized(command.position) || !sized(command.velocity) || !sized(command.effort) ||
      !sized(command.kp) || !sized(command.kd)) {
    return fail(
        std::format("A Wuji hands command must carry {} values in every field.", kHandJointCount));
  }
  if (!all_finite(command.position) || !all_finite(command.velocity) ||
      !all_finite(command.effort) || !all_finite(command.kp) || !all_finite(command.kd) ||
      std::ranges::any_of(command.kp, [](float gain) { return gain < 0.0F; }) ||
      std::ranges::any_of(command.kd, [](float gain) { return gain < 0.0F; })) {
    return fail("A Wuji hands command contains a non-finite value or a negative gain.");
  }
  if (std::ranges::any_of(command.effort, [](float effort) { return effort != 0.0F; })) {
    return fail(
        "Nonzero joint torque cannot be converted to Wuji motor current without calibration. "
        "Use zero feedforward effort.");
  }
  if (std::ranges::any_of(command.kp, [](float gain) { return gain > kMaxKp; }) ||
      std::ranges::any_of(command.kd, [](float gain) { return gain > kMaxKd; })) {
    return fail(std::format(
        "A Wuji hands command exceeds the proportional gain limit {} A/rad or the derivative "
        "gain limit {} A.s/rad. Motor disable is attempted.",
        kMaxKp, kMaxKd));
  }

  if (!refresh_state(now_())) {
    return false;
  }

  const bool gains_ready = all_gains_positive(command);
  const bool any_enabled =
      std::ranges::any_of(hands_, [](const Hand& hand) { return hand.enabled; });
  if (!gains_ready) {
    if (any_enabled) {
      return fail("A Wuji hands command lost its gains after the hands were powered.");
    }
    // Nothing to command yet: do not request motor enable until the gains arrive.
    return true;
  }
  if (!check_startup_pose(command)) {
    return false;
  }

  // Count SDK-call latency conservatively; commit only if the whole batch is accepted.
  const auto command_started_at = now_();
  for (const HandSide side : kHandSides) {
    try {
      if (!write_hand(side, command)) {
        return false;
      }
    } catch (const std::exception& error) {
      return fail(
          std::format("Unable to command the {} Wuji hand: {}", hand_name(side), error.what()));
    } catch (...) {
      return fail(std::format("Unable to command the {} Wuji hand: an unknown error occurred.",
                              hand_name(side)));
    }
  }
  last_command_at_ = command_started_at;
  return true;
}

bool WujiHandsSession::check_command_timeout(SteadyTime now) {
  if (last_command_at_ && now - *last_command_at_ >= config_.command_timeout) {
    return fail(std::format(
        "The Wuji hands received no accepted command within {} ms. Motor disable is attempted.",
        config_.command_timeout.count()));
  }
  return true;
}

bool WujiHandsSession::check_startup_pose(const HandsCommand& command) {
  for (const HandSide side : kHandSides) {
    const Hand& hand = hands_[static_cast<std::size_t>(side)];
    if (hand.enabled) {
      continue;
    }
    const std::size_t first = first_joint(side);
    for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
      const float error = std::abs(command.position[first + joint] - hand.state.position[joint]);
      if (!(error <= kMaxStartupPositionError)) {
        return fail(std::format(
            "The {} Wuji hand's first command is {:.3f} rad from its measured pose at {}; at "
            "most {} rad is allowed before powering it.",
            hand_name(side), error, kHandJointNames[first + joint], kMaxStartupPositionError));
      }
    }
  }

  return true;
}

bool WujiHandsSession::write_hand(HandSide side, const HandsCommand& command) {
  Hand& hand = hands_[static_cast<std::size_t>(side)];
  const std::size_t first = first_joint(side);
  HandGains kp{};
  HandGains kd{};
  for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
    kp[joint] = command.kp[first + joint];
    kd[joint] = command.kd[first + joint];
  }

  std::string error;
  if (!hand.enabled) {
    // Publish a hold before changing gains: the hand may already be powered with a stale target.
    // This cycle sends only the measured pose with zero velocity and current.
    if (!sdk_->send(side, HandJoints{.position = hand.state.position}, error)) {
      return fail(std::format("Unable to send the {} Wuji hand its starting hold: {}",
                              hand_name(side), error));
    }
  }
  if (kp != hand.applied_kp || kd != hand.applied_kd) {
    if (!sdk_->set_gains(side, kp, kd, config_.effort_limit, error)) {
      return fail(
          std::format("Unable to set the {} Wuji hand's gains: {}", hand_name(side), error));
    }
    hand.applied_kp = kp;
    hand.applied_kd = kd;
  }
  if (!hand.enabled) {
    if (!sdk_->enable(side, error)) {
      return fail(std::format("Unable to power the {} Wuji hand: {}", hand_name(side), error));
    }
    hand.enabled = true;
    return true;
  }

  HandJoints hand_command{};
  for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
    hand_command.position[joint] = command.position[first + joint];
    hand_command.velocity[joint] = command.velocity[first + joint];
    hand_command.effort[joint] = 0.0F;  // Native feedforward current, not joint torque.
  }
  if (!sdk_->send(side, hand_command, error)) {
    return fail(
        std::format("Unable to send the {} Wuji hand its command: {}", hand_name(side), error));
  }
  return true;
}

bool WujiHandsSession::release() {
  const std::lock_guard lock(mutex_);
  return release_locked();
}

bool WujiHandsSession::enabled() const {
  const std::lock_guard lock(mutex_);
  return std::ranges::all_of(hands_, [](const Hand& hand) { return hand.enabled; });
}

std::string WujiHandsSession::last_error_message() const {
  const std::lock_guard lock(mutex_);
  return last_error_;
}

bool WujiHandsSession::fail(std::string message) {
  faulted_ = true;
  complete_error_sentence(message);
  last_error_ = std::move(message);
  release_locked();
  return false;
}

bool WujiHandsSession::release_locked() {
  bool released = true;
  for (const HandSide side : kHandSides) {
    Hand& hand = hands_[static_cast<std::size_t>(side)];
    if (!hand.needs_disable) {
      continue;
    }
    std::string error;
    bool disabled = false;
    try {
      disabled = sdk_->disable(side, error);
    } catch (const std::exception& exception) {
      error = std::format("Powering off the hand raised an exception: {}", exception.what());
    } catch (...) {
      error = "Powering off the hand raised an unknown exception.";
    }
    if (!disabled) {
      released = false;
      faulted_ = true;
      last_error_ += std::format("{}The {} Wuji hand did not confirm it was unpowered: {}",
                                 last_error_.empty() ? "" : " ", hand_name(side), error);
      complete_error_sentence(last_error_);
      continue;
    }
    hand.enabled = false;
    hand.needs_disable = false;
  }
  if (released) {
    last_command_at_.reset();
  }
  return released;
}

bool WujiHandsSession::refresh_state(SteadyTime now) {
  try {
    for (const HandSide side : kHandSides) {
      Hand& hand = hands_[static_cast<std::size_t>(side)];
      HandJoints state{};
      SteadyTime received_at{};
      const StateStream stream = sdk_->latest_state(side, state, received_at);
      if (stream == StateStream::kEnded) {
        return fail(std::format("The {} Wuji hand ended its state stream.", hand_name(side)));
      }
      if (stream == StateStream::kWaiting) {
        return fail(std::format("The {} Wuji hand stopped reporting its state.", hand_name(side)));
      }
      if (now - received_at > config_.state_timeout) {
        return fail(std::format("The {} Wuji hand has not reported a new state for over {} ms.",
                                hand_name(side), config_.state_timeout.count()));
      }
      hand.state = state;
      hand.received_at = received_at;
    }
  } catch (const std::exception& error) {
    return fail(std::format("Unable to read the Wuji hands' state: {}", error.what()));
  } catch (...) {
    return fail("Unable to read the Wuji hands' state: an unknown error occurred.");
  }
  return true;
}

}  // namespace isaac::os::wuji_hands
