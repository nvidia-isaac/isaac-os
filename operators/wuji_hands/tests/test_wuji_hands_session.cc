/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "operators/wuji_hands/wuji_hands_session.h"

namespace isaac::os::wuji_hands {
namespace {

using namespace std::chrono_literals;
using SteadyTime = std::chrono::steady_clock::time_point;

struct UnknownSdkFailure {};

/// What the simulated hands report, and every call the session made.
struct HandsRecord {
  struct Hand {
    std::string connected_serial;
    StateStream stream{StateStream::kLive};
    HandJoints state{};
    HandJoints target{};
    SteadyTime received_at{};
    bool connect_ok{true};
    bool throw_on_connect{false};
    bool throw_unknown_on_connect{false};
    std::string connect_error{"no such device"};
    bool throw_on_state{false};
    bool throw_unknown_on_state{false};
    bool set_gains_ok{true};
    bool throw_on_set_gains{false};
    bool send_ok{true};
    std::function<void()> before_send;
    bool throw_on_send{false};
    bool throw_unknown_on_send{false};
    bool enable_ok{true};
    bool throw_on_enable{false};
    bool power_on_despite_enable_failure{false};
    bool disable_ok{true};
    std::string disable_error{"disable failed"};
    bool throw_on_disable{false};
    bool powered{false};
    std::vector<HandJoints> sent;
    std::vector<HandGains> kp;
    std::vector<HandJoints> targets_at_gain_change;
    std::vector<bool> powered_at_gain_change;
  };
  std::array<Hand, kHandCount> hands{};
  /// Each call in order, as "<side> <action>".
  std::vector<std::string> calls;
  std::vector<DiscoveredHand> discovered{{"R1", HandSide::kRight}, {"L1", HandSide::kLeft}};
  bool discovery_ok{true};
  int discovery_calls{};

  Hand& operator[](HandSide side) { return hands[static_cast<std::size_t>(side)]; }
};

class FakeWujiHandsSdk final : public WujiHandsSdk {
 public:
  explicit FakeWujiHandsSdk(std::shared_ptr<HandsRecord> record) : record_(std::move(record)) {}

  bool discover(std::vector<DiscoveredHand>& hands, std::string& error) override {
    ++record_->discovery_calls;
    hands = record_->discovered;
    error = "scan failed";
    return record_->discovery_ok;
  }

  bool connect(HandSide side, const std::string& serial_number, std::string& error) override {
    note(side, "connect");
    (*record_)[side].connected_serial = serial_number;
    if ((*record_)[side].throw_on_connect) {
      throw std::runtime_error("Simulated connection exception.");
    }
    if ((*record_)[side].throw_unknown_on_connect) {
      throw UnknownSdkFailure{};
    }
    error = (*record_)[side].connect_error;
    return (*record_)[side].connect_ok;
  }
  StateStream latest_state(HandSide side, HandJoints& state, SteadyTime& received_at) override {
    const HandsRecord::Hand& hand = (*record_)[side];
    if (hand.throw_on_state) {
      throw std::runtime_error("Simulated state exception.");
    }
    if (hand.throw_unknown_on_state) {
      throw UnknownSdkFailure{};
    }
    if (hand.stream == StateStream::kLive) {
      state = hand.state;
      received_at = hand.received_at;
    }
    return hand.stream;
  }
  bool set_gains(HandSide side, const HandGains& kp, const HandGains&, float,
                 std::string& error) override {
    note(side, "set_gains");
    auto& hand = (*record_)[side];
    hand.targets_at_gain_change.push_back(hand.target);
    hand.powered_at_gain_change.push_back(hand.powered);
    hand.kp.push_back(kp);
    if (hand.throw_on_set_gains) {
      throw std::runtime_error("Simulated gain-setting exception.");
    }
    error = "gains rejected";
    return hand.set_gains_ok;
  }
  bool send(HandSide side, const HandJoints& command, std::string& error) override {
    note(side, "send");
    auto& hand = (*record_)[side];
    if (hand.before_send) {
      hand.before_send();
    }
    hand.sent.push_back(command);
    if (hand.send_ok) {
      hand.target = command;
    }
    if (hand.throw_on_send) {
      throw std::runtime_error("Simulated command-send exception.");
    }
    if (hand.throw_unknown_on_send) {
      throw UnknownSdkFailure{};
    }
    error = "send failed";
    return hand.send_ok;
  }
  bool enable(HandSide side, std::string& error) override {
    note(side, "enable");
    error = "enable failed";
    (*record_)[side].powered =
        (*record_)[side].enable_ok || (*record_)[side].power_on_despite_enable_failure;
    if ((*record_)[side].throw_on_enable) {
      throw std::runtime_error("Simulated motor-enable exception.");
    }
    return (*record_)[side].enable_ok;
  }
  bool disable(HandSide side, std::string& error) override {
    note(side, "disable");
    if ((*record_)[side].throw_on_disable) {
      throw std::runtime_error("Simulated hand power-off exception.");
    }
    error = (*record_)[side].disable_error;
    if ((*record_)[side].disable_ok) {
      (*record_)[side].powered = false;
    }
    return (*record_)[side].disable_ok;
  }

 private:
  void note(HandSide side, const std::string& action) {
    record_->calls.push_back(std::string{hand_name(side)} + " " + action);
  }

 public:
  std::shared_ptr<HandsRecord> record_;
};

/// Room for both hands' state.
struct StateArrays {
  std::array<float, kHandJointCount> position{};
  std::array<float, kHandJointCount> velocity{};
  std::array<float, kHandJointCount> current{};

  [[nodiscard]] HandsState view() { return {position, velocity, current}; }
};

/// Both fields of a command for every joint, with gains inside the envelope.
struct CommandArrays {
  std::array<float, kHandJointCount> position{};
  std::array<float, kHandJointCount> velocity{};
  std::array<float, kHandJointCount> effort{};
  std::array<float, kHandJointCount> kp{};
  std::array<float, kHandJointCount> kd{};

  CommandArrays() {
    kp.fill(3.0F);
    kd.fill(0.1F);
  }

  [[nodiscard]] HandsCommand view() const { return {position, velocity, effort, kp, kd}; }
};

class WujiHandsSessionTest : public ::testing::Test {
 protected:
  WujiHandsSessionTest() {
    for (const HandSide side : kHandSides) {
      for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
        (*record_)[side].state.position[joint] =
            0.01F * static_cast<float>(first_joint(side) + joint);
      }
      (*record_)[side].received_at = now_;
    }
  }

  std::unique_ptr<WujiHandsSession> make_session(WujiHandsConfig config = {
                                                     .left_serial_number = "L1",
                                                     .right_serial_number = "R1"}) {
    return std::make_unique<WujiHandsSession>(
        std::make_unique<FakeWujiHandsSdk>(record_), std::move(config), [this] { return now_; },
        [this](std::chrono::milliseconds duration) { now_ += duration; });
  }

  /// A command that holds each joint at its measured position.
  [[nodiscard]] CommandArrays hold_command() const {
    CommandArrays command;
    for (const HandSide side : kHandSides) {
      for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
        command.position[first_joint(side) + joint] =
            record_->hands[static_cast<std::size_t>(side)].state.position[joint];
      }
    }
    return command;
  }

  void advance(std::chrono::milliseconds duration, bool hands_report = true) {
    now_ += duration;
    if (hands_report) {
      for (HandsRecord::Hand& hand : record_->hands) {
        hand.received_at = now_;
      }
    }
  }

 public:
  std::shared_ptr<HandsRecord> record_ = std::make_shared<HandsRecord>();
  SteadyTime now_{std::chrono::seconds{100}};
};

TEST_F(WujiHandsSessionTest, DeferredConnectionStaysUnpoweredAndCannotBeReplaced) {
  WujiHandsSession session{WujiHandsConfig{.left_serial_number = "L1", .right_serial_number = "R1"},
                           [this] { return now_; }};
  EXPECT_TRUE(session.release());
  EXPECT_FALSE(session.enabled());
  session.initialize(std::make_unique<FakeWujiHandsSdk>(record_));
  EXPECT_THROW(session.initialize(std::make_unique<FakeWujiHandsSdk>(record_)), std::logic_error);
  ASSERT_TRUE(session.connect());
  EXPECT_FALSE(session.enabled());
  EXPECT_TRUE(session.release());
}

TEST_F(WujiHandsSessionTest, ConnectBeforeInitializationLatchesFailure) {
  WujiHandsSession session{WujiHandsConfig{}};
  EXPECT_FALSE(session.connect());
  EXPECT_THROW(session.initialize(std::make_unique<FakeWujiHandsSdk>(record_)), std::logic_error);
  EXPECT_TRUE(session.release());
}

class InvalidWujiHandsSessionTimeout
    : public WujiHandsSessionTest,
      public ::testing::WithParamInterface<std::chrono::milliseconds> {};

TEST_P(InvalidWujiHandsSessionTimeout, RejectsOutsideTheSteadyClockRange) {
  WujiHandsConfig config;
  config.state_timeout = GetParam();
  EXPECT_THROW(make_session(config), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(RejectedDurations, InvalidWujiHandsSessionTimeout,
                         ::testing::Values(0ms, -1ms, std::chrono::milliseconds::max()));

TEST_F(WujiHandsSessionTest, ConnectsWithTheLargestRepresentableTimeout) {
  WujiHandsConfig config;
  config.state_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::duration::max());
  auto session = make_session(config);
  ASSERT_TRUE(session->connect()) << session->last_error_message();
}

TEST_F(WujiHandsSessionTest, ConnectsEachHandBySerialNumber) {
  auto session = make_session();
  ASSERT_TRUE(session->connect()) << session->last_error_message();
  EXPECT_EQ((*record_)[HandSide::kLeft].connected_serial, "L1");
  EXPECT_EQ((*record_)[HandSide::kRight].connected_serial, "R1");
  EXPECT_EQ(record_->discovery_calls, 0);
}

TEST_F(WujiHandsSessionTest, DiscoversHandsBySideWithoutPoweringThem) {
  auto session = make_session({});
  ASSERT_TRUE(session->connect()) << session->last_error_message();
  EXPECT_EQ(record_->discovery_calls, 1);
  EXPECT_EQ((*record_)[HandSide::kLeft].connected_serial, "L1");
  EXPECT_EQ((*record_)[HandSide::kRight].connected_serial, "R1");
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left connect", "right connect"}));
  EXPECT_FALSE(session->enabled());
}

TEST_F(WujiHandsSessionTest, AllowsOneExplicitSerialAlongsideDiscovery) {
  record_->discovered.emplace_back("L2", HandSide::kLeft);
  auto session = make_session({.left_serial_number = "L2"});
  ASSERT_TRUE(session->connect()) << session->last_error_message();
  EXPECT_EQ((*record_)[HandSide::kLeft].connected_serial, "L2");
  EXPECT_EQ((*record_)[HandSide::kRight].connected_serial, "R1");
}

TEST_F(WujiHandsSessionTest, AllowsAnExplicitRightHandAlongsideDiscovery) {
  record_->discovered.emplace_back("R2", HandSide::kRight);
  auto session = make_session({.right_serial_number = "R2"});
  ASSERT_TRUE(session->connect()) << session->last_error_message();
  EXPECT_EQ((*record_)[HandSide::kLeft].connected_serial, "L1");
  EXPECT_EQ((*record_)[HandSide::kRight].connected_serial, "R2");
}

TEST_F(WujiHandsSessionTest, RefusesAmbiguousDiscoveryBeforeConnectingEitherHand) {
  record_->discovered.emplace_back("R2", HandSide::kRight);
  auto session = make_session({});
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("2 right"), std::string::npos);
  EXPECT_NE(session->last_error_message().find("R1, R2"), std::string::npos);
  EXPECT_TRUE(record_->calls.empty());
}

TEST_F(WujiHandsSessionTest, RefusesMissingHandsAndLatchesDiscoveryFailure) {
  record_->discovered = {{"L1", HandSide::kLeft}};
  auto session = make_session({});
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("0 right"), std::string::npos);
  record_->discovered.emplace_back("R1", HandSide::kRight);
  EXPECT_FALSE(session->connect());
  EXPECT_EQ(record_->discovery_calls, 1);
  EXPECT_TRUE(record_->calls.empty());
}

TEST_F(WujiHandsSessionTest, ReportsScanErrorsWithoutConnecting) {
  record_->discovery_ok = false;
  auto session = make_session({});
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("scan failed"), std::string::npos);
  EXPECT_TRUE(record_->calls.empty());
}

TEST_F(WujiHandsSessionTest, DeduplicatesDiscoveredSerialNumbers) {
  record_->discovered.emplace_back("L1", HandSide::kLeft);
  auto session = make_session({});
  EXPECT_TRUE(session->connect());
}

TEST_F(WujiHandsSessionTest, DoesNotSelectTheSameSerialForBothHands) {
  record_->discovered = {{"S1", HandSide::kRight}};
  auto session = make_session({.left_serial_number = "S1"});
  EXPECT_FALSE(session->connect());
  EXPECT_TRUE(record_->calls.empty());
}

TEST_F(WujiHandsSessionTest, RefusesSharedSerialNumbers) {
  auto session = make_session({.left_serial_number = "S1", .right_serial_number = "S1"});
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("two different serial numbers"), std::string::npos);
  EXPECT_TRUE(record_->calls.empty());
}

TEST_F(WujiHandsSessionTest, ReportsAHandThatCannotConnect) {
  (*record_)[HandSide::kRight].connect_ok = false;
  auto session = make_session();
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("right Wuji hand with serial number R1"),
            std::string::npos);
}

enum class ConnectionFailure { kReturn, kException, kUnknownException };

class WujiHandsPartialConnection
    : public WujiHandsSessionTest,
      public ::testing::WithParamInterface<std::pair<HandSide, ConnectionFailure>> {};

TEST_P(WujiHandsPartialConnection, CleansUpOnlySuccessfullyConnectedPoweredHands) {
  const auto [side, failure] = GetParam();
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto& failed = (*record_)[side];
  failed.connect_ok = false;
  failed.throw_on_connect = failure == ConnectionFailure::kException;
  failed.throw_unknown_on_connect = failure == ConnectionFailure::kUnknownException;
  auto session = make_session();
  EXPECT_FALSE(session->connect());
  if (side == HandSide::kLeft) {
    EXPECT_EQ(record_->calls, (std::vector<std::string>{"left connect"}));
    EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  } else {
    EXPECT_EQ(record_->calls,
              (std::vector<std::string>{"left connect", "right connect", "left disable"}));
    EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  }
  EXPECT_TRUE((*record_)[HandSide::kRight].powered);
  const auto calls_after_failure = record_->calls;
  EXPECT_FALSE(session->connect());
  session.reset();
  EXPECT_EQ(record_->calls, calls_after_failure);
}

INSTANTIATE_TEST_SUITE_P(
    FailedConnections, WujiHandsPartialConnection,
    ::testing::Values(std::pair{HandSide::kLeft, ConnectionFailure::kReturn},
                      std::pair{HandSide::kLeft, ConnectionFailure::kException},
                      std::pair{HandSide::kLeft, ConnectionFailure::kUnknownException},
                      std::pair{HandSide::kRight, ConnectionFailure::kReturn},
                      std::pair{HandSide::kRight, ConnectionFailure::kException},
                      std::pair{HandSide::kRight, ConnectionFailure::kUnknownException}));

enum class FeedbackFailure { kWaiting, kEnded, kStale, kException, kUnknownException };

void fail_feedback(HandsRecord::Hand& hand, FeedbackFailure failure) {
  switch (failure) {
    case FeedbackFailure::kWaiting:
      hand.stream = StateStream::kWaiting;
      break;
    case FeedbackFailure::kEnded:
      hand.stream = StateStream::kEnded;
      break;
    case FeedbackFailure::kStale:
      hand.received_at -= 1s;
      break;
    case FeedbackFailure::kException:
      hand.throw_on_state = true;
      break;
    case FeedbackFailure::kUnknownException:
      hand.throw_unknown_on_state = true;
      break;
  }
}

class WujiHandsFeedbackFailure : public WujiHandsSessionTest,
                                 public ::testing::WithParamInterface<FeedbackFailure> {};

TEST_P(WujiHandsFeedbackFailure, CleansUpPoweredHandsWhenInitialFeedbackFails) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  fail_feedback((*record_)[HandSide::kRight], GetParam());
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  EXPECT_FALSE(session->connect());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left connect", "right connect",
                                                      "left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_FALSE(session->connect());
}

TEST_P(WujiHandsFeedbackFailure, CleansUpPoweredHandsWhenFirstWriteFeedbackFails) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  ASSERT_TRUE(session->connect());
  fail_feedback((*record_)[HandSide::kLeft], GetParam());
  record_->calls.clear();
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_P(WujiHandsFeedbackFailure, CleansUpPoweredHandsWhenFirstReadFeedbackFails) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  ASSERT_TRUE(session->connect());
  fail_feedback((*record_)[HandSide::kRight], GetParam());
  record_->calls.clear();
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_P(WujiHandsFeedbackFailure, ChecksFeedbackWhileWaitingForCommandGains) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  command.kp.fill(0.0F);
  record_->calls.clear();
  EXPECT_TRUE(session->write(command.view()));
  EXPECT_TRUE(session->write(command.view()));
  EXPECT_TRUE(record_->calls.empty());
  EXPECT_FALSE(session->enabled());
  fail_feedback((*record_)[HandSide::kRight], GetParam());

  EXPECT_FALSE(session->write(command.view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  record_->calls.clear();
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_TRUE(record_->calls.empty());
}

INSTANTIATE_TEST_SUITE_P(InvalidFeedback, WujiHandsFeedbackFailure,
                         ::testing::Values(FeedbackFailure::kWaiting, FeedbackFailure::kEnded,
                                           FeedbackFailure::kStale, FeedbackFailure::kException,
                                           FeedbackFailure::kUnknownException));

enum class RejectedStartupCommand { kPose, kSize, kNonfinite };

class WujiHandsRejectedStartupCommand
    : public WujiHandsSessionTest,
      public ::testing::WithParamInterface<RejectedStartupCommand> {};

TEST_P(WujiHandsRejectedStartupCommand, CleansUpPoweredHandsBeforeAnyCommandSideEffect) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  if (GetParam() == RejectedStartupCommand::kPose) {
    command.position[25] += 0.2F;
  } else if (GetParam() == RejectedStartupCommand::kNonfinite) {
    command.position[0] = std::numeric_limits<float>::quiet_NaN();
  }
  auto view = command.view();
  if (GetParam() == RejectedStartupCommand::kSize) {
    view.position = {};
  }
  record_->calls.clear();
  EXPECT_FALSE(session->write(view));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

INSTANTIATE_TEST_SUITE_P(InvalidCommands, WujiHandsRejectedStartupCommand,
                         ::testing::Values(RejectedStartupCommand::kPose,
                                           RejectedStartupCommand::kSize,
                                           RejectedStartupCommand::kNonfinite));

TEST_F(WujiHandsSessionTest, DestructionDisablesConnectedHandsWithoutAnyWrite) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  record_->calls.clear();
  session.reset();
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, RetriesFailedCleanupAfterInitialFeedbackFailure) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  (*record_)[HandSide::kRight].stream = StateStream::kEnded;
  (*record_)[HandSide::kLeft].disable_ok = false;
  auto session = make_session();
  ASSERT_FALSE(session->connect());
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_NE(session->last_error_message().find("left Wuji hand did not confirm"),
            std::string::npos);
  record_->calls.clear();
  EXPECT_FALSE(session->release());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
  (*record_)[HandSide::kLeft].disable_ok = true;
  record_->calls.clear();
  session.reset();
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
}

TEST_F(WujiHandsSessionTest, RearmsCleanupAfterReleasingConnectedHandsWithoutAWrite) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  EXPECT_TRUE(session->release());
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_TRUE(record_->calls.empty());
  ASSERT_TRUE(session->write(hold_command().view()));
  record_->calls.clear();
  session.reset();
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, CleansUpARejectedWriteAfterReleaseAndExternalPowerOn) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->release());
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  record_->calls.clear();
  EXPECT_FALSE(session->write(HandsCommand{}));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, ReadingAfterReleaseDoesNotReclaimCleanup) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->release());
  record_->calls.clear();
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(session->release());
  session.reset();
  EXPECT_TRUE(record_->calls.empty());
}

class WujiHandsConnectionDiagnostic
    : public WujiHandsSessionTest,
      public ::testing::WithParamInterface<std::pair<std::string, std::string>> {};

TEST_P(WujiHandsConnectionDiagnostic, PreservesSdkDetailsAndCompletesTheMessage) {
  const auto& [detail, ending] = GetParam();
  (*record_)[HandSide::kRight].connect_ok = false;
  (*record_)[HandSide::kRight].connect_error = detail;
  auto session = make_session();
  ASSERT_FALSE(session->connect());
  EXPECT_EQ(session->last_error_message(),
            "Unable to connect the right Wuji hand with serial number R1" + ending);
}

INSTANTIATE_TEST_SUITE_P(SdkDetails, WujiHandsConnectionDiagnostic,
                         ::testing::Values(std::pair{"no such device", ": no such device."},
                                           std::pair{"no such device. \t\n", ": no such device."},
                                           std::pair{"USB lost!\r\n", ": USB lost!"},
                                           std::pair{"Device busy? ", ": Device busy?"},
                                           std::pair{"", "."}, std::pair{" \t\n", "."}));

TEST_F(WujiHandsSessionTest, WaitsForBothHandsToReportBeforeConnecting) {
  (*record_)[HandSide::kLeft].stream = StateStream::kWaiting;
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  EXPECT_FALSE(session->connect());
  EXPECT_NE(session->last_error_message().find("did not both report"), std::string::npos);
}

TEST_F(WujiHandsSessionTest, ReadsBothHandsInGraphOrder) {
  (*record_)[HandSide::kLeft].state.effort.fill(1.25F);
  (*record_)[HandSide::kRight].state.effort.fill(0.75F);
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  StateArrays state;
  ASSERT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  for (std::size_t joint = 0; joint < kHandJointCount; ++joint) {
    EXPECT_FLOAT_EQ(state.position[joint], 0.01F * static_cast<float>(joint)) << joint;
    EXPECT_FLOAT_EQ(state.current[joint], joint < kJointsPerHand ? 1.25F : 0.75F) << joint;
  }
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNoNewSample);
  advance(20ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
}

TEST_F(WujiHandsSessionTest, ReportsEitherHandNewStateIndependently) {
  using enum HandSide;
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  StateArrays state;
  ASSERT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);

  now_ += 20ms;
  (*record_)[kRight].received_at = now_;
  ASSERT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);

  // This left-hand sample is new for that hand but older than the latest right-hand sample.
  (*record_)[kLeft].received_at = now_ - 10ms;
  (*record_)[kLeft].state.position[0] = 0.5F;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_FLOAT_EQ(state.position[0], 0.5F);
}

TEST_F(WujiHandsSessionTest, FailsWhenAHandStopsReporting) {
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 100ms,
                               .command_timeout = 5s});
  ASSERT_TRUE(session->connect());
  StateArrays state;
  ASSERT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  advance(101ms, /*hands_report=*/false);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_NE(session->last_error_message().find("has not reported a new state"), std::string::npos);
}

TEST_F(WujiHandsSessionTest, FailsWhenAStreamEnds) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  (*record_)[HandSide::kRight].stream = StateStream::kEnded;
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_NE(session->last_error_message().find("right Wuji hand ended"), std::string::npos);
}

TEST_F(WujiHandsSessionTest, StaysUnpoweredUntilEveryJointHasGains) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  command.kd[7] = 0.0F;
  EXPECT_TRUE(session->write(command.view()));
  EXPECT_FALSE(session->enabled());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left connect", "right connect"}));
}

TEST_F(WujiHandsSessionTest, RetriesCleanupAfterFeedbackExpiresWithIncompleteGains) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session({.left_serial_number = "L1",
                               .right_serial_number = "R1",
                               .state_timeout = 50ms,
                               .command_timeout = 5s});
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  command.kd[7] = 0.0F;
  EXPECT_TRUE(session->write(command.view()));
  advance(51ms, false);
  (*record_)[HandSide::kLeft].disable_ok = false;
  record_->calls.clear();
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_NE(session->last_error_message().find("has not reported a new state"), std::string::npos);
  EXPECT_NE(session->last_error_message().find("left Wuji hand did not confirm"),
            std::string::npos);
  (*record_)[HandSide::kLeft].disable_ok = true;
  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE(session->write(command.view()));
}

TEST_F(WujiHandsSessionTest, PowersEachHandFromAHoldAtItsMeasuredPose) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  command.position[3] += 0.05F;  // Within the startup tolerance.
  ASSERT_TRUE(session->write(command.view())) << session->last_error_message();
  EXPECT_TRUE(session->enabled());

  const std::vector<std::string> expected{"left connect",    "right connect", "left send",
                                          "left set_gains",  "left enable",   "right send",
                                          "right set_gains", "right enable"};
  EXPECT_EQ(record_->calls, expected);
  // The first cycle only holds the measured pose rather than sending the command.
  const HandsRecord::Hand& left = (*record_)[HandSide::kLeft];
  EXPECT_FLOAT_EQ(left.sent.back().position[3], left.state.position[3]);

  // Later cycles send the command itself, without reapplying unchanged gains.
  record_->calls.clear();
  ASSERT_TRUE(session->write(command.view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left send", "right send"}));
  EXPECT_FLOAT_EQ(left.sent.back().position[3], command.position[3]);
  for (const auto& hand : record_->hands) {
    for (float current : hand.sent.back().effort) {
      EXPECT_FLOAT_EQ(current, 0.0F);
    }
  }
}

TEST_F(WujiHandsSessionTest, ReplacesAPoweredHandsStaleTargetBeforeApplyingGains) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
    hand.target.position.fill(2.0F);
    hand.target.velocity.fill(3.0F);
    hand.target.effort.fill(1.0F);
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  command.position[3] += 0.05F;
  command.velocity.fill(0.25F);
  ASSERT_TRUE(session->write(command.view()));
  for (const auto& hand : record_->hands) {
    ASSERT_EQ(hand.targets_at_gain_change.size(), 1U);
    ASSERT_EQ(hand.powered_at_gain_change.size(), 1U);
    EXPECT_TRUE(hand.powered_at_gain_change.front());
    const auto& target = hand.targets_at_gain_change.front();
    EXPECT_EQ(target.position, hand.state.position);
    EXPECT_EQ(target.velocity, (std::array<float, kJointsPerHand>{}));
    EXPECT_EQ(target.effort, (std::array<float, kJointsPerHand>{}));
    ASSERT_EQ(hand.sent.size(), 1U);
    EXPECT_EQ(hand.sent.front().position, hand.state.position);
  }
  ASSERT_TRUE(session->write(command.view()));
  EXPECT_EQ((*record_)[HandSide::kLeft].target.position[3], command.position[3]);
  EXPECT_EQ((*record_)[HandSide::kLeft].target.velocity[3], 0.25F);
  for (const auto& hand : record_->hands) {
    EXPECT_EQ(hand.kp.size(), 1U);
  }
}

enum class StartupCall { kHold, kGains, kEnable };

class WujiHandsStartupFailure
    : public WujiHandsSessionTest,
      public ::testing::WithParamInterface<std::tuple<HandSide, StartupCall, bool>> {};

TEST_P(WujiHandsStartupFailure, DisablesBothPoweredHandsAndLatchesTheFailure) {
  const auto [side, call, throws] = GetParam();
  for (auto& hand : record_->hands) {
    hand.powered = true;
    hand.target.position.fill(2.0F);
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  auto& hand = (*record_)[side];
  switch (call) {
    case StartupCall::kHold:
      hand.send_ok = throws;
      hand.throw_on_send = throws;
      break;
    case StartupCall::kGains:
      hand.set_gains_ok = throws;
      hand.throw_on_set_gains = throws;
      break;
    case StartupCall::kEnable:
      hand.enable_ok = throws;
      hand.power_on_despite_enable_failure = true;
      hand.throw_on_enable = throws;
      break;
  }
  record_->calls.clear();
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_FALSE(session->enabled());
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_EQ(std::ranges::count(record_->calls, "left disable"), 1);
  EXPECT_EQ(std::ranges::count(record_->calls, "right disable"), 1);
  EXPECT_NE(session->last_error_message().find(hand_name(side)), std::string::npos);
  const auto calls_after_failure = record_->calls;
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_EQ(record_->calls, calls_after_failure);
}

INSTANTIATE_TEST_SUITE_P(StartupFailures, WujiHandsStartupFailure,
                         ::testing::Combine(::testing::Values(HandSide::kLeft, HandSide::kRight),
                                            ::testing::Values(StartupCall::kHold,
                                                              StartupCall::kGains,
                                                              StartupCall::kEnable),
                                            ::testing::Bool()));

TEST_F(WujiHandsSessionTest, RetriesPeerCleanupAfterTheFirstStartupHoldFails) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  (*record_)[HandSide::kLeft].send_ok = false;
  (*record_)[HandSide::kRight].disable_ok = false;
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_TRUE((*record_)[HandSide::kRight].powered);
  EXPECT_NE(session->last_error_message().find("right Wuji hand did not confirm"),
            std::string::npos);
  (*record_)[HandSide::kRight].disable_ok = true;
  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, DisablesBothHandsAfterAnUnknownStartupException) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  (*record_)[HandSide::kLeft].throw_unknown_on_send = true;
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_NE(session->last_error_message().find("unknown error"), std::string::npos);
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, RefusesToPowerAHandFarFromItsFirstCommand) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  command.position[25] += 0.2F;
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_NE(session->last_error_message().find("r_index_finger_mcp_abd"), std::string::npos);
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, UnpowersAHandWhoseEnableTakesEffectButReportsFailure) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  (*record_)[HandSide::kRight].enable_ok = false;
  (*record_)[HandSide::kRight].power_on_despite_enable_failure = true;

  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_FALSE(session->enabled());
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_EQ(record_->calls,
            (std::vector<std::string>{
                "left connect", "right connect", "left send", "left set_gains", "left enable",
                "right send", "right set_gains", "right enable", "left disable", "right disable"}));
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, DestructionRetriesPowerOffAfterAnAmbiguousEnable) {
  using enum HandSide;
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  (*record_)[kLeft].enable_ok = false;
  (*record_)[kLeft].power_on_despite_enable_failure = true;
  (*record_)[kLeft].disable_ok = false;

  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_TRUE((*record_)[kLeft].powered);
  EXPECT_FALSE(session->enabled());
  EXPECT_FALSE(session->release());
  EXPECT_NE(session->last_error_message().find("did not confirm it was unpowered"),
            std::string::npos);

  (*record_)[kLeft].disable_ok = true;
  record_->calls.clear();
  session.reset();
  EXPECT_FALSE((*record_)[kLeft].powered);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
}

TEST_F(WujiHandsSessionTest, RefusesGainsAboveTheEnvelope) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  command.kp[0] = 6.0F;
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
}

TEST_F(WujiHandsSessionTest, RejectsUncalibratedTorqueBeforeEnablingMotors) {
  for (auto& hand : record_->hands) {
    hand.powered = true;
  }
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  command.effort[0] = 0.1F;
  record_->calls.clear();
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_NE(session->last_error_message().find("without calibration"), std::string::npos);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, AttemptsDisableWhenTorqueArrivesAfterEnable) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  ASSERT_TRUE(session->write(command.view()));
  command.effort[0] = -0.1F;
  record_->calls.clear();
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
}

TEST_F(WujiHandsSessionTest, ReappliesGainsOnlyWhenTheyChange) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  ASSERT_TRUE(session->write(command.view()));
  command.kp.fill(2.0F);
  record_->calls.clear();
  ASSERT_TRUE(session->write(command.view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left set_gains", "left send",
                                                      "right set_gains", "right send"}));
}

TEST_F(WujiHandsSessionTest, UnpowersBothHandsWhenOneFails) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  const CommandArrays command = hold_command();
  ASSERT_TRUE(session->write(command.view()));
  (*record_)[HandSide::kRight].send_ok = false;
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);

  // Faults latch.
  (*record_)[HandSide::kRight].send_ok = true;
  EXPECT_FALSE(session->write(command.view()));
}

TEST_F(WujiHandsSessionTest, FailsIfGainsDisappearAfterPowering) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  CommandArrays command = hold_command();
  ASSERT_TRUE(session->write(command.view()));
  command.kp.fill(0.0F);
  EXPECT_FALSE(session->write(command.view()));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
}

TEST_F(WujiHandsSessionTest, ReleaseAndDestructionUnpowerBothHands) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  ASSERT_TRUE(session->release());
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);

  ASSERT_TRUE(session->write(hold_command().view()));
  EXPECT_TRUE(session->enabled());
  session.reset();
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, ReportsAHandThatDoesNotConfirmItIsUnpowered) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  EXPECT_FALSE(session->release());
  EXPECT_NE(session->last_error_message().find("did not confirm it was unpowered"),
            std::string::npos);
}

TEST_F(WujiHandsSessionTest, CompletesEachDirectReleaseErrorAndRetry) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  (*record_)[HandSide::kLeft].disable_error = "power failed\n";
  (*record_)[HandSide::kRight].disable_ok = false;
  (*record_)[HandSide::kRight].disable_error = "USB lost!\t";
  ASSERT_FALSE(session->release());
  const std::string initial =
      "The left Wuji hand did not confirm it was unpowered: power failed. "
      "The right Wuji hand did not confirm it was unpowered: USB lost!";
  EXPECT_EQ(session->last_error_message(), initial);

  (*record_)[HandSide::kLeft].disable_ok = true;
  (*record_)[HandSide::kRight].disable_error.clear();
  ASSERT_FALSE(session->release());
  EXPECT_EQ(session->last_error_message(),
            initial + " The right Wuji hand did not confirm it was unpowered.");
  (*record_)[HandSide::kRight].disable_ok = true;
  EXPECT_TRUE(session->release());
}

TEST_F(WujiHandsSessionTest, CompletesCommandFailureBeforeAppendingCleanupFailure) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].send_ok = false;
  (*record_)[HandSide::kLeft].disable_ok = false;
  (*record_)[HandSide::kLeft].disable_error = "power failed\n";
  ASSERT_FALSE(session->write(hold_command().view()));
  EXPECT_EQ(session->last_error_message(),
            "Unable to send the left Wuji hand its command: send failed. "
            "The left Wuji hand did not confirm it was unpowered: power failed.");
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  (*record_)[HandSide::kLeft].disable_ok = true;
  EXPECT_TRUE(session->release());
}

TEST_F(WujiHandsSessionTest, RetriesOnlyTheHandWhosePowerOffFailed) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  record_->calls.clear();

  EXPECT_FALSE(session->release());
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));

  record_->calls.clear();
  EXPECT_FALSE(session->release());
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));

  (*record_)[HandSide::kLeft].disable_ok = true;
  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));

  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_TRUE(record_->calls.empty());
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, DestructionContainsSdkExceptions) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].throw_on_disable = true;
  record_->calls.clear();
  testing::internal::CaptureStderr();
  session.reset();
  const std::string error = testing::internal::GetCapturedStderr();
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_NE(error.find("Simulated hand power-off exception"), std::string::npos);
}

TEST_F(WujiHandsSessionTest, DestructionReportsUnconfirmedPowerOff) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  record_->calls.clear();

  testing::internal::CaptureStderr();
  session.reset();
  const std::string error = testing::internal::GetCapturedStderr();

  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_NE(error.find("keep clear until they are powered off"), std::string::npos);
  EXPECT_NE(error.find("left Wuji hand did not confirm"), std::string::npos);
}

TEST_F(WujiHandsSessionTest, DestructionRetriesAnUnconfirmedPowerOff) {
  auto session = make_session();
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  ASSERT_FALSE(session->release());
  ASSERT_TRUE((*record_)[HandSide::kLeft].powered);

  (*record_)[HandSide::kLeft].disable_ok = true;
  record_->calls.clear();
  session.reset();
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
}

TEST_F(WujiHandsSessionTest, CommandWatchdogStartsWithHoldAndExpiresAtTheDeadline) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));  // No ordinary command is needed to arm it.
  record_->calls.clear();
  StateArrays state;
  advance(99ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  advance(1ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, CommandWatchdogCountsTimeSpentInsideTheSdkBatch) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  (*record_)[HandSide::kLeft].before_send = [this] { advance(20ms); };
  (*record_)[HandSide::kRight].before_send = [this] { advance(30ms); };
  const auto batch_start = now_;
  ASSERT_TRUE(session->write(hold_command().view()));
  ASSERT_EQ(now_ - batch_start, 50ms);
  record_->calls.clear();
  StateArrays state;
  advance(49ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(session->enabled());
  advance(1ms);  // 100 ms from batch start, only 50 ms since the final SDK return.
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, SuccessfulCommandsRefreshWatchdogButUnchangedFeedbackDoesNot) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  advance(90ms);
  ASSERT_TRUE(session->write(hold_command().view()));
  advance(99ms, false);
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNoNewSample);
  advance(1ms, false);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
}

TEST_F(WujiHandsSessionTest, LateCommandCannotRefreshAnExpiredWatchdog) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  advance(100ms);
  record_->calls.clear();
  EXPECT_FALSE(session->write(hold_command().view()));
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
}

TEST_F(WujiHandsSessionTest, CommandWatchdogPreservesFailedDisableForRetry) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  (*record_)[HandSide::kLeft].disable_ok = false;
  advance(100ms);
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_TRUE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
  (*record_)[HandSide::kLeft].disable_ok = true;
  record_->calls.clear();
  EXPECT_TRUE(session->release());
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable"}));
  EXPECT_FALSE(session->write(hold_command().view()));
}

TEST_F(WujiHandsSessionTest, ReleaseDisarmsWatchdogUntilAnExplicitSuccessfulRestart) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  ASSERT_TRUE(session->release());
  record_->calls.clear();
  advance(1000ms);
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(session->release());
  EXPECT_TRUE(record_->calls.empty());
  ASSERT_TRUE(session->write(hold_command().view()));
  advance(100ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
}

TEST_F(WujiHandsSessionTest, PendingGainsDoNotArmTheCommandWatchdog) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  auto command = hold_command();
  command.kp.fill(0.0F);
  EXPECT_TRUE(session->write(command.view()));
  advance(1000ms);
  record_->calls.clear();
  EXPECT_TRUE(session->write(command.view()));
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(record_->calls.empty());
  EXPECT_FALSE(session->enabled());
}

TEST_F(WujiHandsSessionTest, ColdStartupCanWaitBeforeTheFirstSuccessfulHold) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  // Camera readiness or cold inference initialization can exceed the active command timeout.
  advance(5s);
  record_->calls.clear();
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(record_->calls.empty());
  ASSERT_TRUE(session->write(hold_command().view()));
  record_->calls.clear();
  advance(99ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  advance(1ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
  EXPECT_EQ(record_->calls, (std::vector<std::string>{"left disable", "right disable"}));
  EXPECT_FALSE((*record_)[HandSide::kLeft].powered);
  EXPECT_FALSE((*record_)[HandSide::kRight].powered);
}

TEST_F(WujiHandsSessionTest, PendingGainsAfterReleaseDoNotRearmTheWatchdog) {
  auto session = make_session(
      {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = 100ms});
  ASSERT_TRUE(session->connect());
  ASSERT_TRUE(session->write(hold_command().view()));
  ASSERT_TRUE(session->release());
  advance(1000ms);
  auto command = hold_command();
  command.kp.fill(0.0F);
  record_->calls.clear();
  EXPECT_TRUE(session->write(command.view()));
  advance(1000ms);
  StateArrays state;
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kNewSample);
  EXPECT_TRUE(record_->calls.empty());
  EXPECT_FALSE(session->enabled());
  ASSERT_TRUE(session->write(hold_command().view()));
  advance(100ms);
  EXPECT_EQ(session->read(state.view()), HandsReadStatus::kFailed);
}

TEST_F(WujiHandsSessionTest, RejectsUnrepresentableCommandTimeouts) {
  for (const auto timeout : {0ms, std::chrono::milliseconds::max()}) {
    EXPECT_THROW(
        make_session(
            {.left_serial_number = "L1", .right_serial_number = "R1", .command_timeout = timeout}),
        std::invalid_argument);
  }
}

}  // namespace
}  // namespace isaac::os::wuji_hands
