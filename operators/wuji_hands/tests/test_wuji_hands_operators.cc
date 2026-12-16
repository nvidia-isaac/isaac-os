/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "operators/wuji_hands/wuji_hands_state_subscriber.h"

namespace isaac::os::ops {
namespace {

struct Observation {
  isaac::JointStateCpuT state;
  int motor_enables{};
};

class CurrentFeedbackSdk final : public wuji_hands::WujiHandsSdk {
 public:
  explicit CurrentFeedbackSdk(std::shared_ptr<Observation> observed)
      : observed_(std::move(observed)) {}

  bool discover(std::vector<wuji_hands::DiscoveredHand>&, std::string&) override { return false; }
  bool connect(wuji_hands::HandSide, const std::string&, std::string&) override { return true; }
  wuji_hands::StateStream latest_state(
      wuji_hands::HandSide, wuji_hands::HandJoints& state,
      std::chrono::steady_clock::time_point& received_at) override {
    state.position.fill(0.25F);
    state.velocity.fill(0.5F);
    state.effort.fill(1.25F);  // Vendor feedback is 1.25 A, not 1.25 N.m.
    received_at = std::chrono::steady_clock::now();
    return wuji_hands::StateStream::kLive;
  }
  bool set_gains(wuji_hands::HandSide, const wuji_hands::HandGains&, const wuji_hands::HandGains&,
                 float, std::string&) override {
    return true;
  }
  bool send(wuji_hands::HandSide, const wuji_hands::HandJoints&, std::string&) override {
    return true;
  }
  bool enable(wuji_hands::HandSide, std::string&) override {
    ++observed_->motor_enables;
    return true;
  }
  bool disable(wuji_hands::HandSide, std::string&) override { return true; }

 private:
  std::shared_ptr<Observation> observed_;
};

class JointStateObserverOp final : public holoscan::Operator<> {
 public:
  explicit JointStateObserverOp(std::shared_ptr<Observation> observed)
      : observed_(std::move(observed)) {}

  void setup(holoscan::OperatorSpec& spec) override { spec.input(state, "state"); }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{state});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    auto sample = state.receive();
    if (!sample) return holoscan::make_unexpected(std::move(sample).error());
    observed_->state = std::move(sample->data);
    context.request_completion();
    return {};
  }

  holoscan::Input<isaac::JointStateCpuT> state;

 private:
  std::shared_ptr<Observation> observed_;
};

TEST(WujiHandsOperators, DoesNotPublishCurrentAsJointTorque) {
  const auto observed = std::make_shared<Observation>();
  auto session = std::make_shared<wuji_hands::WujiHandsSession>(
      std::make_unique<CurrentFeedbackSdk>(observed),
      wuji_hands::WujiHandsConfig{.left_serial_number = "L1", .right_serial_number = "R1"});
  ASSERT_TRUE(session->connect()) << session->last_error_message();

  holoscan::Graph graph{"wuji-effort-contract"};
  auto subscriber = graph.op<WujiHandsStateSubscriberOp>("hands", session);
  auto sink = graph.op<JointStateObserverOp>("observer", observed);
  graph.add_flow(subscriber->joint_state, sink->state);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph);
  if (!plan.ok()) {
    std::string diagnostics;
    for (const auto& diagnostic : plan.diagnostics()) {
      diagnostics += holoscan::format_diagnostic(diagnostic, plan.graph()) + "\n";
    }
    FAIL() << diagnostics;
  }
  auto run = holoscan::run_async(plan);
  run.wait();
  ASSERT_EQ(run.termination(), holoscan::RunTermination::kRequestedCompleted);
  ASSERT_EQ(observed->state.position.size(), wuji_hands::kHandJointCount);
  EXPECT_EQ(observed->state.velocity.size(), wuji_hands::kHandJointCount);
  EXPECT_TRUE(observed->state.effort.empty());
  EXPECT_FLOAT_EQ(observed->state.position.front(), 0.25F);
  EXPECT_EQ(observed->motor_enables, 0);
}

}  // namespace
}  // namespace isaac::os::ops
