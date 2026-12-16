/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "operators/joint_layout/joint_layout_ops.h"

namespace isaac::os::ops {
namespace {

using namespace std::chrono_literals;

class MalformedStates final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(body, "body");
    spec.output(hands, "hands");
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 10ms});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    if (sent_) {
      context.request_completion();
      return {};
    }
    sent_ = true;
    const holoscan::EmitOptions metadata{.capture_time = context.clock().at_ns(42)};
    isaac::JointStateCpuT hand_state;
    hand_state.position.resize(1U);
    auto emitted = hands.emit(std::move(hand_state), metadata);
    if (!emitted) return emitted;
    isaac::JointStateCpuT body_state;
    body_state.position.resize(2U);
    body_state.velocity.resize(1U);
    return body.emit(std::move(body_state), metadata);
  }
  holoscan::Output<isaac::JointStateCpuT> body;
  holoscan::Output<isaac::JointStateCpuT> hands;

 private:
  bool sent_{};
};

class MalformedCommand final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.output(command, "command"); }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 10ms});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    if (sent_) {
      context.request_completion();
      return {};
    }
    sent_ = true;
    isaac::JointCommandCpuT value;
    value.position.resize(2U);
    value.velocity.resize(3U);
    value.effort.resize(4U);
    value.kp.resize(5U);
    value.kd.resize(6U);
    return command.emit(std::move(value));
  }
  holoscan::Output<isaac::JointCommandCpuT> command;

 private:
  bool sent_{};
};

template <typename Message>
class CountSamples final : public holoscan::Operator<> {
 public:
  explicit CountSamples(std::shared_ptr<std::size_t> count) : count_(std::move(count)) {}
  void setup(holoscan::OperatorSpec& spec) override { spec.input(sample, "sample"); }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto received = sample.receive();
    if (!received) return holoscan::make_unexpected(received.error());
    ++*count_;
    return {};
  }
  holoscan::Input<Message> sample;

 private:
  std::shared_ptr<std::size_t> count_;
};

void expect_invalid_layout(holoscan::Graph& graph, const std::shared_ptr<std::size_t>& count,
                           const std::vector<std::string_view>& expected_details) {
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = holoscan::run_async(plan);
  session.wait();
  EXPECT_EQ(session.termination(), holoscan::RunTermination::kFailed);
  EXPECT_EQ(*count, 0U);
  std::string message;
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.detail &&
        diagnostic.detail->error.code == holoscan::ErrorCode::kInvalidArgument) {
      message += diagnostic.detail->error.message;
    }
  }
  ASSERT_FALSE(message.empty()) << "Expected a retained invalid-argument diagnostic.";
  for (const auto detail : expected_details) {
    EXPECT_NE(message.find(detail), std::string::npos) << message;
  }
}

TEST(JointLayoutDiagnostics, ReportsBothFeedbackStreamsAndTheirRequiredFields) {
  const auto count = std::make_shared<std::size_t>(0U);
  holoscan::Graph graph{"invalid-feedback-layout"};
  const auto source = graph.op<MalformedStates>("source");
  const auto join = graph.op<JointStateJoinOp>("join", 3U, 2U, 1s);
  const auto sink = graph.op<CountSamples<isaac::JointStateCpuT>>("sink", count);
  graph.add_flow(source->hands, join->hand_state);
  graph.add_flow(source->body, join->body_state);
  graph.add_flow(join->joint_state, sink->sample);

  expect_invalid_layout(
      graph, count,
      {"body joint state", "2 position values and 1 velocity values", "expected 3 of each",
       "hand joint state", "1 position values and 0 velocity values", "expected 2 of each"});
}

TEST(JointLayoutDiagnostics, ReportsEveryBodyCommandFieldBeforeExtension) {
  const auto count = std::make_shared<std::size_t>(0U);
  holoscan::Graph graph{"invalid-body-command-layout"};
  const auto source = graph.op<MalformedCommand>("source");
  const auto extend = graph.op<JointCommandExtendOp>("extend", 7U, 2U, 0.0F, 3.0F, 0.1F);
  const auto sink = graph.op<CountSamples<isaac::JointCommandCpuT>>("sink", count);
  graph.add_flow(source->command, extend->command);
  graph.add_flow(extend->extended_command, sink->sample);

  expect_invalid_layout(
      graph, count,
      {"body command", "2 position values", "3 velocity values", "4 effort values",
       "5 proportional gains", "6 derivative gains", "expected 7 of each"});
}

TEST(JointLayoutDiagnostics, ReportsEveryRobotCommandFieldBeforeEitherHalfIsEmitted) {
  const auto count = std::make_shared<std::size_t>(0U);
  holoscan::Graph graph{"invalid-robot-command-layout"};
  const auto source = graph.op<MalformedCommand>("source");
  const auto split = graph.op<JointCommandSplitOp>("split", 3U, 4U);
  const auto body = graph.op<CountSamples<isaac::JointCommandCpuT>>("body", count);
  const auto hands = graph.op<CountSamples<isaac::JointCommandCpuT>>("hands", count);
  graph.add_flow(source->command, split->command);
  graph.add_flow(split->body_command, body->sample);
  graph.add_flow(split->hand_command, hands->sample);

  expect_invalid_layout(graph, count,
                        {"robot command", "2 position values", "3 velocity values",
                         "4 effort values", "5 proportional gains", "6 derivative gains",
                         "expected 3 body joints and 4 hand joints in each field"});
}

}  // namespace
}  // namespace isaac::os::ops
