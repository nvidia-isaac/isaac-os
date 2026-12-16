/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <chrono>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "operators/joint_layout/joint_layout_ops.h"

namespace isaac::os::ops {
namespace {

using namespace std::chrono_literals;

class StallingHands final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(body, "body");
    spec.output(hands, "hands");
  }

  holoscan::Contract contract() const override {
    holoscan::Contract c;
    c.trigger(holoscan::OnClock{.period = 10ms});
    return c;
  }

  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    constexpr std::array<std::chrono::nanoseconds, 4> offsets{0ns, 1s, 1s + 1ns, 2s};
    if (tick_ == offsets.size()) {
      context.request_completion();
      return {};
    }
    auto time = context.clock().now();
    if (!time) return holoscan::make_unexpected(time.error());
    if (tick_ == 0U) origin_ = time->timestamp_ns - std::chrono::nanoseconds{3s}.count();
    time->timestamp_ns = origin_ + offsets[tick_].count();
    const holoscan::EmitOptions opts{.capture_time = *time};
    isaac::JointStateCpuT state;
    state.position = {static_cast<float>(tick_)};
    state.velocity = {0.0F};
    if (tick_ == 0U || tick_ == 3U) {
      auto hand_options = opts;
      if (tick_ == 0U) hand_options.flags |= holoscan::SampleFlags::kDegraded;
      auto sent = hands.emit(state, hand_options);
      if (!sent) return sent;
    }
    ++tick_;
    return body.emit(std::move(state), opts);
  }

  holoscan::Output<isaac::JointStateCpuT> body;
  holoscan::Output<isaac::JointStateCpuT> hands;

 private:
  std::size_t tick_{};
  std::int64_t origin_{};
};

class CollectJoinedPositions final : public holoscan::Operator<> {
 public:
  explicit CollectJoinedPositions(std::shared_ptr<std::vector<std::vector<float>>> positions)
      : positions_(std::move(positions)) {}
  void setup(holoscan::OperatorSpec& spec) override { spec.input(joined, "joined"); }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto value = joined.receive();
    if (!value) return holoscan::make_unexpected(value.error());
    // The first hand sample is degraded, including when reused. The recovered sample is healthy.
    EXPECT_EQ(
        (value->metadata.flags & holoscan::SampleFlags::kDegraded) != holoscan::SampleFlags::kNone,
        value->data.position.at(1) == 0.0F);
    positions_->push_back(std::move(value->data.position));
    return {};
  }
  holoscan::Input<isaac::JointStateCpuT> joined;

 private:
  std::shared_ptr<std::vector<std::vector<float>>> positions_;
};

TEST(JointStateJoin, AcceptsAtTimeoutSkipsExpiredHandFeedbackAndRecovers) {
  const auto positions = std::make_shared<std::vector<std::vector<float>>>();
  holoscan::Graph graph{"stalled-hands"};
  const auto src = graph.op<StallingHands>("feedback");
  const auto join = graph.op<JointStateJoinOp>("join", 1U, 1U, 1s);
  const auto sink = graph.op<CollectJoinedPositions>("sink", positions);
  // Preserve every scripted sample so scheduler delays cannot turn a freshness check into eviction.
  const holoscan::ConnectionOptions scripted{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 4U};
  graph.add_flow(src->hands, join->hand_state, scripted);
  graph.add_flow(src->body, join->body_state, scripted);
  graph.add_flow(join->joint_state, sink->joined);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = holoscan::run_async(plan);
  session.wait();
  ASSERT_EQ(session.termination(), holoscan::RunTermination::kRequestedCompleted);
  EXPECT_EQ(*positions, (std::vector<std::vector<float>>{{0, 0}, {1, 0}, {3, 3}}));
}

}  // namespace
}  // namespace isaac::os::ops
