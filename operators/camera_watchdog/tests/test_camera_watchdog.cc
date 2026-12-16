/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "operators/camera_watchdog/camera_watchdog_op.h"

namespace isaac::os::ops {
namespace {

using namespace std::chrono_literals;

using Timeout = detail::CameraLiveness::Timeout;

TEST(CameraWatchdog, ReportsAtDeadlineAndRearmsAfterRecovery) {
  detail::CameraLiveness camera;
  EXPECT_EQ(camera.check(0ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.check(19ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.check(20ms, 20ms), Timeout::kMissingFirstFrame);
  EXPECT_EQ(camera.check(25ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(28ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(24ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.check(48ms, 20ms), Timeout::kStalled);
  EXPECT_EQ(camera.check(50ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(29ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.check(53ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(55ms, 20ms), Timeout::kNone);
  EXPECT_EQ(camera.check(75ms, 20ms), Timeout::kStalled);
}

TEST(CameraWatchdog, ReportsGapsThatEndBeforeTheNextCheck) {
  detail::CameraLiveness camera;
  EXPECT_EQ(camera.check(0ms, 200ms), Timeout::kNone);
  EXPECT_EQ(camera.check(150ms, 200ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(220ms, 200ms), Timeout::kMissingFirstFrame);
  EXPECT_EQ(camera.observe(230ms, 200ms), Timeout::kNone);
  EXPECT_EQ(camera.check(400ms, 200ms), Timeout::kNone);
  EXPECT_EQ(camera.observe(460ms, 200ms), Timeout::kStalled);
  EXPECT_EQ(camera.observe(470ms, 200ms), Timeout::kNone);
  EXPECT_EQ(camera.check(500ms, 200ms), Timeout::kNone);
}

TEST(CameraWatchdog, DelayedRecoverySeparatesConsecutiveOutages) {
  // Both captures are delivered after the 200 ms poll, with a new 110 ms gap between them.
  for (const auto first_poll : {100ms, 180ms}) {
    SCOPED_TRACE(first_poll.count());
    detail::CameraLiveness camera;
    EXPECT_EQ(camera.observe(0ms, 100ms), Timeout::kNone);
    EXPECT_EQ(camera.check(first_poll, 100ms), Timeout::kStalled);
    EXPECT_EQ(camera.check(200ms, 100ms), Timeout::kNone);
    EXPECT_EQ(camera.observe(170ms, 100ms), Timeout::kNone);
    EXPECT_EQ(camera.observe(280ms, 100ms), Timeout::kStalled);
    EXPECT_EQ(camera.check(300ms, 100ms), Timeout::kNone);
  }
}

class TestCameraOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(metadata, "metadata");
    spec.output(recovered, "recovered").max_emits_per_compute(2U);
    spec.output(silent, "silent");
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 10ms});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    auto now = context.clock().now();
    if (!now) return holoscan::make_unexpected(now.error());
    if (first_) {
      // A stale frame and a fresh one can be delivered in the same watchdog batch.
      auto old = *now;
      old.timestamp_ns -= std::chrono::nanoseconds{200ms}.count();
      auto emitted = recovered.emit(holoscan::camera::SIPLFrameMetadataT{}, {.capture_time = old});
      if (!emitted) return emitted;
      first_ = false;
    }
    auto emitted = recovered.emit(holoscan::camera::SIPLFrameMetadataT{}, {.capture_time = *now});
    if (!emitted) return emitted;
    return metadata.emit(holoscan::camera::SIPLFrameMetadataT{}, {.capture_time = *now});
  }
  holoscan::Output<holoscan::camera::SIPLFrameMetadataT> metadata;
  holoscan::Output<holoscan::camera::SIPLFrameMetadataT> recovered;
  holoscan::Output<holoscan::camera::SIPLFrameMetadataT> silent;

 private:
  bool first_{true};
};

TEST(CameraWatchdog, LogsSilentViewsWhileTheGraphKeepsRunning) {
  holoscan::Graph graph{"camera-liveness"};
  auto source = graph.op<TestCameraOp>("source");
  auto watchdog = graph.op<CameraWatchdogOp>(
      "watchdog", std::vector<std::string>{"head", "left", "right", "recovered"}, 100ms);
  graph.add_flow(source->metadata, watchdog->input("head"));
  graph.add_flow(source->silent, watchdog->input("left"));
  graph.add_flow(source->silent, watchdog->input("right"));
  graph.add_flow(source->recovered, watchdog->input("recovered"));
  graph.partition("capture").add(source);
  graph.partition("monitor").add(watchdog);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  auto plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  testing::internal::CaptureStderr();
  auto session = holoscan::run_async(plan);
  EXPECT_FALSE(session.wait_for(400ms));
  session.request_stop();
  session.wait();
  const auto log = testing::internal::GetCapturedStderr();
  for (const std::string view : {"left", "right"}) {
    const auto message = "No frames received from camera " + view + ".";
    const auto first = log.find(message);
    ASSERT_NE(first, std::string::npos) << log;
    EXPECT_EQ(log.find(message, first + message.size()), std::string::npos) << log;
  }
  const std::string gap = "Camera recovered stopped delivering frames.";
  const auto first = log.find(gap);
  ASSERT_NE(first, std::string::npos) << log;
  EXPECT_EQ(log.find(gap, first + gap.size()), std::string::npos) << log;
  EXPECT_EQ(log.find("camera head"), std::string::npos) << log;
  EXPECT_EQ(log.find("Camera head stopped"), std::string::npos) << log;
  EXPECT_EQ(session.termination(), holoscan::RunTermination::kStopped)
      << holoscan::format_diagnostics(session.diagnostics(), plan.graph());
}

}  // namespace
}  // namespace isaac::os::ops
