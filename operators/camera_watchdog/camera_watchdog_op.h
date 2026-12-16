/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_CAMERA_WATCHDOG_CAMERA_WATCHDOG_OP_H
#define ISAAC_OS_OPERATORS_CAMERA_WATCHDOG_CAMERA_WATCHDOG_OP_H

#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <sipl_capture_op/sipl_frame_metadata_schema_traits.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/logger/logger.hpp>

namespace isaac::os::ops {

namespace detail {

struct CameraLiveness {
  enum class Timeout { kNone, kMissingFirstFrame, kStalled };

  Timeout check(std::chrono::nanoseconds time, std::chrono::microseconds timeout) {
    if (!first_tick) first_tick = time;
    const auto last_activity = last_frame.value_or(*first_tick);
    if (time - last_activity < timeout) {
      reported_deadline.reset();
      return Timeout::kNone;
    }
    if (reported_deadline) return Timeout::kNone;
    // Later polls must keep the original deadline so a delayed recovery frame can rearm the timer.
    reported_deadline = last_activity + timeout;
    return last_frame ? Timeout::kStalled : Timeout::kMissingFirstFrame;
  }

  Timeout observe(std::chrono::nanoseconds capture, std::chrono::microseconds timeout) {
    if (last_frame && capture <= *last_frame) return Timeout::kNone;
    if (reported_deadline && capture < *reported_deadline) {
      // This frame predates the timeout that was already reported.
      last_frame = capture;
      return Timeout::kNone;
    }
    // Close the preceding interval before this frame starts a new one.
    const Timeout gap = check(capture, timeout);
    last_frame = capture;
    reported_deadline.reset();
    return gap;
  }

 private:
  std::optional<std::chrono::nanoseconds> first_tick;
  std::optional<std::chrono::nanoseconds> last_frame;
  std::optional<std::chrono::nanoseconds> reported_deadline;
};

}  // namespace detail

// SIPL emits metadata after publishing each frame. Check its age even when capture is silent.
class CameraWatchdogOp final : public holoscan::Operator<> {
 public:
  CameraWatchdogOp(const std::vector<std::string>& views, std::chrono::microseconds timeout)
      : timeout_(timeout) {
    if (timeout_.count() <= 0) {
      throw std::invalid_argument("The camera frame timeout must be positive.");
    }
    for (const auto& view : views) cameras_.try_emplace(view);
  }

  const auto& input(const std::string& view) const { return cameras_.at(view).metadata; }

  void setup(holoscan::OperatorSpec& spec) override {
    // At 30 Hz each 100 ms tick normally drains three metadata samples per camera.
    for (auto& [name, camera] : cameras_) spec.input(camera.metadata, name).queue_depth(16U);
  }

  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(
        holoscan::OnClock{.period = std::min(timeout_, std::chrono::microseconds{100'000})});
    for (const auto& [name, camera] : cameras_) {
      result.input(camera.metadata, holoscan::DrainAll{});
    }
    return result;
  }

  void start() override {
    for (auto& [name, camera] : cameras_) camera.liveness = {};
  }

  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    const auto now = context.clock().now();
    if (!now) return holoscan::make_unexpected(now.error());
    const std::chrono::nanoseconds tick{now->timestamp_ns};
    for (auto& [name, camera] : cameras_) {
      auto frames = camera.metadata.selected_batch();
      if (!frames) return holoscan::make_unexpected(frames.error());
      for (const auto& frame : *frames) {
        const std::chrono::nanoseconds capture{frame.metadata.capture_time().timestamp_ns};
        log_timeout(name, camera.liveness.observe(std::min(capture, tick), timeout_));
      }
      log_timeout(name, camera.liveness.check(tick, timeout_));
    }
    return {};
  }

 private:
  static void log_timeout(const std::string& name, detail::CameraLiveness::Timeout event) {
    if (event == detail::CameraLiveness::Timeout::kMissingFirstFrame) {
      HOLOSCAN_LOG_ERROR("No frames received from camera {}. Check that it is connected.", name);
    } else if (event == detail::CameraLiveness::Timeout::kStalled) {
      HOLOSCAN_LOG_ERROR("Camera {} stopped delivering frames.", name);
    }
  }

  struct Camera {
    holoscan::Input<holoscan::camera::SIPLFrameMetadataT> metadata;
    detail::CameraLiveness liveness;
  };
  std::map<std::string, Camera> cameras_;
  std::chrono::microseconds timeout_;
};

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_CAMERA_WATCHDOG_CAMERA_WATCHDOG_OP_H
