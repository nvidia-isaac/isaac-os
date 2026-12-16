/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/clock.hpp>

#include "operators/gr00t_n1_7/gr00t_n1_7_fused_op.h"

namespace isaac::os::ops {
namespace {
using namespace std::chrono_literals;

constexpr std::int64_t ns_count(const std::chrono::nanoseconds time) { return time.count(); }

struct Observation {
  std::atomic<std::int64_t> now_ns{0};
  std::mutex mutex;
  std::condition_variable ready;
  std::vector<isaac::JointCommandChunkCpuT> chunks;
};

// Scheduling may poll, but only the test advances the clock.
class ObservationClock final : public holoscan::Clock {
 public:
  explicit ObservationClock(std::shared_ptr<Observation> observation)
      : observation_(std::move(observation)) {}
  double time() const override { return holoscan::timestamp_to_time(timestamp()); }
  std::int64_t timestamp() const override { return observation_->now_ns.load(); }
  holoscan::expected<void, holoscan::Error> sleep_for(std::int64_t) override {
    std::this_thread::yield();
    return {};
  }
  holoscan::expected<void, holoscan::Error> sleep_until(std::int64_t) override {
    std::this_thread::yield();
    return {};
  }

 private:
  std::shared_ptr<Observation> observation_;
};

class CameraSource final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    const holoscan::TensorOutputSpec image_spec{
        .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 3U},
        .bounds = holoscan::tensor_bounds(12U),
        .storage = holoscan::TensorOutputStorage::kRuntimePool};
    spec.output(ego, "ego").produces_tensor(image_spec);
    spec.output(wrist, "wrist").produces_tensor(image_spec);
    spec.output(other, "other").produces_tensor(image_spec);
    spec.output(state, "state");
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 1ns});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    auto now = context.clock().now();
    if (!now) return holoscan::make_unexpected(std::move(now).error());
    const std::chrono::nanoseconds now_time{now->timestamp_ns};
    if (now_time == 0ns || now_time == last_time_) return {};
    last_time_ = now_time;
    auto captured = *now;
    const auto capture_time = now_time - 100ms;
    captured.timestamp_ns = ns_count(capture_time);
    auto auxiliary_time = captured;
    auxiliary_time.timestamp_ns = ns_count(capture_time - 20ms);
    // Both auxiliary frames predate the trigger and are reused on later ticks.
    if (ego_pixel_ == 0) {
      if (auto emitted = emit_image(wrist, 10, auxiliary_time, context); !emitted) return emitted;
      if (auto emitted = emit_image(other, 20, auxiliary_time, context); !emitted) return emitted;
    }
    isaac::JointStateCpuT joints;
    joints.position = {10.0F, 20.0F};
    if (auto emitted = state.emit(std::move(joints), {.capture_time = auxiliary_time}); !emitted)
      return emitted;
    return emit_image(ego, ++ego_pixel_, captured, context);
  }
  holoscan::Output<holoscan::Tensor> ego;
  holoscan::Output<holoscan::Tensor> wrist;
  holoscan::Output<holoscan::Tensor> other;
  holoscan::Output<isaac::JointStateCpuT> state;

 private:
  static holoscan::expected<void, holoscan::Error> emit_image(
      holoscan::Output<holoscan::Tensor>& output, const int pixel,
      const holoscan::TimePoint capture_time, holoscan::ExecutionContext& context) {
    const std::array<std::int64_t, 3> shape{2, 2, 3};
    auto loan = output.allocate_tensor(shape);
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    auto filled = loan->write_and_commit(
        context.cuda_stream(),
        [&context, pixel](const auto& write) -> holoscan::expected<void, holoscan::Error> {
          if (cudaMemsetAsync(write.data(), pixel, write.byte_size(),
                              context.cuda_stream().get()) != cudaSuccess) {
            return holoscan::make_unexpected(holoscan::Error{
                holoscan::ErrorCode::kFailure, "Unable to fill the camera test image."});
          }
          return {};
        });
    if (!filled) return filled;
    return output.emit(std::move(*loan), {.capture_time = capture_time});
  }
  std::chrono::nanoseconds last_time_{};
  int ego_pixel_{};
};

class ChunkSink final : public holoscan::Operator<> {
 public:
  explicit ChunkSink(std::shared_ptr<Observation> observation)
      : observation_(std::move(observation)) {}
  void setup(holoscan::OperatorSpec& spec) override { spec.input(input, "input"); }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{input});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto received = input.receive();
    if (!received) return holoscan::make_unexpected(std::move(received).error());
    {
      const std::lock_guard lock(observation_->mutex);
      observation_->chunks.push_back(std::move(received->data));
    }
    observation_->ready.notify_all();
    return {};
  }
  holoscan::Input<isaac::JointCommandChunkCpuT> input;

 private:
  std::shared_ptr<Observation> observation_;
};

void run_camera_sequence(const std::vector<std::string> camera_views, std::string trigger_camera) {
  const auto observation = std::make_shared<Observation>();
  holoscan::Graph graph{"multicamera"};
  const auto source = graph.op<CameraSource>("source");
  auto inference = graph.op<Gr00tN17FusedOp>("inference", camera_views);
  const auto sink = graph.op<ChunkSink>("sink", observation);
  Gr00tN17Model model_config{.path = TEST_CAMERA_MODEL,
                             .inputs = {{"ego", "input.video.ego"},
                                        {"wrist", "input.video.wrist"},
                                        {"other", "input.video.other"},
                                        {"state", "input.state.arm"}},
                             .outputs = {{"actions", "output.arm"}}};
  inference.set_params(Gr00tN17Params{.sdk_joint_order = {"a", "b"},
                                      .state_output_spec = {{"arm", {"a", "b"}}},
                                      .crop_height = 2,
                                      .crop_width = 2,
                                      .inference = {.num_joints = 2,
                                                    .max_action_horizon = 2,
                                                    .max_state_dim = 4,
                                                    .models = {std::move(model_config)}},
                                      .num_motors = 2,
                                      .prediction_horizon = 2,
                                      .joint_order = {"a", "b"},
                                      .input_spec = {{"arm", {"a", "b"}}},
                                      .kp = {{"arm", {1.0}}},
                                      .kd = {{"arm", {1.0}}},
                                      .inference_period = 0.02,
                                      .trigger_camera = std::move(trigger_camera)});
  const holoscan::ConnectionOptions latest_sample{
      .queue_policy = holoscan::QueuePolicy::kDropOldest,
      .queue_depth = 1U,
  };
  graph.add_flow(source->ego, inference->camera("ego"), latest_sample);
  graph.add_flow(source->wrist, inference->camera("wrist"), latest_sample);
  graph.add_flow(source->other, inference->camera("other"), latest_sample);
  graph.add_flow(source->state, inference->joint_state, latest_sample);
  graph.add_flow(inference->action_chunk, sink->input);
  graph.partition("source").add(source);
  graph.partition("inference").add(inference);
  graph.partition("sink").add(sink);
  graph.set_default_clock(graph.add_clock<ObservationClock>("clock", observation));
  holoscan::CompileOptions options;
  for (const auto& port : camera_views) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = "source", .output_port = port, .device = holoscan::DeviceId{0}});
  }
  const auto plan = holoscan::compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = holoscan::run_async(plan);
  // Warmup, capture, and replay use new trigger frames and reuse both auxiliary frames.
  for (std::size_t tick = 0; tick < 3U; ++tick) {
    const auto emitted_at = 10100ms + static_cast<std::int64_t>(tick) * 20ms;
    observation->now_ns = ns_count(emitted_at);
    std::unique_lock lock(observation->mutex);
    ASSERT_TRUE(
        observation->ready.wait_for(lock, 10s, [&] { return observation->chunks.size() > tick; }))
        << "tick=" << tick;
    const auto& chunk = observation->chunks.at(tick);
    EXPECT_EQ(chunk.image_capture_time_ns, ns_count(emitted_at - 100ms));
    // The model emits [ego, wrist] then [other, state]. The chunk stores each joint contiguously.
    EXPECT_EQ(chunk.position,
              (std::vector<float>{static_cast<float>(tick + 1U), 20.F, 10.F, 30.F}));
  }

  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), holoscan::RunTermination::kStopped);
  EXPECT_EQ(observation->chunks.size(), 3U);
}

TEST(Gr00tMultiCamera, FirstViewTriggersByDefault) {
  run_camera_sequence({"ego", "wrist", "other"}, "");
}

TEST(Gr00tMultiCamera, NamedViewTriggersWhenListedSecond) {
  run_camera_sequence({"wrist", "ego", "other"}, "ego");
}
}  // namespace
}  // namespace isaac::os::ops
