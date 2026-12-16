/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/config/codec.hpp>
#include <holoscan/memory/tensor_storage.hpp>

#include "common/tensorrt_engine/tensorrt_engine.h"
#include "operators/gr00t_n1_7/gr00t_n1_7_fused_op.h"
#include "operators/gr00t_n1_7/gr00t_n1_7_model_config_codec.h"

namespace isaac::os::ops {
namespace {

Gr00tN17Params valid_params() {
  return Gr00tN17Params{
      .sdk_joint_order = {"joint_0", "joint_1"},
      .state_output_spec = {{"arm", {"joint_0", "joint_1"}}},
      .view_name = "ego_view",
      .crop_height = 2,
      .crop_width = 3,
      .inference = {.num_joints = 2,
                    .models = {{.path = "model.onnx",
                                .inputs = {{"input", "input.video.ego_view"}},
                                .outputs = {{"output", "output.arm"}}}}},
      .num_motors = 2,
      .prediction_horizon = 2,
      .joint_order = {"joint_0", "joint_1"},
      .input_spec = {{"arm", {"joint_0", "joint_1"}}},
      .kp = {{"arm", {10.0F}}},
      .kd = {{"arm", {1.0F}}},
      .inference_period = 0.25,
  };
}

TEST(Gr00tN17Params, AcceptsConsistentConfiguration) {
  EXPECT_TRUE(validate_gr00t_n17_params(valid_params()));
}

TEST(Gr00tN17Params, RejectsDuplicateStateOrderDespiteMatchingDimensions) {
  auto params = valid_params();
  params.sdk_joint_order.push_back("joint_0");
  ++params.inference.num_joints;
  const auto result = validate_gr00t_n17_params(params);
  ASSERT_FALSE(result);
  EXPECT_NE(result.error().message.find("state"), std::string::npos);
  EXPECT_NE(result.error().message.find("joint_0"), std::string::npos);
}

TEST(Gr00tN17Params, RejectsDuplicateActionOrderDespiteMatchingDimensions) {
  auto params = valid_params();
  params.joint_order.push_back("joint_0");
  ++params.num_motors;
  const auto result = validate_gr00t_n17_params(params);
  ASSERT_FALSE(result);
  EXPECT_NE(result.error().message.find("action"), std::string::npos);
  EXPECT_NE(result.error().message.find("joint_0"), std::string::npos);
}

TEST(Gr00tN17Params, RejectsMissingModelsAndInconsistentJointConfiguration) {
  Gr00tN17Params params = valid_params();
  params.inference.models.clear();
  EXPECT_FALSE(validate_gr00t_n17_params(params));

  params = valid_params();
  params.num_motors = 3;
  EXPECT_FALSE(validate_gr00t_n17_params(params));

  params = valid_params();
  params.input_spec.at("arm").push_back("unknown_joint");
  EXPECT_FALSE(validate_gr00t_n17_params(params));
}

TEST(Gr00tN17Params, RejectsInvalidDimensionsRateAndGains) {
  Gr00tN17Params params = valid_params();
  params.crop_height = 0;
  EXPECT_FALSE(validate_gr00t_n17_params(params));

  params = valid_params();
  params.prediction_horizon = 0;
  EXPECT_FALSE(validate_gr00t_n17_params(params));

  params = valid_params();
  params.inference_period = 0.0;
  EXPECT_FALSE(validate_gr00t_n17_params(params));

  params = valid_params();
  params.kp.at("arm") = {std::numeric_limits<double>::max()};
  EXPECT_FALSE(validate_gr00t_n17_params(params));
}

TEST(Gr00tN17Params, ChecksNanosecondPeriodBounds) {
  auto params = valid_params();
  params.align_observations = true;
  constexpr double minimum = std::chrono::duration<double>{std::chrono::nanoseconds{1}}.count();
  constexpr double limit = std::chrono::duration<double>{std::chrono::nanoseconds::max()}.count();
  for (const double period : {minimum, std::nextafter(limit, 0.0)}) {
    params.inference_period = period;
    EXPECT_TRUE(validate_gr00t_n17_params(params)) << period;
  }
  for (const double period :
       {1e-10, std::nextafter(minimum, 0.0), limit, std::numeric_limits<double>::max()}) {
    params.inference_period = period;
    EXPECT_FALSE(validate_gr00t_n17_params(params)) << period;
  }
}

using namespace std::chrono_literals;

std::vector<std::chrono::nanoseconds> selected_frames(
    const std::initializer_list<std::chrono::nanoseconds> capture_times) {
  std::optional<std::int64_t> last_period;
  std::vector<std::chrono::nanoseconds> selected;
  constexpr auto period = 700ms;
  for (const auto capture_time : capture_times) {
    if (select_gr00t_n17_frame(capture_time, period, last_period,
                               /*defer_initial_interval=*/true)) {
      selected.push_back(capture_time);
    }
  }
  return selected;
}

TEST(Gr00tN17Cadence, HandlesTheLargestCaptureOffsetWithoutOverflow) {
  std::optional<std::int64_t> last_period;
  const auto latest = std::chrono::nanoseconds::max();
  EXPECT_TRUE(select_gr00t_n17_frame(latest - 1ns, 1ns, last_period, false));
  EXPECT_EQ(last_period, latest.count() - 1);
  EXPECT_TRUE(select_gr00t_n17_frame(latest, 1ns, last_period, false));
  EXPECT_EQ(last_period, latest.count());
  EXPECT_FALSE(select_gr00t_n17_frame(latest, 1ns, last_period, false));
  EXPECT_FALSE(select_gr00t_n17_frame(0ns, 1ns, last_period, false));
}

TEST(Gr00tN17Cadence, SelectsFirstMatchedFrameAcrossBoundariesWithoutDrift) {
  // Selecting just after 0.7 s must not delay the next boundary until 1.400000001 s.
  EXPECT_EQ(selected_frames({0ns, 700ms - 1ns, 700ms + 1ns, 710ms, 1400ms - 1ns, 1400ms,
                             1400ms + 1ns, 2100ms - 1ns, 2100ms + 1ns}),
            (std::vector<std::chrono::nanoseconds>{700ms + 1ns, 1400ms, 2100ms + 1ns}));
}

TEST(Gr00tN17Cadence, SkipsMissedIntervalsWithoutCatchUpOrMovingTheNextBoundary) {
  // No pair is available in [1.4, 2.1) s. Select once at 2.79 s, then again at 2.8 s.
  EXPECT_EQ(selected_frames({0ms, 710ms, 2790ms, 2790ms, 2795ms, 2800ms, 2810ms}),
            (std::vector<std::chrono::nanoseconds>{710ms, 2790ms, 2800ms}));
}

TEST(Gr00tN17Cadence, ResumesAfterCameraInterruptionOnTheOriginalCadence) {
  // Without camera frames there are no aligned pairs. The next pair arrives at 5.04 s.
  EXPECT_EQ(selected_frames({0ms, 700ms, 720ms, 5040ms, 5050ms, 5599ms, 5600ms, 5610ms}),
            (std::vector<std::chrono::nanoseconds>{700ms, 5040ms, 5600ms}));
}

TEST(Gr00tN17Cadence, WaitsForTheNextBoundaryWhenTheFirstPairArrivesLate) {
  EXPECT_EQ(selected_frames({1680ms, 2099ms, 2101ms, 2110ms, 2800ms}),
            (std::vector<std::chrono::nanoseconds>{2101ms, 2800ms}));
}

TEST(Gr00tN17Params, RejectsFrameTriggeringWithAlignedObservations) {
  Gr00tN17Params params = valid_params();
  params.trigger_camera = "ego_view";
  EXPECT_TRUE(validate_gr00t_n17_params(params));
  params.align_observations = true;
  EXPECT_FALSE(validate_gr00t_n17_params(params));
}

std::vector<std::chrono::nanoseconds> selected_unaligned_frames(
    const std::initializer_list<std::chrono::nanoseconds> capture_times) {
  std::optional<std::int64_t> last_period;
  std::vector<std::chrono::nanoseconds> selected;
  constexpr auto period = 200ms;
  for (const auto capture_time : capture_times) {
    if (select_gr00t_n17_frame(capture_time, period, last_period,
                               /*defer_initial_interval=*/false)) {
      selected.push_back(capture_time);
    }
  }
  return selected;
}

TEST(Gr00tN17Cadence, RealAndMockAcceptFirstImageImmediately) {
  EXPECT_EQ(selected_unaligned_frames({0ms, 33ms, 199ms, 200ms}),
            (std::vector<std::chrono::nanoseconds>{0ms, 200ms}));
  EXPECT_EQ(selected_unaligned_frames({1680ms, 1799ms, 1800ms}),
            (std::vector<std::chrono::nanoseconds>{1680ms, 1800ms}));
}

TEST(Gr00tN17Cadence, RealAndMockKeepFixedBoundariesDespiteCameraJitter) {
  EXPECT_EQ(selected_unaligned_frames({1ms, 199ms, 201ms, 399ms, 400ms, 599ms, 601ms}),
            (std::vector<std::chrono::nanoseconds>{1ms, 201ms, 400ms, 601ms}));
}

TEST(Gr00tN17Cadence, RealAndMockSkipFramesLostDuringInferenceOrCameraInterruption) {
  // Skipped frames leave the original 200 ms boundaries unchanged.
  EXPECT_EQ(selected_unaligned_frames({0ms, 201ms, 1590ms, 1590ms, 1599ms, 1600ms}),
            (std::vector<std::chrono::nanoseconds>{0ms, 201ms, 1590ms, 1600ms}));
}

TEST(Gr00tN17Cadence, RealAndMockIgnoreRepeatedOrOlderCaptureIntervals) {
  EXPECT_EQ(selected_unaligned_frames({200ms, 200ms, 199ms, 0ms, 399ms, 400ms}),
            (std::vector<std::chrono::nanoseconds>{200ms, 400ms}));
}

TEST(Gr00tN17Input, AcceptsCpuJointStateAndPackedUint8Image) {
  Gr00tN17Params params = valid_params();
  isaac::JointStateCpuT state;
  state.position = {0.1F, 0.2F};
  std::array<std::uint8_t, 18> pixels{};
  const std::array<std::int64_t, 3> shape{2, 3, 3};
  auto image = holoscan::make_tensor(shape, DLDataType{kDLUInt, 8U, 1U}, std::nullopt,
                                     holoscan::MemoryStorageType::kHost, pixels.data());
  ASSERT_TRUE(image);

  EXPECT_TRUE(validate_gr00t_n17_inputs(params, state, *image));
}

TEST(Gr00tN17Input, RejectsMissingJointsAndInvalidImageLayout) {
  Gr00tN17Params params = valid_params();
  isaac::JointStateCpuT state;
  state.position = {0.1F};
  std::array<float, 18> pixels{};
  const std::array<std::int64_t, 3> shape{2, 3, 3};
  auto image = holoscan::make_tensor(shape, DLDataType{kDLFloat, 32U, 1U}, std::nullopt,
                                     holoscan::MemoryStorageType::kHost, pixels.data());
  ASSERT_TRUE(image);

  EXPECT_FALSE(validate_gr00t_n17_inputs(params, state, *image));

  state.position = {0.1F, 0.2F};
  EXPECT_FALSE(validate_gr00t_n17_inputs(params, state, *image));
}

TEST(Gr00tN17Cameras, FindsEachViewGivenAtConstruction) {
  Gr00tN17FusedOp op{{"ego_view", "wrist_left", "wrist_right"}};
  EXPECT_NE(&op.camera("ego_view"), &op.camera("wrist_left"));
  EXPECT_NE(&op.camera("wrist_left"), &op.camera("wrist_right"));
  EXPECT_EQ(&op.camera("ego_view"), &op.image);
  EXPECT_THROW(static_cast<void>(op.camera("head")), std::invalid_argument);
}

TEST(Gr00tN17Cameras, RejectsMissingDuplicateAndUnnamedViews) {
  EXPECT_THROW(Gr00tN17FusedOp{std::vector<std::string>{}}, std::invalid_argument);
  EXPECT_THROW((Gr00tN17FusedOp{{"ego_view", "ego_view"}}), std::invalid_argument);
  EXPECT_THROW((Gr00tN17FusedOp{{"ego_view", ""}}), std::invalid_argument);
}

TEST(Gr00tN17ModelConfig, DefaultsToFp32AndDecodesNamedPrecisions) {
  using holoscan::config::ConfigObjectEntry;
  using holoscan::config::ConfigValue;
  const auto decode = [](std::optional<std::string_view> precision) {
    std::vector<ConfigObjectEntry> fields{
        {"path", ConfigValue::string("model.onnx")},
        {"inputs", ConfigValue::object({})},
        {"outputs", ConfigValue::object({})},
    };
    if (precision) fields.push_back({"precision", ConfigValue::string(*precision)});
    return holoscan::config::try_decode_config<Gr00tN17Model>(ConfigValue::object(fields).view());
  };

  const auto default_model = decode(std::nullopt);
  ASSERT_TRUE(default_model);
  EXPECT_EQ(default_model->precision, isaac::TensorRTPrecision::kFp32);
  const auto fp32 = decode("fp32");
  ASSERT_TRUE(fp32);
  EXPECT_EQ(fp32->precision, isaac::TensorRTPrecision::kFp32);
  const auto bf16 = decode("bf16");
  ASSERT_TRUE(bf16);
  EXPECT_EQ(bf16->precision, isaac::TensorRTPrecision::kBf16);
  EXPECT_FALSE(decode("fp16"));

  const auto encoded = holoscan::config::try_encode_config(bf16->precision);
  ASSERT_TRUE(encoded);
  const auto name = encoded->view().try_as_string();
  ASSERT_TRUE(name);
  EXPECT_EQ(*name, "bf16");
}

}  // namespace
}  // namespace isaac::os::ops
