/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "operators/image_conversion/yuv_to_rgb_op.h"

namespace isaac::os::ops {
namespace {

using holoscan::schema::ColorSpace;
using holoscan::schema::ImageEncoding;
using namespace std::chrono_literals;
constexpr DLDataType kUInt8{static_cast<std::uint8_t>(kDLUInt), 8U, 1U};
constexpr std::int64_t kCaptureTime = 42;
constexpr std::uint64_t kFrameId = 7;
constexpr holoscan::TraceId kTraceId = 11;

struct Capture {
  holoscan::schema::ImageT descriptor;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  std::vector<std::uint8_t> bytes;
};

Capture packed_capture(ImageEncoding encoding) {
  Capture result;
  const bool uyvy = encoding == holoscan::schema::ImageEncoding_UYVY;
  result.descriptor.width = 4;
  result.descriptor.height = 2;
  result.descriptor.encoding =
      uyvy ? holoscan::schema::ImageEncoding_UYVY : holoscan::schema::ImageEncoding_YUYV;
  result.shape = {2, 8};
  result.strides = {12, 1};
  result.bytes.assign(20, 0xEE);
  const std::size_t luma_index = uyvy ? 1U : 0U;
  const std::size_t chroma_index = 1U - luma_index;
  for (std::size_t y = 0; y < 2; ++y) {
    // The trained preprocessing uses the even row's chroma for both packed rows.
    const std::uint8_t cb = y == 0 ? 240 : 16;
    for (std::size_t x = 0; x < 4; ++x) {
      const auto offset = 12 * y + 2 * x;
      result.bytes[offset + luma_index] = 126;
      result.bytes[offset + chroma_index] = x % 2 == 0 ? cb : 128;
    }
  }
  return result;
}

Capture native_capture(ImageEncoding encoding) {
  if (encoding != holoscan::schema::ImageEncoding_NV12) return packed_capture(encoding);
  Capture result;
  result.descriptor.width = 4;
  result.descriptor.height = 4;
  result.descriptor.encoding = holoscan::schema::ImageEncoding_NV12;
  result.descriptor.plane_layouts = {{4, 8, 32}, {40, 6, 12}};
  result.shape = {56};
  result.bytes.assign(56, 0xEE);
  for (std::size_t y = 0; y < 4; ++y) {
    for (std::size_t x = 0; x < 4; ++x) result.bytes[4 + 8 * y + x] = 126;
  }
  // Unequal Y/UV pitches and nonzero offsets must survive the descriptor adapter.
  for (std::size_t y = 0; y < 2; ++y) {
    result.bytes[40 + 6 * y] = 240;
    result.bytes[41 + 6 * y] = 128;
    result.bytes[42 + 6 * y] = 240;
    result.bytes[43 + 6 * y] = 128;
  }
  return result;
}

class CaptureSource final : public holoscan::Operator<> {
 public:
  explicit CaptureSource(Capture capture) : capture_(std::move(capture)) {}
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(frame, "frame")

        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = kUInt8,
                               .rank = static_cast<std::uint32_t>(capture_.shape.size())},
            .bounds = holoscan::tensor_bounds(capture_.bytes.size()),
            .storage = holoscan::TensorOutputStorage::kRuntimePool});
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
    auto loan = capture_.strides.empty()
                    ? frame.allocate_tensor({.shape = capture_.shape, .dtype = kUInt8})
                    : frame.allocate_tensor(
                          {.shape = capture_.shape,
                           .dtype = kUInt8,
                           .byte_strides = holoscan::TensorByteStridesSpan{capture_.strides}});
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    auto writer = loan->write(context.cuda_stream());
    if (!writer) return holoscan::make_unexpected(std::move(writer).error());
    const auto copied =
        cudaMemcpyAsync(writer->data(), capture_.bytes.data(), capture_.bytes.size(),
                        cudaMemcpyHostToDevice, context.cuda_stream().get());
    if (copied != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, cudaGetErrorString(copied)});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) return holoscan::make_unexpected(std::move(committed).error());
    sent_ = true;
    return frame.emit_tensor(std::move(*loan), capture_.descriptor,
                             {.capture_time = context.clock().at_ns(kCaptureTime),
                              .frame_id = kFrameId,
                              .trace = holoscan::TraceContext::root(kTraceId),
                              .flags = holoscan::SampleFlags::kDegraded});
  }
  holoscan::Output<holoscan::schema::ImageT> frame;

 private:
  Capture capture_;
  bool sent_{};
};

struct RgbResult {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  std::vector<std::uint8_t> pixels;
  DLDataType dtype{};
  holoscan::SampleMetadata metadata;
  std::size_t samples{};
  holoscan::RunTermination termination{};
  holoscan::ErrorCode error_code{holoscan::ErrorCode::kSuccess};
  std::string error_operator;
};

class RgbSink final : public holoscan::Operator<> {
 public:
  explicit RgbSink(std::shared_ptr<RgbResult> result) : result_(std::move(result)) {}
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(rgb, "rgb")
        .expects_tensor(
            holoscan::TensorInputSpec{.representation = {
                                          .memory_kind = holoscan::MemoryKind::kCudaDevice,
                                          .dtype = kUInt8,
                                          .rank = 3U,
                                          .strides = holoscan::TensorStridePolicy::kContiguousOnly,

                                      }});
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override {
    auto sample = rgb.receive();
    if (!sample) return holoscan::make_unexpected(std::move(sample).error());
    result_->shape = sample->data.shape();
    result_->strides = sample->data.strides();
    result_->dtype = sample->data.dtype();
    result_->metadata = sample->metadata;
    result_->pixels.resize(static_cast<std::size_t>(sample->data.nbytes()));
    const auto copied =
        cudaMemcpyAsync(result_->pixels.data(), sample->data.data(), result_->pixels.size(),
                        cudaMemcpyDeviceToHost, context.cuda_stream().get());
    if (copied != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, cudaGetErrorString(copied)});
    }
    const auto ready = cudaStreamSynchronize(context.cuda_stream().get());
    if (ready != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, cudaGetErrorString(ready)});
    }
    ++result_->samples;
    return {};
  }
  holoscan::Input<holoscan::Tensor> rgb;

 private:
  std::shared_ptr<RgbResult> result_;
};

std::shared_ptr<RgbResult> run_conversion(Capture capture, ImageEncoding encoding,
                                          ColorSpace standard, std::uint32_t width,
                                          std::uint32_t height) {
  auto result = std::make_shared<RgbResult>();
  holoscan::Graph graph{"native-yuv-to-rgb"};
  const auto source = graph.op<CaptureSource>("source", std::move(capture));
  const auto converter = graph.op<YuvToRgbOp>("convert", encoding, standard, width, height);
  const auto sink = graph.op<RgbSink>("sink", result);
  graph.add_flow(source->frame, converter->image);
  graph.add_flow(converter->rgb, sink->rgb);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device({"source", "frame", holoscan::DeviceId{0}});
  options.deployment.bind_tensor_output_device({"convert", "out_image", holoscan::DeviceId{0}});
  const auto plan = holoscan::compile(graph, options);
  EXPECT_TRUE(plan.ok()) << plan.json();
  if (!plan.ok()) return result;
  auto session = holoscan::run_async(plan);
  session.wait();
  result->termination = session.termination();
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.detail) {
      result->error_code = diagnostic.detail->error.code;
      result->error_operator = diagnostic.detail->operator_path;
    }
  }
  return result;
}

struct ConversionCase {
  ImageEncoding encoding;
  ColorSpace standard;
  std::uint32_t width;
  std::uint32_t height;
  std::array<std::uint8_t, 3> pixel;
};

class YuvToRgbOperator : public ::testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0)) {
      GTEST_SKIP() << "No CUDA device is available.";
    }
    ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  }
};

class NativeYuvToRgb : public YuvToRgbOperator,
                       public ::testing::WithParamInterface<ConversionCase> {};

TEST(YuvToRgbConfig, RejectsUnsupportedColorSpace) {
  EXPECT_THROW(YuvToRgbOp(holoscan::schema::ImageEncoding_NV12,
                          holoscan::schema::ColorSpace_REC2020, 2U, 2U),
               std::invalid_argument);
}

TEST_P(NativeYuvToRgb, PreservesNativePixelsOddHwcOutputAndProvenance) {
  const auto& test = GetParam();
  const auto result = run_conversion(native_capture(test.encoding), test.encoding, test.standard,
                                     test.width, test.height);
  ASSERT_EQ(result->termination, holoscan::RunTermination::kRequestedCompleted);
  ASSERT_EQ(result->samples, 1U);
  EXPECT_EQ(result->shape, (std::vector<std::int64_t>{test.height, test.width, 3}));
  EXPECT_EQ(result->strides, (std::vector<std::int64_t>{3LL * test.width, 3, 1}));
  EXPECT_EQ(result->dtype.code, kUInt8.code);
  EXPECT_EQ(result->dtype.bits, kUInt8.bits);
  EXPECT_EQ(result->dtype.lanes, kUInt8.lanes);
  std::vector<std::uint8_t> expected(std::size_t{3} * test.width * test.height);
  for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = test.pixel[i % test.pixel.size()];
  EXPECT_EQ(result->pixels, expected);
  EXPECT_EQ(result->metadata.capture_time().timestamp_ns, kCaptureTime);
  EXPECT_EQ(result->metadata.frame_id, kFrameId);
  EXPECT_EQ(result->metadata.trace_id, kTraceId);
  EXPECT_EQ(result->metadata.flags, holoscan::SampleFlags::kDegraded);
}

INSTANTIATE_TEST_SUITE_P(NativeFormats, NativeYuvToRgb,
                         ::testing::Values(ConversionCase{holoscan::schema::ImageEncoding_NV12,
                                                          holoscan::schema::ColorSpace_REC709,
                                                          1U,
                                                          1U,
                                                          {126, 105, 255}},
                                           ConversionCase{holoscan::schema::ImageEncoding_UYVY,
                                                          holoscan::schema::ColorSpace_REC601,
                                                          2U,
                                                          1U,
                                                          {126, 87, 255}},
                                           ConversionCase{holoscan::schema::ImageEncoding_YUYV,
                                                          holoscan::schema::ColorSpace_REC601,
                                                          227U,
                                                          227U,
                                                          {126, 87, 255}}));

TEST_F(YuvToRgbOperator, RejectsPackedTensorWithTooFewRowsBeforeLaunchingConversion) {
  auto capture = packed_capture(holoscan::schema::ImageEncoding_UYVY);
  capture.shape = {1, 16};
  capture.strides = {16, 1};
  capture.bytes.resize(16);
  const auto result = run_conversion(std::move(capture), holoscan::schema::ImageEncoding_UYVY,
                                     holoscan::schema::ColorSpace_REC601, 2U, 1U);
  EXPECT_EQ(result->termination, holoscan::RunTermination::kFailed);
  EXPECT_EQ(result->error_code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(result->error_operator, "convert");
  EXPECT_EQ(result->samples, 0U);
}

}  // namespace
}  // namespace isaac::os::ops
