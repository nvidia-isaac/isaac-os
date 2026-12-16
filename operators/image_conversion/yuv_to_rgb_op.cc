/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/image_conversion/yuv_to_rgb_op.h"

#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/sensor_io/provenance.hpp>

namespace isaac::os::ops {
namespace {

constexpr DLDataType kUInt8{static_cast<std::uint8_t>(kDLUInt), 8U, 1U};

image_preprocessing::YuvLayout kernel_layout(holoscan::schema::ImageEncoding encoding) {
  switch (encoding) {
    case holoscan::schema::ImageEncoding_NV12:
      return image_preprocessing::YuvLayout::kNv12;
    case holoscan::schema::ImageEncoding_UYVY:
      return image_preprocessing::YuvLayout::kUyvy;
    case holoscan::schema::ImageEncoding_YUYV:
      return image_preprocessing::YuvLayout::kYuyv;
    default:
      throw std::invalid_argument("The YUV input encoding must be NV12, UYVY, or YUYV.");
  }
}

image_preprocessing::ColorStandard kernel_color_standard(holoscan::schema::ColorSpace color_space) {
  switch (color_space) {
    case holoscan::schema::ColorSpace_REC601:
      return image_preprocessing::ColorStandard::kBt601;
    case holoscan::schema::ColorSpace_REC709:
      return image_preprocessing::ColorStandard::kBt709;
    default:
      throw std::invalid_argument("The YUV color space must be BT.601 or BT.709.");
  }
}

holoscan::expected<image_preprocessing::YuvImage, holoscan::Error> yuv_image_from_descriptor(
    const holoscan::schema::ImageT& descriptor, holoscan::schema::ImageEncoding encoding) {
  if (descriptor.encoding != encoding) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                        std::format("The YUV image has encoding {}, but {} is configured.",
                                    holoscan::schema::EnumNameImageEncoding(descriptor.encoding),
                                    holoscan::schema::EnumNameImageEncoding(encoding))});
  }
  if (descriptor.width % 2 != 0 || descriptor.height % 2 != 0) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                        std::format("The YUV source is {}x{}. Both dimensions must be even.",
                                    descriptor.width, descriptor.height)});
  }
  // Image reception validates Tensor storage and NV12 planes. Check packed row geometry below.
  image_preprocessing::YuvImage source{
      .luma = static_cast<const std::uint8_t*>(descriptor.data->data()),
      .width = static_cast<std::uint32_t>(descriptor.width),
      .height = static_cast<std::uint32_t>(descriptor.height),
      .layout = kernel_layout(encoding),
  };
  if (encoding == holoscan::schema::ImageEncoding_NV12) {
    const auto& luma = descriptor.plane_layouts[0];
    const auto& chroma = descriptor.plane_layouts[1];
    source.luma += luma.offset_bytes();
    source.luma_pitch = luma.row_stride_bytes();
    source.chroma =
        static_cast<const std::uint8_t*>(descriptor.data->data()) + chroma.offset_bytes();
    source.chroma_pitch = chroma.row_stride_bytes();
  } else {
    const auto shape = descriptor.data->shape_span();
    const auto strides = descriptor.data->strides();
    if (shape[0] < descriptor.height || shape[1] < 2LL * descriptor.width ||
        strides[0] < 2LL * descriptor.width || strides[1] != 1) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kInvalidArgument,
          std::format("The packed YUV tensor has shape {}x{} and byte strides {} and {}. "
                      "Use at least {} rows and {} consecutive bytes per row.",
                      shape[0], shape[1], strides[0], strides[1], descriptor.height,
                      2LL * descriptor.width)});
    }
    source.luma_pitch = static_cast<std::size_t>(strides[0]);
  }
  return source;
}

}  // namespace

YuvToRgbOp::YuvToRgbOp(holoscan::schema::ImageEncoding encoding,
                       holoscan::schema::ColorSpace color_space, std::uint32_t output_width,
                       std::uint32_t output_height)
    : encoding_(encoding),
      color_standard_(kernel_color_standard(color_space)),
      output_width_(output_width),
      output_height_(output_height) {
  static_cast<void>(kernel_layout(encoding));
  if (output_width == 0U || output_height == 0U ||
      output_width > std::numeric_limits<std::int32_t>::max() ||
      output_height > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument(
        std::format("RGB output dimensions {}x{} must be positive and fit int32.", output_width,
                    output_height));
  }
}

void YuvToRgbOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(image, "in_image")
      .queue_depth(1U)

      .expects_tensor(holoscan::TensorInputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                             .dtype = kUInt8,
                             .rank = encoding_ == holoscan::schema::ImageEncoding_NV12 ? 1U : 2U}});
  spec.output(rgb, "out_image")
      .max_emits_per_compute(1U)
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation =
              {
                  .memory_kind = holoscan::MemoryKind::kCudaDevice,
                  .dtype = kUInt8,
                  .rank = 3U,
                  .strides = holoscan::TensorStridePolicy::kContiguousOnly,

              },
          .bounds = holoscan::tensor_bounds(static_cast<std::uint64_t>(output_width_) *
                                            output_height_ * 3U),
          .storage = holoscan::TensorOutputStorage::kRuntimePool});
}

holoscan::Contract YuvToRgbOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{image});
  return result;
}

holoscan::expected<void, holoscan::Error> YuvToRgbOp::compute(holoscan::ExecutionContext& context) {
  auto sample = image.receive();
  if (!sample) return holoscan::make_unexpected(std::move(sample).error());
  const holoscan::schema::ImageT& descriptor = sample->data;
  const auto source = yuv_image_from_descriptor(descriptor, encoding_);
  if (!source) return holoscan::make_unexpected(source.error());

  const std::array<std::int64_t, 3U> shape{output_height_, output_width_, 3};
  auto loan = rgb.allocate_tensor({.shape = shape, .dtype = kUInt8});
  if (!loan) return holoscan::make_unexpected(std::move(loan).error());
  auto writer = loan->write(context.cuda_stream());
  if (!writer) return holoscan::make_unexpected(std::move(writer).error());
  const cudaError_t status = image_preprocessing::convert_yuv_to_rgb(
      *source, color_standard_, static_cast<std::uint8_t*>(writer->data()), output_width_,
      output_height_, static_cast<std::size_t>(output_width_) * 3U, context.cuda_stream().get());
  if (status != cudaSuccess) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kFailure, "Unable to convert the YUV image to RGB: " +
                                           std::string{cudaGetErrorString(status)} + "."});
  }
  auto committed = std::move(*writer).commit();
  if (!committed) return holoscan::make_unexpected(std::move(committed).error());
  return rgb.emit(std::move(*loan), holoscan::sensor_io::derive_from(*sample));
}

}  // namespace isaac::os::ops
