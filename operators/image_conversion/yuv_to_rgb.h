/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_H
#define ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_H

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace isaac::os::image_preprocessing {

enum class YuvLayout : std::uint8_t {
  /// Semi-planar 4:2:0: a luma plane, then interleaved Cb and Cr at half resolution.
  kNv12,
  /// Packed 4:2:2, U Y V Y.
  kUyvy,
  /// Packed 4:2:2, Y U Y V.
  kYuyv,
};

/// YCbCr color matrices.
enum class ColorStandard : std::uint8_t { kBt601, kBt709 };

/// A YCbCr image in device memory. Pitches are in bytes and must cover a complete image row.
/// `chroma` and `chroma_pitch` apply to NV12 only.
struct YuvImage {
  const std::uint8_t* luma{};
  std::size_t luma_pitch{};
  const std::uint8_t* chroma{};
  std::size_t chroma_pitch{};
  std::uint32_t width{};
  std::uint32_t height{};
  YuvLayout layout{YuvLayout::kNv12};
};

/// Converts a YCbCr image to packed RGB and resizes it with bilinear sampling, in one pass.
///
/// Match training by rounding to RGB8 before interpolation and taking packed 4:2:2 chroma
/// from even rows. Source dimensions must be even. Output dimensions may be any positive size.
cudaError_t convert_yuv_to_rgb(const YuvImage& source, ColorStandard standard,
                               std::uint8_t* destination, std::uint32_t destination_width,
                               std::uint32_t destination_height, std::size_t destination_pitch,
                               cudaStream_t stream);

}  // namespace isaac::os::image_preprocessing

#endif  // ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_H
