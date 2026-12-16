/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/image_conversion/yuv_to_rgb.h"

namespace isaac::os::image_preprocessing {
namespace {

/// YCbCr to RGB coefficients: R = Y + r_cr * Cr', and so on, with Cb' and Cr' centred on 128.
///
/// CV-CUDA AdvCvtColor, which the training images went through, passes luma through unscaled and
/// applies the standard's unscaled chroma matrix, whatever range the source used. Measured against
/// CV-CUDA 0.14 on Thor.
struct Coefficients {
  float r_cr;
  float g_cb;
  float g_cr;
  float b_cb;
};

constexpr Coefficients coefficients_for(float kr, float kb) {
  const float kg = 1.0F - kr - kb;
  return {
      .r_cr = 2.0F * (1.0F - kr),
      .g_cb = -2.0F * kb * (1.0F - kb) / kg,
      .g_cr = -2.0F * kr * (1.0F - kr) / kg,
      .b_cb = 2.0F * (1.0F - kb),
  };
}

__device__ __forceinline__ unsigned char saturate(float value) {
  return static_cast<unsigned char>(fminf(fmaxf(rintf(value), 0.0F), 255.0F));
}

struct Rgb {
  float r;
  float g;
  float b;
};

/// The 8-bit RGB value of one source pixel.
__device__ Rgb source_pixel(const YuvImage& image, Coefficients k, int x, int y) {
  int luma = 0;
  int cb = 0;
  int cr = 0;
  const int pair = (x / 2) * 2;
  switch (image.layout) {
    case YuvLayout::kNv12: {
      luma = image.luma[static_cast<std::size_t>(y) * image.luma_pitch + x];
      const std::uint8_t* chroma =
          image.chroma + static_cast<std::size_t>(y / 2) * image.chroma_pitch;
      cb = chroma[pair];
      cr = chroma[pair + 1];
      break;
    }
    case YuvLayout::kUyvy:
    case YuvLayout::kYuyv: {
      const bool uyvy = image.layout == YuvLayout::kUyvy;
      luma = image.luma[static_cast<std::size_t>(y) * image.luma_pitch + 2 * x + (uyvy ? 1 : 0)];
      const std::uint8_t* chroma =
          image.luma + static_cast<std::size_t>(y & ~1) * image.luma_pitch + 2 * pair;
      cb = chroma[uyvy ? 0 : 1];
      cr = chroma[uyvy ? 2 : 3];
      break;
    }
  }
  const float yl = static_cast<float>(luma);
  const float u = static_cast<float>(cb - 128);
  const float v = static_cast<float>(cr - 128);
  return {
      .r = static_cast<float>(saturate(yl + k.r_cr * v)),
      .g = static_cast<float>(saturate(yl + k.g_cb * u + k.g_cr * v)),
      .b = static_cast<float>(saturate(yl + k.b_cb * u)),
  };
}

__global__ void convert_kernel(YuvImage image, Coefficients k, std::uint8_t* destination,
                               std::uint32_t width, std::uint32_t height, std::size_t pitch,
                               float scale_x, float scale_y) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= static_cast<int>(width) || y >= static_cast<int>(height)) {
    return;
  }
  // Pixel-center aligned bilinear sampling, clamped at the edges, as CV-CUDA Resize does.
  const float source_x = fmaxf((static_cast<float>(x) + 0.5F) * scale_x - 0.5F, 0.0F);
  const float source_y = fmaxf((static_cast<float>(y) + 0.5F) * scale_y - 0.5F, 0.0F);
  const int x0 = min(static_cast<int>(source_x), static_cast<int>(image.width) - 1);
  const int y0 = min(static_cast<int>(source_y), static_cast<int>(image.height) - 1);
  const int x1 = min(x0 + 1, static_cast<int>(image.width) - 1);
  const int y1 = min(y0 + 1, static_cast<int>(image.height) - 1);
  const float wx = source_x - static_cast<float>(x0);
  const float wy = source_y - static_cast<float>(y0);

  const Rgb p00 = source_pixel(image, k, x0, y0);
  const Rgb p01 = source_pixel(image, k, x1, y0);
  const Rgb p10 = source_pixel(image, k, x0, y1);
  const Rgb p11 = source_pixel(image, k, x1, y1);
  const auto blend = [&](float a, float b, float c, float d) {
    return (a * (1.0F - wx) + b * wx) * (1.0F - wy) + (c * (1.0F - wx) + d * wx) * wy;
  };
  std::uint8_t* out = destination + static_cast<std::size_t>(y) * pitch + 3 * x;
  out[0] = saturate(blend(p00.r, p01.r, p10.r, p11.r));
  out[1] = saturate(blend(p00.g, p01.g, p10.g, p11.g));
  out[2] = saturate(blend(p00.b, p01.b, p10.b, p11.b));
}

}  // namespace

cudaError_t convert_yuv_to_rgb(const YuvImage& source, ColorStandard standard,
                               std::uint8_t* destination, std::uint32_t destination_width,
                               std::uint32_t destination_height, std::size_t destination_pitch,
                               cudaStream_t stream) {
  if (source.luma == nullptr || destination == nullptr || source.width == 0U ||
      source.height == 0U || (source.width % 2U) != 0U || (source.height % 2U) != 0U ||
      destination_width == 0U || destination_height == 0U ||
      destination_pitch < static_cast<std::size_t>(destination_width) * 3U ||
      (source.layout == YuvLayout::kNv12 && source.chroma == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const bool nv12 = source.layout == YuvLayout::kNv12;
  const std::size_t source_row_bytes = static_cast<std::size_t>(source.width) * (nv12 ? 1U : 2U);
  if (source.luma_pitch < source_row_bytes || (nv12 && source.chroma_pitch < source.width)) {
    return cudaErrorInvalidValue;
  }
  const Coefficients k = standard == ColorStandard::kBt709 ? coefficients_for(0.2126F, 0.0722F)
                                                           : coefficients_for(0.299F, 0.114F);
  const dim3 block(32, 8);
  const dim3 grid((destination_width + block.x - 1) / block.x,
                  (destination_height + block.y - 1) / block.y);
  convert_kernel<<<grid, block, 0, stream>>>(
      source, k, destination, destination_width, destination_height, destination_pitch,
      static_cast<float>(source.width) / static_cast<float>(destination_width),
      static_cast<float>(source.height) / static_cast<float>(destination_height));
  return cudaGetLastError();
}

}  // namespace isaac::os::image_preprocessing
