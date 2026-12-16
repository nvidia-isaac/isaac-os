/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include "operators/image_conversion/yuv_to_rgb.h"

namespace isaac::os::image_preprocessing {
namespace {

#define ISAAC_ASSERT_CUDA(call) ASSERT_EQ((call), cudaSuccess)

struct Sample {
  std::uint8_t y;
  std::uint8_t cb;
  std::uint8_t cr;
  std::array<std::uint8_t, 3> rgb;
};

// Full-range BT.601 and BT.709 RGB8 reference values from CV-CUDA 0.14 on Thor.
constexpr std::array<Sample, 6> kBt601{{
    {16, 128, 128, {16, 16, 16}},
    {235, 128, 128, {235, 235, 235}},
    {126, 240, 128, {126, 87, 255}},
    {126, 16, 128, {126, 165, 0}},
    {126, 128, 240, {255, 46, 126}},
    {81, 90, 240, {238, 14, 14}},
}};
constexpr std::array<Sample, 6> kBt709{{
    {16, 128, 128, {16, 16, 16}},
    {235, 128, 128, {235, 235, 235}},
    {126, 240, 128, {126, 105, 255}},
    {126, 16, 128, {126, 147, 0}},
    {126, 128, 240, {255, 74, 126}},
    {81, 90, 240, {255, 36, 10}},
}};

class YuvToRgbTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    const cudaError_t result = cudaGetDeviceCount(&devices);
    if (result == cudaErrorNoDevice || (result == cudaSuccess && devices == 0)) {
      GTEST_SKIP() << "No CUDA device is available.";
    }
    ASSERT_EQ(result, cudaSuccess)
        << "Unable to enumerate CUDA devices: " << cudaGetErrorString(result);
  }

  /// Converts a 2x2 source image and returns every output RGB pixel.
  std::vector<std::uint8_t> convert_image(const std::vector<std::uint8_t>& source, YuvLayout layout,
                                          ColorStandard standard, std::uint32_t width = 2U,
                                          std::uint32_t height = 2U) {
    const std::size_t output_bytes = static_cast<std::size_t>(width) * height * 3U;
    std::uint8_t* device_source = nullptr;
    std::uint8_t* device_rgb = nullptr;
    EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_source), source.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_rgb), output_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(device_source, source.data(), source.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    const bool nv12 = layout == YuvLayout::kNv12;
    const YuvImage image{.luma = device_source,
                         .luma_pitch = nv12 ? 2U : 4U,
                         .chroma = nv12 ? device_source + 4 : nullptr,
                         .chroma_pitch = 2U,
                         .width = 2U,
                         .height = 2U,
                         .layout = layout};
    EXPECT_EQ(convert_yuv_to_rgb(image, standard, device_rgb, width, height, width * 3U, nullptr),
              cudaSuccess);
    std::vector<std::uint8_t> rgb(output_bytes);
    EXPECT_EQ(cudaMemcpy(rgb.data(), device_rgb, rgb.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(device_source);
    cudaFree(device_rgb);
    return rgb;
  }

  std::array<std::uint8_t, 3> convert_uniform(const std::vector<std::uint8_t>& source,
                                              YuvLayout layout, ColorStandard standard) {
    const auto rgb = convert_image(source, layout, standard);
    return {rgb[0], rgb[1], rgb[2]};
  }
};

TEST_F(YuvToRgbTest, MatchesCvCudaForNv12) {
  for (const auto& [standard, samples] :
       {std::pair{ColorStandard::kBt601, kBt601}, std::pair{ColorStandard::kBt709, kBt709}}) {
    for (const Sample& sample : samples) {
      const std::vector<std::uint8_t> nv12{sample.y, sample.y,  sample.y,
                                           sample.y, sample.cb, sample.cr};
      EXPECT_EQ(convert_uniform(nv12, YuvLayout::kNv12, standard), sample.rgb)
          << "Y " << int{sample.y} << " Cb " << int{sample.cb} << " Cr " << int{sample.cr};
    }
  }
}

TEST_F(YuvToRgbTest, ReadsPackedYuvInEitherOrder) {
  for (const Sample& sample : kBt601) {
    const std::vector<std::uint8_t> uyvy{sample.cb, sample.y, sample.cr, sample.y,
                                         sample.cb, sample.y, sample.cr, sample.y};
    const std::vector<std::uint8_t> yuyv{sample.y, sample.cb, sample.y, sample.cr,
                                         sample.y, sample.cb, sample.y, sample.cr};
    EXPECT_EQ(convert_uniform(uyvy, YuvLayout::kUyvy, ColorStandard::kBt601), sample.rgb);
    EXPECT_EQ(convert_uniform(yuyv, YuvLayout::kYuyv, ColorStandard::kBt601), sample.rgb);
  }
}

TEST_F(YuvToRgbTest, UsesEvenRowChromaForBothPackedRows) {
  const std::vector<std::uint8_t> uyvy{240, 126, 128, 126, 16, 126, 128, 126};
  const std::vector<std::uint8_t> yuyv{126, 240, 126, 128, 126, 16, 126, 128};
  // Both rows use the even row's blue chroma, including the two odd-row output pixels.
  const std::vector<std::uint8_t> expected{126, 87, 255, 126, 87, 255, 126, 87, 255, 126, 87, 255};
  EXPECT_EQ(convert_image(uyvy, YuvLayout::kUyvy, ColorStandard::kBt601), expected);
  EXPECT_EQ(convert_image(yuyv, YuvLayout::kYuyv, ColorStandard::kBt601), expected);
}

TEST_F(YuvToRgbTest, ClipsRgbBeforeResizeInterpolation) {
  const std::vector<std::uint8_t> nv12{0, 200, 0, 200, 128, 240};
  // Source RGB is (157, 0, 0) and (255, 120, 200). Their midpoint is (206, 60, 100).
  // Clipping only after interpolation would instead produce (255, 20, 100).
  EXPECT_EQ(convert_image(nv12, YuvLayout::kNv12, ColorStandard::kBt601, 1U, 1U),
            (std::vector<std::uint8_t>{206, 60, 100}));
}

TEST_F(YuvToRgbTest, RejectsOddSizesAndMissingChroma) {
  std::uint8_t byte = 0;
  const YuvImage odd{.luma = &byte,
                     .luma_pitch = 3U,
                     .chroma = &byte,
                     .chroma_pitch = 4U,
                     .width = 3U,
                     .height = 2U};
  EXPECT_EQ(convert_yuv_to_rgb(odd, ColorStandard::kBt709, &byte, 2U, 2U, 6U, nullptr),
            cudaErrorInvalidValue);
  const YuvImage no_chroma{
      .luma = &byte, .luma_pitch = 2U, .chroma_pitch = 2U, .width = 2U, .height = 2U};
  EXPECT_EQ(convert_yuv_to_rgb(no_chroma, ColorStandard::kBt709, &byte, 2U, 2U, 6U, nullptr),
            cudaErrorInvalidValue);
}

TEST_F(YuvToRgbTest, RejectsUndersizedSourcePitches) {
  std::uint8_t* device_source = nullptr;
  std::uint8_t* device_rgb = nullptr;
  ISAAC_ASSERT_CUDA(cudaMalloc(reinterpret_cast<void**>(&device_source), 16U));
  ISAAC_ASSERT_CUDA(cudaMalloc(reinterpret_cast<void**>(&device_rgb), 12U));
  YuvImage image{.luma = device_source,
                 .luma_pitch = 1U,
                 .chroma = device_source + 8U,
                 .chroma_pitch = 2U,
                 .width = 2U,
                 .height = 2U};
  EXPECT_EQ(convert_yuv_to_rgb(image, ColorStandard::kBt601, device_rgb, 2U, 2U, 6U, nullptr),
            cudaErrorInvalidValue);
  image.luma_pitch = 2U;
  image.chroma_pitch = 1U;
  EXPECT_EQ(convert_yuv_to_rgb(image, ColorStandard::kBt601, device_rgb, 2U, 2U, 6U, nullptr),
            cudaErrorInvalidValue);
  image.luma_pitch = 3U;
  for (const YuvLayout layout : {YuvLayout::kUyvy, YuvLayout::kYuyv}) {
    image.layout = layout;
    EXPECT_EQ(convert_yuv_to_rgb(image, ColorStandard::kBt601, device_rgb, 2U, 2U, 6U, nullptr),
              cudaErrorInvalidValue);
  }
  cudaFree(device_source);
  cudaFree(device_rgb);
}

TEST_F(YuvToRgbTest, ResizesPitchedPlanesWithoutWritingOutputPadding) {
  // Resize an 8x4 grayscale ramp to 4x2, averaging each 2x2 block.
  const std::array<std::uint8_t, 32U> luma{20,  40,  60,  80,  100, 120, 140, 160, 40,  60,  80,
                                           100, 120, 140, 160, 180, 80,  100, 120, 140, 160, 180,
                                           200, 220, 100, 120, 140, 160, 180, 200, 220, 240};
  const std::array<std::uint8_t, 16U> chroma{128, 128, 128, 128, 128, 128, 128, 128,
                                             128, 128, 128, 128, 128, 128, 128, 128};
  std::uint8_t* device_luma = nullptr;
  std::uint8_t* device_chroma = nullptr;
  std::uint8_t* device_rgb = nullptr;
  std::size_t luma_pitch = 0U;
  std::size_t chroma_pitch = 0U;
  std::size_t rgb_pitch = 0U;
  ISAAC_ASSERT_CUDA(cudaMallocPitch(reinterpret_cast<void**>(&device_luma), &luma_pitch, 8U, 4U));
  ISAAC_ASSERT_CUDA(
      cudaMallocPitch(reinterpret_cast<void**>(&device_chroma), &chroma_pitch, 8U, 2U));
  ISAAC_ASSERT_CUDA(cudaMallocPitch(reinterpret_cast<void**>(&device_rgb), &rgb_pitch, 12U, 2U));
  ISAAC_ASSERT_CUDA(
      cudaMemcpy2D(device_luma, luma_pitch, luma.data(), 8U, 8U, 4U, cudaMemcpyHostToDevice));
  ISAAC_ASSERT_CUDA(
      cudaMemcpy2D(device_chroma, chroma_pitch, chroma.data(), 8U, 8U, 2U, cudaMemcpyHostToDevice));
  ISAAC_ASSERT_CUDA(cudaMemset(device_rgb, 0xA5, rgb_pitch * 2U));
  const YuvImage image{.luma = device_luma,
                       .luma_pitch = luma_pitch,
                       .chroma = device_chroma,
                       .chroma_pitch = chroma_pitch,
                       .width = 8U,
                       .height = 4U};
  ISAAC_ASSERT_CUDA(
      convert_yuv_to_rgb(image, ColorStandard::kBt709, device_rgb, 4U, 2U, rgb_pitch, nullptr));
  std::vector<std::uint8_t> rgb(rgb_pitch * 2U);
  ISAAC_ASSERT_CUDA(cudaMemcpy(rgb.data(), device_rgb, rgb.size(), cudaMemcpyDeviceToHost));
  const std::array<std::uint8_t, 8U> expected{40, 80, 120, 160, 100, 140, 180, 220};
  for (std::size_t row = 0U; row < 2U; ++row) {
    for (std::size_t column = 0U; column < 12U; ++column) {
      EXPECT_EQ(rgb[row * rgb_pitch + column], expected[row * 4U + column / 3U]);
    }
    for (std::size_t column = 12U; column < rgb_pitch; ++column) {
      EXPECT_EQ(rgb[row * rgb_pitch + column], 0xA5);
    }
  }
  cudaFree(device_luma);
  cudaFree(device_chroma);
  cudaFree(device_rgb);
}

}  // namespace
}  // namespace isaac::os::image_preprocessing
