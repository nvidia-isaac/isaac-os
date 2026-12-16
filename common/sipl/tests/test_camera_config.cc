/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "common/sipl/camera_config.h"

namespace isaac::os::sipl {
namespace {

TEST(SiplGmslCameraParams, PreservesFractionalDurationConversion) {
  SiplGmslCameraParams params;
  params.frame_timeout = 1.23456789;
  params.fsync_delay = 1.23456789;
  const auto config = to_service_config(params);
  EXPECT_EQ(config.timeout_us, 1'234'567U);
  EXPECT_EQ(config.fsync_delay, std::chrono::milliseconds{1234});

  params.frame_timeout = 0.0;
  params.fsync_delay = 0.0005;
  const auto zero = to_service_config(params);
  EXPECT_EQ(zero.timeout_us, 0U);
  EXPECT_EQ(zero.fsync_delay, std::chrono::milliseconds::zero());
}

TEST(SiplGmslCameraParams, AllowsOddRgbOutputAndRejectsEmptyOutput) {
  SiplGmslCameraParams params;
  params.output_width = 1;
  params.output_height = 1;
  const auto single_pixel = to_service_config(params);
  EXPECT_EQ(single_pixel.output_width, 1U);
  EXPECT_EQ(single_pixel.output_height, 1U);
  params.output_width = 227;
  params.output_height = 227;
  EXPECT_EQ(to_service_config(params).output_width, 227U);
  params.output_width = 0;
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
  params.output_width = 1;
  params.output_height = 0;
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
}

TEST(SiplGmslCameraParams, PreservesTheConfiguredEncodingAndColorStandard) {
  SiplGmslCameraParams params;
  params.cameras = {{"head", 0, "nv12"}, {"left", 2, "uyvy", "bt601"}, {"right", 3, "yuyv"}};
  const auto config = to_service_config(params);
  ASSERT_EQ(config.cameras.size(), 3U);
  EXPECT_EQ(config.cameras[0].encoding, holoscan::schema::ImageEncoding_NV12);
  EXPECT_EQ(config.cameras[1].encoding, holoscan::schema::ImageEncoding_UYVY);
  EXPECT_EQ(config.cameras[2].encoding, holoscan::schema::ImageEncoding_YUYV);
  EXPECT_EQ(config.cameras[0].color_standard, holoscan::schema::ColorSpace_REC709);
  EXPECT_EQ(config.cameras[1].color_standard, holoscan::schema::ColorSpace_REC601);
}

TEST(SiplGmslCameraParams, PreservesTheExplicitNitoDirectory) {
  SiplGmslCameraParams params;
  params.nito_base_path = "/camera/calibration";
  EXPECT_EQ(to_service_config(params).nito_base_path, "/camera/calibration");
}

class InvalidCameraDuration : public ::testing::TestWithParam<double> {};

TEST_P(InvalidCameraDuration, RejectsBeforeConversion) {
  const auto value = GetParam();
  SiplGmslCameraParams params;
  params.frame_timeout = value;
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
  params = {};
  params.fsync_delay = value;
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(NegativeNonfiniteAndOversized, InvalidCameraDuration,
                         ::testing::Values(-1.0, std::numeric_limits<double>::quiet_NaN(),
                                           std::numeric_limits<double>::infinity(), 1.0e300));

TEST(SiplGmslCameraParams, ChecksTheSdkMicrosecondBoundaryBeforeConversion) {
  const auto limit = std::chrono::microseconds{
      static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()) + 1};
  const double limit_seconds = std::chrono::duration<double>{limit}.count();
  SiplGmslCameraParams params;
  params.frame_timeout = std::nextafter(limit_seconds, 0.0);
  EXPECT_EQ(to_service_config(params).timeout_us, std::numeric_limits<std::uint32_t>::max());
  params.frame_timeout = std::nextafter(limit_seconds, std::numeric_limits<double>::infinity());
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
}

TEST(SiplGmslCameraParams, ChecksTheSyncDelayMillisecondBoundaryBeforeConversion) {
  const auto maximum = std::chrono::milliseconds::max();
  const double limit_seconds = std::chrono::duration<double>{maximum}.count();
  SiplGmslCameraParams params;
  params.fsync_delay = std::nextafter(limit_seconds, 0.0);
  EXPECT_GT(to_service_config(params).fsync_delay, maximum - std::chrono::milliseconds{4096});
  params.fsync_delay = std::nextafter(limit_seconds, std::numeric_limits<double>::infinity());
  EXPECT_THROW(to_service_config(params), std::invalid_argument);
}

}  // namespace
}  // namespace isaac::os::sipl
