/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_SIPL_CAMERA_CONFIG_H
#define ISAAC_OS_COMMON_SIPL_CAMERA_CONFIG_H

#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <holoscan/config/codec.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/sensor_io/schemas/image_generated.h>

namespace isaac::os::sipl {

struct SiplGmslCameraEntry {
  std::string name;
  std::int64_t sensor_id{};
  std::string layout;
  std::string color_standard{"bt709"};
};

}  // namespace isaac::os::sipl

template <>
struct holoscan::config::ConfigCodec<isaac::os::sipl::SiplGmslCameraEntry>
    : holoscan::config::ObjectCodec<isaac::os::sipl::SiplGmslCameraEntry> {
  static constexpr auto fields = std::tuple{
      object_field("name", &isaac::os::sipl::SiplGmslCameraEntry::name),
      object_field("sensor_id", &isaac::os::sipl::SiplGmslCameraEntry::sensor_id),
      object_field("layout", &isaac::os::sipl::SiplGmslCameraEntry::layout),
      defaulted_object_field("color_standard",
                             &isaac::os::sipl::SiplGmslCameraEntry::color_standard),
  };
};

namespace isaac::os::sipl {

struct SiplGmslCameraParams {
  std::string platform_config_file;
  std::string platform_config;
  std::vector<std::int64_t> link_masks;
  std::string nito_base_path;
  std::int64_t capture_buffer_count{8};
  double frame_timeout{10.0};
  std::vector<std::string> fsync_command;
  double fsync_delay{1.0};
  std::int64_t output_width{640};
  std::int64_t output_height{480};
  std::vector<SiplGmslCameraEntry> cameras;
};

HOLOSCAN_PARAM_SCHEMA(
    SiplGmslCameraParams, holoscan::param_schema("com.nvidia.isaac.SiplGmslCameraParams", 1),
    holoscan::field<&SiplGmslCameraParams::platform_config_file>("platform_config_file"),
    holoscan::field<&SiplGmslCameraParams::platform_config>("platform_config"),
    holoscan::field<&SiplGmslCameraParams::link_masks>("link_masks"),
    holoscan::field<&SiplGmslCameraParams::nito_base_path>("nito_base_path"),
    holoscan::field<&SiplGmslCameraParams::capture_buffer_count>("capture_buffer_count"),
    holoscan::field<&SiplGmslCameraParams::frame_timeout>("frame_timeout"),
    holoscan::field<&SiplGmslCameraParams::fsync_command>("fsync_command"),
    holoscan::field<&SiplGmslCameraParams::fsync_delay>("fsync_delay"),
    holoscan::field<&SiplGmslCameraParams::output_width>("output_width"),
    holoscan::field<&SiplGmslCameraParams::output_height>("output_height"),
    holoscan::field<&SiplGmslCameraParams::cameras>("cameras"));

struct SiplGmslCameraConfig {
  struct Camera {
    std::string name;
    std::uint32_t sensor_id{};
    holoscan::schema::ImageEncoding encoding{};
    holoscan::schema::ColorSpace color_standard{holoscan::schema::ColorSpace_REC601};
  };
  std::string platform_config_file;
  std::string platform_config;
  std::vector<std::uint16_t> link_masks;
  std::string nito_base_path;
  std::uint32_t capture_buffer_count{};
  std::uint32_t timeout_us{};
  std::vector<std::string> fsync_command;
  std::chrono::milliseconds fsync_delay{};
  std::uint32_t output_width{};
  std::uint32_t output_height{};
  std::vector<Camera> cameras;
};

inline SiplGmslCameraConfig to_service_config(const SiplGmslCameraParams& params) {
  const auto in_range = [](std::int64_t value, std::int64_t low, std::int64_t high,
                           const char* what) {
    if (value < low || value > high) {
      throw std::invalid_argument(
          std::format("The camera {} must be between {} and {}.", what, low, high));
    }
    return value;
  };
  const auto seconds = [](double value, const char* what) {
    if (!std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument(std::string{"The camera "} + what +
                                  " must be a non-negative duration.");
    }
    return std::chrono::duration<double>(value);
  };
  const auto timeout = seconds(params.frame_timeout, "frame timeout");
  const auto timeout_us = std::chrono::duration<double, std::micro>{timeout}.count();
  if (timeout_us >= static_cast<double>(std::numeric_limits<std::uint32_t>::max()) + 1.0) {
    throw std::invalid_argument("The camera timeout is too large.");
  }
  const auto fsync_delay_ms =
      std::chrono::duration<double, std::milli>{seconds(params.fsync_delay, "frame sync delay")}
          .count();
  if (fsync_delay_ms >= static_cast<double>(std::chrono::milliseconds::max().count())) {
    throw std::invalid_argument("The camera frame sync delay is too large.");
  }
  SiplGmslCameraConfig config{
      .platform_config_file = params.platform_config_file,
      .platform_config = params.platform_config,
      .nito_base_path = params.nito_base_path,
      .capture_buffer_count = static_cast<std::uint32_t>(
          in_range(params.capture_buffer_count, 3, 64, "capture buffer count")),
      .timeout_us = static_cast<std::uint32_t>(timeout_us),
      .fsync_command = params.fsync_command,
      .fsync_delay =
          std::chrono::milliseconds{static_cast<std::chrono::milliseconds::rep>(fsync_delay_ms)},
      .output_width =
          static_cast<std::uint32_t>(in_range(params.output_width, 1, 8192, "output width")),
      .output_height =
          static_cast<std::uint32_t>(in_range(params.output_height, 1, 8192, "output height")),
  };
  for (const std::int64_t mask : params.link_masks) {
    config.link_masks.push_back(static_cast<std::uint16_t>(in_range(mask, 0, 0xFF, "link mask")));
  }
  for (const SiplGmslCameraEntry& entry : params.cameras) {
    holoscan::schema::ImageEncoding encoding{};
    if (entry.layout == "nv12") {
      encoding = holoscan::schema::ImageEncoding_NV12;
    } else if (entry.layout == "uyvy") {
      encoding = holoscan::schema::ImageEncoding_UYVY;
    } else if (entry.layout == "yuyv") {
      encoding = holoscan::schema::ImageEncoding_YUYV;
    } else {
      throw std::invalid_argument("The " + entry.name + " camera has unsupported layout " +
                                  entry.layout + ".");
    }
    holoscan::schema::ColorSpace standard{};
    if (entry.color_standard == "bt709") {
      standard = holoscan::schema::ColorSpace_REC709;
    } else if (entry.color_standard == "bt601") {
      standard = holoscan::schema::ColorSpace_REC601;
    } else {
      throw std::invalid_argument("The " + entry.name + " camera has unsupported color standard " +
                                  entry.color_standard + ".");
    }
    config.cameras.push_back({
        .name = entry.name,
        .sensor_id = static_cast<std::uint32_t>(
            in_range(entry.sensor_id, 0, std::numeric_limits<std::int32_t>::max(), "sensor id")),
        .encoding = encoding,
        .color_standard = standard,
    });
  }
  return config;
}

}  // namespace isaac::os::sipl

#endif  // ISAAC_OS_COMMON_SIPL_CAMERA_CONFIG_H
