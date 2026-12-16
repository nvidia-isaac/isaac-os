/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_OP_H
#define ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_OP_H

#include <cstdint>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "operators/image_conversion/yuv_to_rgb.h"

namespace isaac::os::ops {

/// Converts and resizes one native YUV frame to a contiguous HWC RGB8 tensor.
class YuvToRgbOp final : public holoscan::Operator<> {
 public:
  YuvToRgbOp(holoscan::schema::ImageEncoding encoding, holoscan::schema::ColorSpace color_space,
             std::uint32_t output_width, std::uint32_t output_height);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::schema::ImageT> image;
  holoscan::Output<holoscan::Tensor> rgb;

 private:
  holoscan::schema::ImageEncoding encoding_;
  image_preprocessing::ColorStandard color_standard_;
  std::uint32_t output_width_;
  std::uint32_t output_height_;
};

}  // namespace isaac::os::ops

#endif  // ISAAC_OS_OPERATORS_IMAGE_CONVERSION_YUV_TO_RGB_OP_H
