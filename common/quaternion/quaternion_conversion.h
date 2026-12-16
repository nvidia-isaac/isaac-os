/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_QUATERNION_QUATERNION_CONVERSION_H
#define ISAAC_OS_COMMON_QUATERNION_QUATERNION_CONVERSION_H

#include <geometry_generated.h>

#include <array>
#include <cstdint>

namespace isaac::os {

enum class QuaternionOrder : std::uint8_t { kWxyz, kXyzw };

/// Returns quaternion components in the requested order without normalization or frame conversion.
[[nodiscard]] inline std::array<float, 4> quaternion_to_array(
    const holoscan::schema::Quaternionf& quaternion, QuaternionOrder order) {
  if (order == QuaternionOrder::kXyzw) {
    return {quaternion.x(), quaternion.y(), quaternion.z(), quaternion.w()};
  }
  return {quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z()};
}

}  // namespace isaac::os

#endif  // ISAAC_OS_COMMON_QUATERNION_QUATERNION_CONVERSION_H
