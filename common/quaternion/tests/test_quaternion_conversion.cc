/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>

#include <gtest/gtest.h>

#include "common/quaternion/quaternion_conversion.h"

namespace isaac::os {
namespace {

TEST(QuaternionConversion, ExportsScalarFirstWithoutChangingValues) {
  const holoscan::schema::Quaternionf quaternion{1.25F, -2.5F, 3.75F, -4.0F};
  const std::array<float, 4> expected{-4.0F, 1.25F, -2.5F, 3.75F};
  EXPECT_EQ(quaternion_to_array(quaternion, QuaternionOrder::kWxyz), expected);
}

TEST(QuaternionConversion, ExportsScalarLastWithoutChangingValues) {
  const holoscan::schema::Quaternionf quaternion{1.25F, -2.5F, 3.75F, -4.0F};
  const std::array<float, 4> expected{1.25F, -2.5F, 3.75F, -4.0F};
  EXPECT_EQ(quaternion_to_array(quaternion, QuaternionOrder::kXyzw), expected);
}

}  // namespace
}  // namespace isaac::os
