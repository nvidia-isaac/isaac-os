/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>

#include "camera_info_cpu_generated.h"

namespace isaac::os {
namespace {

TEST(CameraInfoCpuMessageDefaults, DefaultInitializationZerosProjection) {
  isaac::CameraInfoCpuT message;

  EXPECT_TRUE(message.p.isZero(0.0));
}

TEST(CameraInfoCpuMessageDefaults, ValueInitializationZerosProjection) {
  isaac::CameraInfoCpuT message{};

  EXPECT_TRUE(message.p.isZero(0.0));
}

TEST(CameraInfoCpuMessageDefaults, SerializesNonzeroProjection) {
  isaac::CameraInfoCpuT message{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 4; ++col) {
      message.p(row, col) = row * 4 + col + 0.25;
    }
  }

  flatbuffers::FlatBufferBuilder builder;
  isaac::FinishCameraInfoCpuBuffer(builder, isaac::CameraInfoCpu::Pack(builder, &message));
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(isaac::VerifyCameraInfoCpuBuffer(verifier));
  const std::unique_ptr<isaac::CameraInfoCpuT> unpacked{
      isaac::GetCameraInfoCpu(builder.GetBufferPointer())->UnPack()};

  ASSERT_NE(unpacked, nullptr);
  EXPECT_TRUE((unpacked->p.array() == message.p.array()).all());
}

}  // namespace
}  // namespace isaac::os
