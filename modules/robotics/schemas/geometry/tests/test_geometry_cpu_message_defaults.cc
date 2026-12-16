/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>

#include "odometry_cpu_generated.h"

namespace isaac::os {
namespace {

TEST(GeometryCpuMessageDefaults, DefaultInitializationZerosCovariances) {
  isaac::OdometryCpuT message;

  EXPECT_TRUE(message.pose_covariance.isZero(0.0));
  EXPECT_TRUE(message.twist_covariance.isZero(0.0));
}

TEST(GeometryCpuMessageDefaults, ValueInitializationZerosCovariances) {
  isaac::OdometryCpuT message{};

  EXPECT_TRUE(message.pose_covariance.isZero(0.0));
  EXPECT_TRUE(message.twist_covariance.isZero(0.0));
}

TEST(GeometryCpuMessageDefaults, SerializesNonzeroCovariances) {
  isaac::OdometryCpuT message{};
  message.pose = std::make_shared<isaac::PoseCpuT>();
  message.twist = std::make_shared<isaac::TwistCpuT>();
  for (int row = 0; row < 6; ++row) {
    for (int col = 0; col < 6; ++col) {
      message.pose_covariance(row, col) = row * 6 + col + 0.25;
      message.twist_covariance(row, col) = -(row * 6 + col + 0.5);
    }
  }

  flatbuffers::FlatBufferBuilder builder;
  isaac::FinishOdometryCpuBuffer(builder, isaac::OdometryCpu::Pack(builder, &message));
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(isaac::VerifyOdometryCpuBuffer(verifier));
  const std::unique_ptr<isaac::OdometryCpuT> unpacked{
      isaac::GetOdometryCpu(builder.GetBufferPointer())->UnPack()};

  ASSERT_NE(unpacked, nullptr);
  EXPECT_TRUE((unpacked->pose_covariance.array() == message.pose_covariance.array()).all());
  EXPECT_TRUE((unpacked->twist_covariance.array() == message.twist_covariance.array()).all());
}

}  // namespace
}  // namespace isaac::os
