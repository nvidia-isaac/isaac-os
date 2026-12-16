/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "operators/wuji_hands/wuji_hands_params.h"

namespace isaac::os::ops {
namespace {

class InvalidWujiHandsTimeout : public ::testing::TestWithParam<double> {};

TEST_P(InvalidWujiHandsTimeout, RejectsBeforeIntegerConversion) {
  WujiHandsParams params;
  params.state_timeout = GetParam();
  EXPECT_THROW(to_wuji_hands_config(params), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(RejectedDurations, InvalidWujiHandsTimeout,
                         ::testing::Values(0.0, -1.0, 0.0001, 1.0e12, 1.0e300,
                                           std::numeric_limits<double>::infinity(),
                                           std::numeric_limits<double>::quiet_NaN()));

TEST(WujiHandsParams, PreservesMillisecondConversionWithinTheSteadyClockRange) {
  WujiHandsParams params;
  params.state_timeout = 0.001;
  EXPECT_EQ(to_wuji_hands_config(params).state_timeout, std::chrono::milliseconds{1});
  params.state_timeout = 1.234;
  EXPECT_EQ(to_wuji_hands_config(params).state_timeout, std::chrono::milliseconds{1234});

  const auto max_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::duration::max());
  params.state_timeout = std::nextafter(std::chrono::duration<double>(max_timeout).count(), 0.0);
  const auto config = to_wuji_hands_config(params);
  EXPECT_GT(config.state_timeout, std::chrono::milliseconds{1});
  EXPECT_LE(config.state_timeout, max_timeout);
}

class InvalidWujiHandsCurrentLimit : public ::testing::TestWithParam<double> {};

TEST_P(InvalidWujiHandsCurrentLimit, RejectsUnrepresentableOrNonpositiveCurrent) {
  WujiHandsParams params;
  params.effort_limit = GetParam();
  EXPECT_THROW(to_wuji_hands_config(params), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    RejectedCurrentLimits, InvalidWujiHandsCurrentLimit,
    ::testing::Values(0.0, -1.0, 1.0e-300, 1.0e100,
                      std::nextafter(static_cast<double>(std::numeric_limits<float>::max()),
                                     std::numeric_limits<double>::infinity()),
                      std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()));

TEST(WujiHandsParams, PreservesRepresentableCurrentLimits) {
  WujiHandsParams params;
  EXPECT_EQ(to_wuji_hands_config(params).effort_limit, 1.5F);
  for (const float limit :
       {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min(), 0.25F,
        std::numeric_limits<float>::max()}) {
    params.effort_limit = limit;
    EXPECT_EQ(to_wuji_hands_config(params).effort_limit, limit);
  }
}

TEST(WujiHandsParams, CommandTimeoutHasAnIndependentDefaultAndRoundsUp) {
  WujiHandsParams params;
  EXPECT_EQ(to_wuji_hands_config(params).command_timeout, std::chrono::milliseconds{1000});
  params.state_timeout = 2.0;
  EXPECT_EQ(to_wuji_hands_config(params).command_timeout, std::chrono::milliseconds{1000});
  params.command_timeout = 0.0011;
  EXPECT_EQ(to_wuji_hands_config(params).command_timeout, std::chrono::milliseconds{2});
}

TEST(WujiHandsParams, RejectsInvalidCommandTimeoutBeforeConversion) {
  for (const double timeout : {0.0, -1.0, 0.0001, 1.0e100, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
    WujiHandsParams params;
    params.command_timeout = timeout;
    EXPECT_THROW(to_wuji_hands_config(params), std::invalid_argument);
  }
}

}  // namespace
}  // namespace isaac::os::ops
