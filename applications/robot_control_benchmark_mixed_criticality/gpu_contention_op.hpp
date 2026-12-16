/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Declares the benchmark-local periodic GPU contention operator.

#pragma once

#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator.hpp>

#include "controller_state.hpp"

namespace isaac::os::ops {
class GpuContentionOp final : public holoscan::Operator<> {
  Shared& s;
  class Matrix;
  std::unique_ptr<Matrix> matrix;
  uint64_t epoch = 0, last_slot = 0;
  bool warmed = false;
  holoscan::LifecycleStatus begin(holoscan::LifecycleContext& ctx) noexcept;
  holoscan::LifecycleStatus end(holoscan::LifecycleContext&) noexcept;

 public:
  explicit GpuContentionOp(SharedHandle state);
  ~GpuContentionOp() override;
  void setup(holoscan::OperatorSpec& spec) override;
  holoscan::Contract contract() const override;
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext& ctx) override;
};

}  // namespace isaac::os::ops
