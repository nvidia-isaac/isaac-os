/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace isaac::os::testing {

// These transport tests need one accepted message, not a stream of clock catch-up publications.
// Keep the caller's payload until acceptance and retry backpressure on the next clock tick.
// The fixture's observation timeout bounds retries. Every other error remains a test failure.
class EmitOnce {
 public:
  template <typename Emit>
  holoscan::expected<void, holoscan::Error> operator()(Emit&& emit) {
    if (sent_) return {};
    auto result = std::forward<Emit>(emit)();
    if (result) {
      sent_ = true;
    } else if (result.error().code == holoscan::ErrorCode::kBackpressured) {
      return {};
    }
    return result;
  }

 private:
  bool sent_{};
};

}  // namespace isaac::os::testing
