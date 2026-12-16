/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <stop_token>

namespace isaac::os::ros2_bridge::detail {

// Waits for a sample until `deadline`, but only 1 ms at a time until a publisher is connected: a
// producer's first emit can be refused while the subscriber is still connecting, and waking
// refreshes that connection. A kTimeout before `deadline` therefore means "not yet", so callers
// loop. Shared by the egress relay and the service response wait.
template <typename SubscriberT>
auto WaitForSampleConnecting(SubscriberT& subscriber,
                             std::chrono::steady_clock::time_point deadline,
                             std::stop_token stop_token) {
  const auto wake =
      subscriber.has_publishers()
          ? deadline
          : std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
  return subscriber.wait_for_sample(wake, stop_token);
}

}  // namespace isaac::os::ros2_bridge::detail
