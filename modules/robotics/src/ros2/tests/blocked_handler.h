/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <std_srvs/srv/trigger.hpp>
#include <utility>

#include <holoscan/robotics/ros2/service_handler.h>

namespace isaac::os::ros2_bridge {

// Holds a service call inside its handler until the test releases it, so a test can look at what
// else works while a call is in progress without relying on how long the call takes.
class CallGate {
 public:
  // The handler's side: reports that a call arrived, then blocks until release().
  void enter() {
    std::unique_lock lock(mutex_);
    entered_ = true;
    changed_.notify_all();
    changed_.wait(lock, [this] { return released_; });
  }

  // True once a call is blocked in the handler, false if none arrived within `limit`.
  bool wait_until_entered(std::chrono::milliseconds limit) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, limit, [this] { return entered_; });
  }

  // Lets the blocked call, and every later one, through.
  void release() {
    {
      std::lock_guard lock(mutex_);
      released_ = true;
    }
    changed_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool entered_ = false;
  bool released_ = false;
};

// Releases the gate when it goes out of scope. Declare it after the Ros2Bridge, so a test that
// fails early does not leave a call blocked while the bridge's destructor waits for its thread.
class ScopedRelease {
 public:
  explicit ScopedRelease(CallGate& gate) : gate_(gate) {}
  ~ScopedRelease() { gate_.release(); }
  ScopedRelease(const ScopedRelease&) = delete;
  ScopedRelease& operator=(const ScopedRelease&) = delete;

 private:
  CallGate& gate_;
};

// Answers success once the gate lets it.
class BlockedHandler final : public ServiceHandler<std_srvs::srv::Trigger> {
 public:
  explicit BlockedHandler(std::shared_ptr<CallGate> gate) : gate_(std::move(gate)) {}

  Response handle(const Request&) override {
    gate_->enter();
    Response response;
    response.success = true;
    return response;
  }

 private:
  std::shared_ptr<CallGate> gate_;
};

}  // namespace isaac::os::ros2_bridge
