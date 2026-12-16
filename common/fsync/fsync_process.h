/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_FSYNC_FSYNC_PROCESS_H
#define ISAAC_OS_COMMON_FSYNC_FSYNC_PROCESS_H

#include <sys/types.h>

#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace isaac::os {

/// Keep cameras streaming until frame sync stops.
class FsyncProcess {
 public:
  FsyncProcess(std::vector<std::string> command, std::chrono::milliseconds delay)
      : command_(std::move(command)), delay_(delay) {}

  ~FsyncProcess() { stop(); }

  FsyncProcess(const FsyncProcess&) = delete;
  FsyncProcess& operator=(const FsyncProcess&) = delete;
  FsyncProcess(FsyncProcess&&) = delete;
  FsyncProcess& operator=(FsyncProcess&&) = delete;

  void start();
  /// Throw if the configured child has exited. Call from the thread that owns the process.
  void check_running();
  void stop() noexcept;

 private:
  std::vector<std::string> command_;
  std::chrono::milliseconds delay_;
  pid_t pid_{-1};
};

}  // namespace isaac::os
#endif  // ISAAC_OS_COMMON_FSYNC_FSYNC_PROCESS_H
