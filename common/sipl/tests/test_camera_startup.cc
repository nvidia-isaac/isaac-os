/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "common/fsync/fsync_process.h"
#include "common/sipl/camera_startup.h"

namespace isaac::os {
namespace {

// Record cleanup without allocating while an exception is already unwinding.
class Events {
 public:
  void emplace_back(std::string_view event) noexcept {
    if (count_ < entries_.size()) {
      entries_[count_++] = event;
    } else {
      overflowed_ = true;
    }
  }

  std::vector<std::string_view> values() const {
    EXPECT_FALSE(overflowed_) << "The cleanup event recorder overflowed.";
    return {entries_.begin(), entries_.begin() + count_};
  }

 private:
  std::array<std::string_view, 16> entries_{};
  std::size_t count_{};
  bool overflowed_{};
};

struct CameraService {
  Events events;
  bool fail_start{};
  bool fail_stop{};

  void add_operator_ref() {
    events.emplace_back("camera_start");
    if (fail_start) throw std::runtime_error("camera startup failed");
    events.emplace_back("camera_ready");
  }
  void remove_operator_ref() {
    events.emplace_back("camera_stop");
    if (fail_stop) throw std::runtime_error("camera shutdown failed");
  }
};

class FrameSync {
 public:
  explicit FrameSync(Events& events) : events_(events) { events_.emplace_back("sync_construct"); }
  ~FrameSync() { events_.emplace_back("sync_destroy"); }
  FrameSync(const FrameSync&) = delete;
  FrameSync& operator=(const FrameSync&) = delete;
  void start() { events_.emplace_back("sync_start"); }

 private:
  Events& events_;
};

TEST(CameraStartup, WaitsForCameraReadinessBeforeFrameSyncAndGraph) {
  const auto cameras = std::make_shared<CameraService>();
  const int result = run_with_ready_cameras(
      cameras, [&cameras] { return FrameSync{cameras->events}; },
      [&cameras] {
        cameras->events.emplace_back("graph_run");
        return 17;
      });
  EXPECT_EQ(result, 17);
  EXPECT_EQ(
      cameras->events.values(),
      (std::vector<std::string_view>{"camera_start", "camera_ready", "sync_construct", "sync_start",
                                     "graph_run", "sync_destroy", "camera_stop"}));
}

TEST(CameraStartup, CameraFailurePreventsFrameSyncAndGraph) {
  const auto cameras = std::make_shared<CameraService>();
  cameras->fail_start = true;
  EXPECT_THROW(run_with_ready_cameras(
                   cameras, [&cameras] { return FrameSync{cameras->events}; },
                   [] {
                     ADD_FAILURE() << "The graph must not run after camera startup fails.";
                     return 0;
                   }),
               std::runtime_error);
  EXPECT_EQ(cameras->events.values(), (std::vector<std::string_view>{"camera_start"}));
}

TEST(CameraStartup, MissingFrameSyncExecutableStopsStartupAndReleasesCamera) {
  const auto cameras = std::make_shared<CameraService>();
  bool ran = false;
  try {
    run_with_ready_cameras(
        cameras, [] { return FsyncProcess{{"/proc/self/fd/-1"}, std::chrono::milliseconds{0}}; },
        [&ran] {
          ran = true;
          return 0;
        });
    ADD_FAILURE() << "A failed frame-sync exec must stop startup";
  } catch (const std::system_error& error) {
    EXPECT_EQ(error.code(), std::errc::no_such_file_or_directory);
  }
  EXPECT_FALSE(ran);
  EXPECT_EQ(cameras->events.values(),
            (std::vector<std::string_view>{"camera_start", "camera_ready", "camera_stop"}));
}

TEST(CameraStartup, ExecutedFrameSyncAllowsGraphToRun) {
  const auto cameras = std::make_shared<CameraService>();
  EXPECT_EQ(
      run_with_ready_cameras(
          cameras, [] { return FsyncProcess{{"/bin/sleep", "60"}, std::chrono::milliseconds{0}}; },
          [&cameras] {
            cameras->events.emplace_back("graph_run");
            return 17;
          }),
      17);
  EXPECT_EQ(cameras->events.values(), (std::vector<std::string_view>{"camera_start", "camera_ready",
                                                                     "graph_run", "camera_stop"}));
}

TEST(CameraStartup, GraphFailureStillStopsFrameSyncAndCamera) {
  const auto cameras = std::make_shared<CameraService>();
  EXPECT_THROW(run_with_ready_cameras(
                   cameras, [&cameras] { return FrameSync{cameras->events}; },
                   [&cameras]() -> int {
                     cameras->events.emplace_back("graph_run");
                     throw std::runtime_error("graph failed");
                   }),
               std::runtime_error);
  EXPECT_EQ(
      cameras->events.values(),
      (std::vector<std::string_view>{"camera_start", "camera_ready", "sync_construct", "sync_start",
                                     "graph_run", "sync_destroy", "camera_stop"}));
}

TEST(CameraStartup, CameraCleanupFailureAfterSuccessIsReportedOnce) {
  const auto cameras = std::make_shared<CameraService>();
  cameras->fail_stop = true;
  EXPECT_THROW(run_with_ready_cameras(
                   cameras, [&cameras] { return FrameSync{cameras->events}; }, [] { return 0; }),
               std::runtime_error);
  EXPECT_EQ(cameras->events.values(),
            (std::vector<std::string_view>{"camera_start", "camera_ready", "sync_construct",
                                           "sync_start", "sync_destroy", "camera_stop"}));
}

TEST(CameraStartup, CameraCleanupFailurePreservesGraphExceptionDuringUnwinding) {
  const auto cameras = std::make_shared<CameraService>();
  cameras->fail_stop = true;
  EXPECT_THROW(run_with_ready_cameras(
                   cameras, [&cameras] { return FrameSync{cameras->events}; },
                   []() -> int { throw std::logic_error("graph failed"); }),
               std::logic_error);
  EXPECT_EQ(cameras->events.values().back(), "camera_stop");
}

}  // namespace
}  // namespace isaac::os
