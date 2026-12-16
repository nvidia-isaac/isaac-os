/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <stdexcept>
#include <system_error>

#include <gtest/gtest.h>

#include "common/fsync/fsync_process.h"

namespace isaac::os {
namespace {

// This test executable starts only the frame-sync child.
void expect_no_children() {
  EXPECT_EQ(waitpid(-1, nullptr, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

TEST(Fsync, RepeatedFrameSyncStartPreservesTheTrackedChildAndCleanup) {
  {
    // Pause the child so waitpid can identify it before it continues into sleep.
    FsyncProcess frame_sync{{"/bin/sh", "-c", "kill -STOP $$; exec /bin/sleep 60"},
                            std::chrono::milliseconds{0}};
    frame_sync.start();
    int status = 0;
    const pid_t child = waitpid(-1, &status, WUNTRACED);
    ASSERT_GT(child, 0);
    ASSERT_TRUE(WIFSTOPPED(status));
    EXPECT_EQ(getpgid(child), child);
    EXPECT_NE(getpgid(child), getpgrp());
    ASSERT_EQ(kill(child, SIGCONT), 0);

    try {
      frame_sync.start();
      ADD_FAILURE() << "Starting frame sync twice must preserve its original child.";
    } catch (const std::system_error& error) {
      EXPECT_EQ(error.code(), std::error_code(EALREADY, std::generic_category()));
    }
    EXPECT_EQ(waitpid(child, nullptr, WNOHANG), 0);
  }
  expect_no_children();
}

TEST(Fsync, MissingExecutableFailsBeforeTheGraphCanStart) {
  FsyncProcess frame_sync{{"/proc/self/fd/-1"}, std::chrono::milliseconds{0}};
  try {
    frame_sync.start();
    FAIL() << "Expected the frame-sync executable to be missing.";
  } catch (const std::system_error& error) {
    EXPECT_EQ(error.code(), std::errc::no_such_file_or_directory);
  }
  expect_no_children();
}

TEST(Fsync, EvenSuccessfulExitFaultsAndReapsTheChild) {
  FsyncProcess frame_sync{{"/bin/true"}, std::chrono::milliseconds{0}};
  frame_sync.start();
  siginfo_t info{};
  ASSERT_EQ(waitid(P_ALL, 0, &info, WEXITED | WNOWAIT), 0);
  EXPECT_THROW(frame_sync.check_running(), std::runtime_error);
  expect_no_children();
}

TEST(Fsync, ExternalFrameSyncNeedsNoChild) {
  FsyncProcess frame_sync{{}, std::chrono::milliseconds{0}};
  frame_sync.start();
  EXPECT_NO_THROW(frame_sync.check_running());
}

TEST(Fsync, ExplicitStopReapsTheChildAndIsSafeToRepeat) {
  FsyncProcess frame_sync{{"/bin/sleep", "60"}, std::chrono::milliseconds{0}};
  frame_sync.start();
  EXPECT_NO_THROW(frame_sync.check_running());
  ASSERT_EQ(waitpid(-1, nullptr, WNOHANG), 0);
  frame_sync.stop();
  expect_no_children();
  frame_sync.stop();
  expect_no_children();
}

}  // namespace
}  // namespace isaac::os
