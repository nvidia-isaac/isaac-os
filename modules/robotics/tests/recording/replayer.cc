/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <holoscan/robotics/recording/mcap_replayer/mcap_file.h>
#include <holoscan/robotics/recording/mcap_replayer/pacing.h>

static_assert(__cplusplus >= 202002L, "Installed targets must propagate C++20");

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::exists(argv[1])) {
    std::cerr << "Pass a nonexistent recording path for the replay consumer test.\n";
    return 1;
  }
  // Call compiled entry points using only the installed replay target. The reader
  // must resolve its private MCAP symbols without a downstream static archive.
  isaac::os::mcap_replayer::PacingClock clock(2.0);
  const std::chrono::steady_clock::time_point origin{};
  clock.rebase(1000, origin);
  if (clock.target_for(3000) != origin + std::chrono::nanoseconds(1000)) {
    std::cerr << "The installed replay library returned an unexpected playback time.\n";
    return 1;
  }
  try {
    auto file = isaac::os::mcap_replayer::McapFile::open(argv[1]);
  } catch (const std::runtime_error&) {
    return 0;
  }
  std::cerr << "The installed replay library accepted a missing recording.\n";
  return 1;
}
