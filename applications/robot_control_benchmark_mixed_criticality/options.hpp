/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Defines command-line configuration shared by the controller and observer.
// Parses and validates network endpoints, CPU placement, scheduling priorities,
// workload selection, run duration and output paths before an experiment starts.

#pragma once

#include <arpa/inet.h>
#include <sched.h>

#include <CLI/CLI.hpp>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace isaac::os::mixed_criticality {
struct Network {
  std::array<uint8_t, 6> controller_mac{}, observer_mac{};
  uint32_t controller_ip{}, observer_ip{};
  uint16_t port = 6000;
};
struct Options {
  Network network;
  bool profile_load = false;
  uint64_t run_id = 1, seconds = 30;
  std::string output, interface, rdma_device, backend = "cpu-ik", scenario = "alone";
  unsigned queue = 0, rdma_port = 1, control_sms = 4, load_sms = 8;
  int control_cpu = 13, target_cpu = 11, load_cpu = 12, housekeeping_cpu = 0;
  int observer_cpu = 8, control_priority = 10, observer_priority = 90;
  std::vector<unsigned> support_cpus{9, 10};
};
inline std::array<uint8_t, 6> mac_address(const std::string& text) {
  std::array<uint8_t, 6> bytes{};
  if (text.size() != 17)
    throw std::invalid_argument("A MAC address must have six hexadecimal bytes.");
  for (size_t i = 0; i < 6; ++i) {
    unsigned value{};
    auto result = std::from_chars(text.data() + i * 3, text.data() + i * 3 + 2, value, 16);
    if (result.ec != std::errc{} || result.ptr != text.data() + i * 3 + 2 ||
        (i < 5 && text[i * 3 + 2] != ':'))
      throw std::invalid_argument("The MAC address is invalid.");
    bytes[i] = static_cast<uint8_t>(value);
  }
  return bytes;
}
inline void parse_options(CLI::App& app, int argc, char** argv, Options& options, bool observer) {
  std::string controller_ip, observer_ip, controller_mac, observer_mac;
  app.add_option("--run-id", options.run_id)->check(CLI::Range(uint64_t{1}, UINT64_MAX));
  app.add_option("--seconds", options.seconds)->check(CLI::Range(5, 86400));
  app.add_option("--output", options.output)->required();
  app.add_option("--controller-ip", controller_ip)->required();
  app.add_option("--observer-ip", observer_ip)->required();
  app.add_option("--controller-mac", controller_mac)->required();
  app.add_option("--observer-mac", observer_mac)->required();
  app.add_option("--udp-port", options.network.port)->check(CLI::Range(1, 65535));
  app.add_option("--housekeeping-cpu", options.housekeeping_cpu)
      ->check(CLI::Range(0, CPU_SETSIZE - 1));
  if (observer) {
    app.add_option("--rdma-device", options.rdma_device)->required();
    app.add_option("--rdma-port", options.rdma_port)->check(CLI::Range(1, 255));
    app.add_option("--observer-cpu", options.observer_cpu)->check(CLI::Range(0, CPU_SETSIZE - 1));
    app.add_option("--observer-priority", options.observer_priority)->check(CLI::Range(1, 98));
  } else {
    app.add_flag("--profile-load", options.profile_load,
                 "Run only the standalone GPU load baseline");
    app.add_option("--interface", options.interface)->required();
    app.add_option("--rx-queue", options.queue);
    app.add_option("--backend", options.backend)->check(CLI::IsMember({"cpu-ik", "gpu-ik"}));
    app.add_option("--scenario", options.scenario)
        ->check(CLI::IsMember({"alone", "shared", "isolated"}));
    app.add_option("--control-sms", options.control_sms)->check(CLI::Range(1, 1024));
    app.add_option("--load-sms", options.load_sms)->check(CLI::Range(1, 1024));
    app.add_option("--control-cpu", options.control_cpu)->check(CLI::Range(0, CPU_SETSIZE - 1));
    app.add_option("--target-cpu", options.target_cpu)->check(CLI::Range(0, CPU_SETSIZE - 1));
    app.add_option("--load-cpu", options.load_cpu)->check(CLI::Range(0, CPU_SETSIZE - 1));
    app.add_option("--control-priority", options.control_priority)->check(CLI::Range(1, 98));
    app.add_option("--support-cpus", options.support_cpus)->delimiter(',');
  }
  app.parse(argc, argv);
  if (inet_pton(AF_INET, controller_ip.c_str(), &options.network.controller_ip) != 1 ||
      inet_pton(AF_INET, observer_ip.c_str(), &options.network.observer_ip) != 1 ||
      options.network.controller_ip == options.network.observer_ip) {
    throw std::invalid_argument("Specify two distinct IPv4 addresses for the test link.");
  }
  options.network.controller_mac = mac_address(controller_mac);
  options.network.observer_mac = mac_address(observer_mac);
  std::filesystem::create_directories(options.output);
}
}  // namespace isaac::os::mixed_criticality
