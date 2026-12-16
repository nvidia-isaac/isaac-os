/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Defines the controller messages, shared run state and trace records.

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/channel/pod_type.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "common/robot_control_benchmark/joint_safety.hpp"
#include "common/robot_control_benchmark/trajectory.hpp"
#include "runtime.hpp"

namespace isaac::os::ops {
// Padding-free message reused by the four serial controller operators.
struct Flow {
  uint64_t id[12]{};
  double q[7]{}, measured[7]{}, pose[6]{};
};
static_assert(sizeof(Flow) == 256);
struct Target {
  uint64_t version = 0, parent = 0, published = 0, scheduled = 0, state = 0;
  isaac::os::benchmark::Pose6 pose{};
};
struct Supervisor {
  uint64_t version = 0, published = 0, scheduled = 0;
  isaac::os::benchmark::TrajectoryParams params{};
};
struct Job {
  uint64_t scheduled = 0, start = 0, end = 0, published = 0, first_tx = 0, first_tick = 0,
           parent = 0, skipped = 0, gpu_complete = 0, state = 0;
  double deviation = 0;
};
struct State {
  mixed_criticality::Packet packet;
  uint64_t I = 0, N = 0;
};
class Transport;
struct Trace {
  uint64_t sequence = 0, I = 0, N = 0, B = 0, M = 0, K = 0, L = 0, S = 0, C = 0, T = 0, Q = 0,
           target = 0, parent = 0, status = 0, target_published = 0, supervisor_published = 0,
           applied_sequence = 0, applied_target = 0, applied_parent = 0;
};
struct Shared {
  const mixed_criticality::Options& config;
  uint64_t run, total;
  std::string directory, scenario, backend;
  std::shared_ptr<holoscan::RealtimeClock> clock = std::make_shared<holoscan::RealtimeClock>();
  mixed_criticality::Latest<State> joints;
  mixed_criticality::Latest<Target> target;
  mixed_criticality::Latest<Supervisor> supervisor;
  std::shared_ptr<Transport> transport;
  bool control_active = false;
  std::vector<Trace> traces;
  std::vector<Job> targets, supervisors;
  std::atomic<bool> ready = false, motion_ready = false, load_ready = false, failed = false;
  std::atomic<uint64_t> rx = 0, invalid = 0, replaced = 0, mailbox_rejected = 0, tx_rejected = 0,
                        stage_drops = 0;
  std::atomic<uint64_t> sensor_epoch = 0;
  rusage measured_before{}, measured_after{};
  int measured_phase = 0;
  std::string hash_a, hash_b;
  std::array<double, 8> matrix_expected{};
  uint64_t s1_count = 0, s2_count = 0, tx_count = 0, reuse = 0, kicks = 0, watchdog = 0;
  isaac::os::benchmark::SafetyResult safety{};
  Shared(const mixed_criticality::Options& cfg, uint64_t r, uint64_t n, std::string path,
         std::string s, std::string b)
      : config(cfg),
        run(r),
        total(n),
        directory(std::move(path)),
        scenario(std::move(s)),
        backend(std::move(b)),
        traces(n + 1),
        targets(n / 7 + 2048),
        supervisors(n / 70 + 256) {}
  ~Shared();
  uint64_t now() { return clock->timestamp(); }
};
// Explicit non-owning, graph construction capture; graph replay retains this handle.
struct SharedHandle {
  Shared* pointer;
  Shared& get() const { return *pointer; }
};
void save(Shared& state, const rusage& before, const rusage& after);
}  // namespace isaac::os::ops
namespace holoscan {
template <>
struct ChannelTypeIdentity<isaac::os::ops::Flow> {
  static constexpr std::string_view name = "mixed_criticality.Flow";
  static constexpr uint32_t version = 1;
};
template <>
struct ChannelPodLayout<isaac::os::ops::Flow> {
  using Payload = isaac::os::ops::Flow;
  static constexpr auto fields =
      pod_fields(pod_field("id", &Payload::id, offsetof(Payload, id)),
                 pod_field("q", &Payload::q, offsetof(Payload, q)),
                 pod_field("measured", &Payload::measured, offsetof(Payload, measured)),
                 pod_field("pose", &Payload::pose, offsetof(Payload, pose)));
};
}  // namespace holoscan
