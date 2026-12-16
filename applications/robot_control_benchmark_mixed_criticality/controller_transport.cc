/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Implements AF_XDP receive, command submission, and packet completion handling.

#include "controller_transport.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <thread>

#include "common/ethernet_transport/af_xdp_socket.h"

namespace isaac::os::ops {
using namespace isaac::os::mixed_criticality;

Shared::~Shared() {
  // The main thread is on the housekeeping CPU and outlives the run session.
  // Keep the counters alive if startup or stop failed before releasing the socket.
  transport.reset();
}

Transport::Transport(Shared& state, int queue) : s(state) {
  isaac::eth_motor::AfXdpSocket::Config cfg;
  cfg.ifname = s.config.interface;
  cfg.queue = queue;
  cfg.busy_poll_usec = 1;
  cfg.prefer_busy_poll = true;
  cfg.busy_poll_budget = 64;
  cfg.rx_batch = 1;
  cfg.always_tx_kick = true;
  socket = std::make_unique<isaac::eth_motor::AfXdpSocket>(cfg);
  for (uint32_t i = 0; i < 8; ++i) {
    Packet p;
    p.run = s.run;
    frame(p, true, socket->tx_frame(i), s.config.network);
  }
  last_rx = last_kick = s.now();
}

void Transport::record_tx_completion(uint32_t frame, uint64_t now) {
  if (pending[frame] && socket->tx_frame_free(frame)) {
    s.traces[pending[frame]].Q = now;
    pending[frame] = 0;
  }
}

void Transport::progress() {
  socket->tx_reap();
  auto now = s.now();
  auto epoch = s.sensor_epoch.load();
  if (epoch && s.measured_phase == 0 && now >= epoch + 1000000000) {
    getrusage(RUSAGE_SELF, &s.measured_before);
    s.measured_phase = 1;
  }
  if (epoch && s.measured_phase == 1 && now >= epoch + s.total * 1000000) {
    getrusage(RUSAGE_SELF, &s.measured_after);
    s.measured_phase = 2;
  }
  bool force = now > last_rx + 1005000;
  for (uint32_t i = 0; i < 8; ++i) {
    record_tx_completion(i, now);
    if (pending[i] && now > submitted[i] + 20000) force = true;
  }
  socket->force_rx_poll(force && now - last_kick >= 20000);
  if (force && now - last_kick >= 20000) {
    last_kick = now;
    ++s.watchdog;
  }
}

bool Transport::receive(State& selected) {
  progress();
  bool have = false;
  // Bound one activation by the ring capacity; coalesce backlog after stalls.
  for (unsigned i = 0; i < 8192; ++i) {
    int n = socket->rx([&](const uint8_t* data, size_t len) {
      auto I = s.now();
      Packet p;
      if (!parse(data, len, false, s.run, p, s.config.network) || !p.tick || p.tick > s.total ||
          s.traces[p.tick].I) {
        ++s.invalid;
        return;
      }
      last_rx = I;
      ++s.rx;
      auto& t = s.traces[p.tick];
      t.I = I;
      t.sequence = p.sequence;
      if (!s.sensor_epoch.load() && p.tick <= 1000)
        s.sensor_epoch.store(I - (p.tick - 1) * 1000000);
      t.applied_sequence = p.applied;
      t.applied_target = p.target;
      t.applied_parent = p.parent;
      if (have) {
        ++s.replaced;
        if (p.sequence <= selected.packet.sequence) {
          t.status = 3;
          return;
        }
        s.traces[selected.packet.tick].status = 3;
      }
      selected = State{p, I, s.now()};
      t.N = selected.N;
      have = true;
    });
    if (!n) break;
  }
  return have;
}

void Transport::send(const Flow& v) {
  progress();
  int free = -1;
  for (unsigned k = 0; k < 8; ++k) {
    auto i = (bank + k) % 8;
    if (socket->tx_frame_free(i)) {
      free = i;
      break;
    }
  }
  auto& t = s.traces[v.id[0]];
  if (free < 0) {
    ++s.tx_rejected;
    t.status = 2;
    return;
  }
  Packet p;
  p.run = s.run;
  p.tick = v.id[0];
  p.sequence = v.id[1];
  p.target = v.id[2];
  p.parent = v.id[3];
  std::copy_n(v.q, 7, p.q.begin());
  p.sender_ns = s.now();
  encode(p, true, socket->tx_frame(free) + 42);
  auto T = s.now();
  if (socket->tx_post(free, 1, 234) != 1) {
    ++s.tx_rejected;
    t.status = 2;
    return;
  }
  t.T = T;
  t.target = p.target;
  t.parent = p.parent;
  if (p.target && !s.targets[p.target].first_tx) {
    s.targets[p.target].first_tx = T;
    s.targets[p.target].first_tick = p.tick;
  }
  if (p.parent && !s.supervisors[p.parent].first_tx) {
    s.supervisors[p.parent].first_tx = T;
    s.supervisors[p.parent].first_tick = p.tick;
  }
  pending[free] = p.tick;
  submitted[free] = T;
  bank = (free + 1) % 8;
  ++s.tx_count;
}

void Transport::drain_pending_tx() noexcept {
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + milliseconds(50);
  const auto has_pending = [this] {
    return std::ranges::any_of(pending, [](uint64_t tick) { return tick != 0; });
  };
  try {
    while (has_pending()) {
      socket->tx_reap();
      const auto now = s.now();
      for (uint32_t i = 0; i < pending.size(); ++i) {
        record_tx_completion(i, now);
      }
      if (!has_pending()) return;
      if (steady_clock::now() >= deadline) {
        const auto remaining =
            std::ranges::count_if(pending, [](uint64_t tick) { return tick != 0; });
        std::fprintf(stderr,
                     "The AF_XDP shutdown timed out with %td pending transmit completions.\n",
                     remaining);
        return;
      }
      std::this_thread::sleep_for(microseconds(50));
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Unable to drain AF_XDP transmit completions during shutdown (%s).\n",
                 error.what());
  }
}

Transport::~Transport() {
  drain_pending_tx();
  s.reuse = socket->tx_reuse_violations();
  s.kicks = socket->tx_kicks();
}
}  // namespace isaac::os::ops
