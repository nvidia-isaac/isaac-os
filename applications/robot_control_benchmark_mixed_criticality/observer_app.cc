/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs the external emulated sensor/actuator used to observe the controller.
// Sends sensor states at 1 kHz independently of replies, matches commands by tick
// ID and uses NIC hardware timestamps to measure the round trip. Applies returned
// joint positions to later states and saves raw events and delivery counters.

#include <csignal>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

#include "common/ethernet_transport/raw_packet_qp.h"
#include "common/robot_control_benchmark/arm_kinematics.hpp"
#include "mixed_benchmark_build_info.hpp"
#include "observer_logic.hpp"
#include "runtime.hpp"
using namespace isaac::os::mixed_criticality;
namespace {
void set_send_handlers(isaac::eth_motor::RawPacketQp& qp, std::vector<TickRecord>& ledger,
                       uint64_t total, uint64_t& cq_failed) {
  qp.set_send_handler([&ledger, total](uint64_t id, uint64_t ts) {
    if (id && id <= total) ledger[id].htx = ts;
  });
  qp.set_send_error_handler([&ledger, &cq_failed, total](uint64_t id) {
    ++cq_failed;
    if (id && id <= total) {
      ledger[id].sent = false;
      ledger[id].htx = 0;
    }
  });
}

auto make_reply_receiver(ReplyState& replies, const Network& network, uint64_t run) {
  return [&replies, &network, run](const uint8_t* data, size_t n, uint64_t ts) {
    Packet x;
    if (!parse(data, n, true, run, x, network)) {
      ++replies.invalid;
      return;
    }
    replies.receive(x, ts);
  };
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
    std::cout << "endpoint=observer\n" << mixed_benchmark_build_info;
    return 0;
  }
  try {
    CLI::App cli{"External sensor/actuator observer"};
    Options config;
    try {
      parse_options(cli, argc, argv, config, true);
    } catch (const CLI::ParseError& e) {
      return cli.exit(e);
    }
    const uint64_t run = config.run_id, count = config.seconds * 1000, warmup = 1000,
                   total = count + warmup;
    const std::string out = config.output;
    std::vector<TickRecord> ledger(total + 1);
    install_stop_handlers();
    place(config.housekeeping_cpu);
    isaac::eth_motor::RawPacketQp::Config cfg;
    cfg.dev_name = config.rdma_device;
    cfg.ib_port = config.rdma_port;
    cfg.local_ip = config.network.observer_ip;
    cfg.local_udp_port = config.network.port;
    std::memcpy(cfg.local_mac, config.network.observer_mac.data(), 6);
    cfg.frame_capacity = 256;
    isaac::eth_motor::RawPacketQp qp(cfg);
    Packet state;
    state.run = run;
    state.q = isaac::os::benchmark::ArmModel::home();
    uint64_t sequence = 0, missed = 0, failed = 0, cq_failed = 0;
    ReplyState replies(ledger, state);
    qp.prepare_single_send();
    set_send_handlers(qp, ledger, total, cq_failed);
    auto receive = make_reply_receiver(replies, config.network, run);
    auto metadata = artifact(out + "/nic-clock.json");
    metadata.precision(17);
    metadata << "{\"ns_per_tick\":" << qp.ns_per_tick()
             << ",\"timestamp_mask\":" << qp.timestamp_mask()
             << ",\"inline_granted_bytes\":" << qp.inline_cap() << "}\n";
    metadata.flush();
    metadata.close();
    lock_memory();
    place(config.observer_cpu, config.observer_priority, "observer_io");
    std::cout << "The observer is ready.\n" << std::flush;
    rusage before{}, after{}, measured_before{}, measured_after{};
    getrusage(RUSAGE_SELF, &before);
    // Explicit start gate lets the launcher verify placement before even warmup traffic.
    while (access((out + "/start-observer").c_str(), F_OK) != 0 && !stop_requested())
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const uint64_t epoch = mono_ns() + 100000000;
    uint64_t id = 1;
    uint8_t data[256];
    frame(state, false, data, config.network);
    bool measurement_started = false;
    while (id <= total && !stop_requested()) {
      qp.poll_send();
      qp.poll_recv(receive);
      auto now = mono_ns();
      auto scheduled = epoch + (id - 1) * 1000000;
      if (now < scheduled) continue;
      if (id > warmup && !measurement_started) {
        getrusage(RUSAGE_SELF, &measured_before);
        measurement_started = true;
      }
      // No catch-up burst: unsent slots are explicit and IDs still follow the absolute schedule.
      if (now >= scheduled + 1000000) {
        ++missed;
        ledger[id].scheduled = scheduled;
        ++id;
        continue;
      }
      state.tick = id;
      state.sequence = sequence + 1;
      state.sender_ns = now;
      auto& t = ledger[id];
      t.scheduled = scheduled;
      t.sent_at = now;
      t.sequence = state.sequence;
      encode(state, false, data + 42);
      if (qp.post_send(data, 178, id)) {
        t.sent = true;
        ++sequence;
      } else
        ++failed;
      ++id;
    }
    getrusage(RUSAGE_SELF, &measured_after);
    const uint64_t deadline = mono_ns() + 50000000;
    while (mono_ns() < deadline && !stop_requested()) {
      qp.poll_send();
      qp.poll_recv(receive);
    }
    getrusage(RUSAGE_SELF, &after);
    place(config.housekeeping_cpu);
    auto csv = artifact(out + "/observer.csv");
    csv << "tick,measured,sequence,scheduled_ns,sent_ns,sent,returned,applied,htx_ticks,hrx_ticks,"
           "rtt_ns,target,parent\n";
    for (uint64_t i = 1; i <= total; ++i) {
      auto& t = ledger[i];
      csv << i << ',' << (i > warmup) << ',' << t.sequence << ',' << t.scheduled << ',' << t.sent_at
          << ',' << t.sent << ',' << t.returned << ',' << t.applied << ',' << t.htx << ',' << t.hrx
          << ',';
      if (t.htx && t.hrx) csv << qp.hw_delta_ns(t.htx, t.hrx);
      csv << ',' << t.target << ',' << t.parent << '\n';
    }
    csv.flush();
    auto counters = artifact(out + "/observer-counters.txt");
    counters << "duplicates=" << replies.duplicates << " reordered=" << replies.reordered
             << " invalid=" << replies.invalid << " missed_slots=" << missed
             << " failed_sends=" << failed << " tx_completion_errors=" << cq_failed
             << " pending_tx_completions=" << qp.pending_send_completions()
             << " interrupted=" << stop_requested() << '\n';
    save_faults(counters, before, after);
    counters << "measured_minor_faults=" << measured_after.ru_minflt - measured_before.ru_minflt
             << " measured_major_faults=" << measured_after.ru_majflt - measured_before.ru_majflt
             << '\n';
    counters.flush();
    std::cout << "The observer finished collecting benchmark records.\n";
    return stop_requested() ? 2 : 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
