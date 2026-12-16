/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Writes controller timing traces, counters and workload metadata after execution.

#include "controller_state.hpp"

namespace isaac::os::ops {
using namespace isaac::os::mixed_criticality;
void save(Shared& s, const rusage& before, const rusage& after) {
  auto meta = artifact(s.directory + "/phase-and-workload.json");
  meta.precision(17);
  auto epoch = s.sensor_epoch.load();
  const char* phase_method =
      s.config.profile_load ? "controller clock after GPU stream warmup"
                            : "first warmup STATE I minus (tick-1)*1ms; fixed projected AGX window";
  const char* phase_caveat =
      s.config.profile_load ? "standalone workload uses the controller clock"
                            : "anchor includes ingress delay; no cross-host timestamp subtraction";
  meta << "{\"measurement_start_ns\":" << epoch + 1000000000
       << ",\"measurement_end_ns\":" << epoch + s.total * 1000000 << ",\"anchor_ns\":" << epoch
       << ",\"phase_method\":\"" << phase_method << "\",\"phase_caveat\":\"" << phase_caveat
       << "\",\"load_profile\":\"mr719-bf16-4096-k30\",\"matrix_stream\":\"owned "
          "nonblocking fallback; borrowed runtime stream for isolated\",\"input_a_fnv1a64\":\""
       << s.hash_a << "\",\"input_b_fnv1a64\":\"" << s.hash_b << "\",\"matrix_expected\":[";
  for (size_t i = 0; i < 8; ++i) {
    if (i) meta << ',';
    meta << s.matrix_expected[i];
  }
  meta << "]}\n";
  meta.flush();
  auto trace = artifact(s.directory + "/controller.csv");
  trace << "tick,sequence,I,N,B,M,K,L,S,C,T,Q,target,parent,status,target_published,supervisor_"
           "published,applied_sequence,applied_target,applied_parent\n";
  for (uint64_t i = 1; i <= s.total; ++i) {
    auto& t = s.traces[i];
    trace << i << ',' << t.sequence << ',' << t.I << ',' << t.N << ',' << t.B << ',' << t.M << ','
          << t.K << ',' << t.L << ',' << t.S << ',' << t.C << ',' << t.T << ',' << t.Q << ','
          << t.target << ',' << t.parent << ',' << t.status << ',' << t.target_published << ','
          << t.supervisor_published << ',' << t.applied_sequence << ',' << t.applied_target << ','
          << t.applied_parent << '\n';
  }
  trace.flush();
  auto jobs = [&](const char* name, const std::vector<Job>& rows, uint64_t count) {
    auto f = artifact(s.directory + "/" + name + ".csv");
    f << "version,scheduled,start,end,published,first_tx,first_tick,parent,skipped,gpu_complete,"
         "state,deviation\n";
    for (uint64_t i = 1; i <= count; ++i) {
      auto& j = rows[i];
      f << i << ',' << j.scheduled << ',' << j.start << ',' << j.end << ',' << j.published << ','
        << j.first_tx << ',' << j.first_tick << ',' << j.parent << ',' << j.skipped << ','
        << j.gpu_complete << ',' << j.state << ',' << j.deviation << '\n';
    }
    f.flush();
  };
  jobs("target", s.targets, s.s1_count);
  jobs("load", s.supervisors, s.s2_count);
  auto counts = artifact(s.directory + "/controller-counters.txt");
  counts << "rx=" << s.rx << " invalid=" << s.invalid << " replaced=" << s.replaced
         << " mailbox_rejected=" << s.mailbox_rejected << " tx_rejected=" << s.tx_rejected
         << " stage_drops=" << s.stage_drops << " tx=" << s.tx_count
         << " tx_reuse_violations=" << s.reuse << " tx_kicks=" << s.kicks
         << " progress_requests=" << s.watchdog << '\n';
  counts << "safety_non_finite=" << s.safety.non_finite << " range_clamps=" << s.safety.range_clamps
         << " step_clamps=" << s.safety.step_clamps << " recovery_steps=" << s.safety.recovery_steps
         << '\n';
  save_faults(counts, before, after);
  counts << "measured_fault_window_complete=" << (s.measured_phase == 2)
         << " measured_minor_faults="
         << (s.measured_phase == 2 ? s.measured_after.ru_minflt - s.measured_before.ru_minflt : 0)
         << " measured_major_faults="
         << (s.measured_phase == 2 ? s.measured_after.ru_majflt - s.measured_before.ru_majflt : 0)
         << '\n';
  counts.flush();
}
}  // namespace isaac::os::ops
