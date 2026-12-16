/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tracks sensor ticks and matches returned actuator commands on the observer.
// Records the first valid reply and its hardware timestamp, counts duplicate and
// reordered replies, and applies only newer commands to the emulated joint state.

#pragma once
#include <vector>

#include "wire.hpp"
namespace isaac::os::mixed_criticality {
struct TickRecord {
  uint64_t sequence = 0, scheduled = 0, sent_at = 0, htx = 0, hrx = 0, target = 0, parent = 0;
  bool sent = false, returned = false, applied = false;
};
class ReplyState {
  std::vector<TickRecord>& ledger_;
  Packet& plant_;
  uint64_t largest_ = 0, applied_ = 0;

 public:
  uint64_t duplicates = 0, reordered = 0, invalid = 0;
  ReplyState(std::vector<TickRecord>& ledger, Packet& plant) : ledger_(ledger), plant_(plant) {}
  bool receive(const Packet& x, uint64_t timestamp) {
    if (!x.tick || x.tick >= ledger_.size() || !ledger_[x.tick].sent ||
        x.sequence != ledger_[x.tick].sequence) {
      ++invalid;
      return false;
    }
    auto& t = ledger_[x.tick];
    if (t.returned) {
      ++duplicates;
      return false;
    }
    t.returned = true;
    t.hrx = timestamp;
    t.target = x.target;
    t.parent = x.parent;
    if (x.tick < largest_) ++reordered;
    largest_ = std::max(largest_, x.tick);
    if (x.sequence > applied_) {
      plant_.q = x.q;
      plant_.target = x.target;
      plant_.parent = x.parent;
      plant_.applied = applied_ = x.sequence;
      plant_.flags = 1;
      t.applied = true;
    }
    return true;
  }
};
}  // namespace isaac::os::mixed_criticality
