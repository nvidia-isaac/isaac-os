/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Declares AF_XDP I/O and transmit buffer ownership for the controller.

#pragma once

#include "controller_state.hpp"

namespace isaac::eth_motor {
class AfXdpSocket;
}

namespace isaac::os::ops {
class Transport {
  Shared& s;
  std::unique_ptr<isaac::eth_motor::AfXdpSocket> socket;
  uint64_t last_rx = 0, last_kick = 0;
  uint32_t bank = 0;
  std::array<uint64_t, 8> pending{}, submitted{};

  void record_tx_completion(uint32_t frame, uint64_t now);
  void drain_pending_tx() noexcept;

 public:
  Transport(Shared& state, int queue);
  void progress();
  bool receive(State& selected);
  void send(const Flow& v);
  ~Transport();
};

}  // namespace isaac::os::ops
