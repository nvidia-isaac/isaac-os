/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Implements packet transport for one NIC queue using AF_XDP.
// Sets up the socket and packet memory, manages receive/transmit buffers and
// completion rings, and checks whether the requested zero-copy mode is active.
// The caller owns packet contents and controls when to poll or submit packets.

#include "af_xdp_socket.h"

#include <linux/if_link.h>
#include <linux/if_xdp.h>
#include <sys/mman.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

// Newer busy-poll sockopts may be absent from older <sys/socket.h> headers.
#ifndef SO_PREFER_BUSY_POLL
#define SO_PREFER_BUSY_POLL 69
#endif
#ifndef SO_BUSY_POLL_BUDGET
#define SO_BUSY_POLL_BUDGET 70
#endif

namespace isaac::eth_motor {

void AfXdpSocket::die(const char* what, int err) const {
  throw std::runtime_error(std::string(what) + " failed on " + cfg_.ifname + " queue " +
                           std::to_string(cfg_.queue) + " (" + std::strerror(err) + ").");
}

AfXdpSocket::AfXdpSocket(const Config& cfg) : cfg_(cfg) {
  try {
    initialize();
  } catch (...) {
    cleanup();
    throw;
  }
}

void AfXdpSocket::initialize() {
  // ---- UMEM: one region carved into frames; ring_size RX frames followed by ----
  // a TX pool of tx_frames.
  const uint32_t num_frames = cfg_.ring_size + cfg_.tx_frames;
  umem_bytes_ = static_cast<size_t>(num_frames) * cfg_.frame_size;
  umem_area_ =
      mmap(nullptr, umem_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (umem_area_ == MAP_FAILED) {
    umem_area_ = nullptr;
    die("Mapping the packet buffers", errno);
  }

  xsk_umem_config ucfg;
  std::memset(&ucfg, 0, sizeof(ucfg));
  ucfg.fill_size = cfg_.ring_size;
  ucfg.comp_size = cfg_.ring_size;
  ucfg.frame_size = cfg_.frame_size;
  ucfg.frame_headroom = 0;
  ucfg.flags = 0;
  int ret = xsk_umem__create(&umem_, umem_area_, umem_bytes_, &ch_.fq, &ch_.cq, &ucfg);
  if (ret) {
    die("Registering the packet buffers", ret < 0 ? -ret : errno);
  }

  // Seed the fill ring with the RX frames BEFORE the bind: the driver primes its
  // HW RX ring from the fill ring at bind time, so an empty fill ring leaves the
  // first ring-full of RX descriptors unarmed and silently drops that many
  // packets. ch_.fq was allocated by xsk_umem__create, so we can fill it now.
  {
    uint32_t idx = 0;
    uint32_t reserved = xsk_ring_prod__reserve(&ch_.fq, cfg_.ring_size, &idx);
    if (reserved != cfg_.ring_size) {
      die("Reserving receive buffer slots", ENOSPC);
    }
    for (uint32_t f = 0; f < cfg_.ring_size; ++f) {
      *xsk_ring_prod__fill_addr(&ch_.fq, idx + f) = static_cast<uint64_t>(f) * cfg_.frame_size;
    }
    xsk_ring_prod__submit(&ch_.fq, cfg_.ring_size);
  }

  xsk_socket_config scfg;
  std::memset(&scfg, 0, sizeof(scfg));
  scfg.rx_size = cfg_.ring_size;
  scfg.tx_size = cfg_.ring_size;
  scfg.libxdp_flags = 0;  // let libxdp load its default redirect program
  scfg.xdp_flags = cfg_.skb_mode ? XDP_FLAGS_SKB_MODE : XDP_FLAGS_DRV_MODE;
  scfg.bind_flags = XDP_USE_NEED_WAKEUP;
  // Generic (SKB) XDP cannot zero-copy; force copy mode there.
  const bool use_zerocopy = cfg_.zerocopy && !cfg_.skb_mode;
  scfg.bind_flags |= use_zerocopy ? XDP_ZEROCOPY : XDP_COPY;

  ret =
      xsk_socket__create(&ch_.xsk, cfg_.ifname.c_str(), cfg_.queue, umem_, &ch_.rx, &ch_.tx, &scfg);
  if (ret) {
    die("Opening the AF_XDP socket (requires CAP_NET_ADMIN and CAP_BPF)", ret < 0 ? -ret : errno);
  }
  ch_.fd = xsk_socket__fd(ch_.xsk);
  xdp_options options{};
  socklen_t options_len = sizeof(options);
  if (getsockopt(ch_.fd, SOL_XDP, XDP_OPTIONS, &options, &options_len)) {
    die("Reading AF_XDP socket options", errno);
  }
  const bool zero_copy = options.flags & XDP_OPTIONS_ZEROCOPY;
  std::printf("AF_XDP zero-copy is %s on %s queue %u (socket flags 0x%x).\n",
              zero_copy ? "enabled" : "disabled", cfg_.ifname.c_str(), cfg_.queue, options.flags);
  if (use_zerocopy && !zero_copy) {
    die("Verifying native zero-copy mode", EOPNOTSUPP);
  }
  // Pool attachment restarts MGBE; settle before starting timed traffic.
  std::this_thread::sleep_for(std::chrono::seconds(1));

  configure_busy_poll();

  tx_owners_.resize(cfg_.tx_frames, 0);
  fill_stash_.reserve(cfg_.ring_size);

  // The TX pool (the frames after the RX region) is addressed directly by index
  // via tx_frame()/tx_post(); no free-list is needed.
}

void AfXdpSocket::configure_busy_poll() {
  if (cfg_.busy_poll_usec == 0) return;

  // Optional busy-poll: make the recvfrom() wakeup in rx() run the NAPI poll
  // inline (low, deterministic latency) instead of waiting on an IRQ. Pairs with
  // the netdev napi_defer_hard_irqs / gro_flush_timeout knobs.
  const int one = cfg_.prefer_busy_poll ? 1 : 0;
  const int usec = static_cast<int>(cfg_.busy_poll_usec);
  const int budget = static_cast<int>(cfg_.busy_poll_budget);
  if (setsockopt(ch_.fd, SOL_SOCKET, SO_PREFER_BUSY_POLL, &one, sizeof(one)) ||
      setsockopt(ch_.fd, SOL_SOCKET, SO_BUSY_POLL, &usec, sizeof(usec)) ||
      setsockopt(ch_.fd, SOL_SOCKET, SO_BUSY_POLL_BUDGET, &budget, sizeof(budget))) {
    die("Configuring socket busy polling", errno);
  }

  int prefer_readback = -1, usec_readback = -1;
  socklen_t option_len = sizeof(int);
  if (getsockopt(ch_.fd, SOL_SOCKET, SO_PREFER_BUSY_POLL, &prefer_readback, &option_len))
    die("Reading the socket busy-poll preference", errno);
  option_len = sizeof(int);
  if (getsockopt(ch_.fd, SOL_SOCKET, SO_BUSY_POLL, &usec_readback, &option_len))
    die("Reading the socket busy-poll timeout", errno);
  int budget_readback = -1;
  option_len = sizeof(int);
  const int budget_result =
      getsockopt(ch_.fd, SOL_SOCKET, SO_BUSY_POLL_BUDGET, &budget_readback, &option_len);
  if (budget_result && errno != ENOPROTOOPT) die("Reading the socket busy-poll budget", errno);
  if (prefer_readback != int(cfg_.prefer_busy_poll) || usec_readback != int(cfg_.busy_poll_usec) ||
      (!budget_result && budget_readback != int(cfg_.busy_poll_budget)))
    die("Verifying the configured socket busy-poll settings", EINVAL);
  std::printf("On %s queue %u, busy polling is %s with a %d microsecond timeout.\n",
              cfg_.ifname.c_str(), cfg_.queue, prefer_readback ? "preferred" : "not preferred",
              usec_readback);
  if (budget_result) {
    std::printf(
        "The kernel does not report the busy-poll budget on %s queue %u. "
        "The configured budget is %u packets.\n",
        cfg_.ifname.c_str(), cfg_.queue, cfg_.busy_poll_budget);
  } else {
    std::printf("On %s queue %u, the busy-poll budget is %d packets.\n", cfg_.ifname.c_str(),
                cfg_.queue, budget_readback);
  }
}

AfXdpSocket::~AfXdpSocket() { cleanup(); }

void AfXdpSocket::cleanup() noexcept {
  if (ch_.xsk || umem_) {
    const auto release = [this]() noexcept {
      if (ch_.xsk) {
        xsk_socket__delete(ch_.xsk);
        ch_.xsk = nullptr;
      }
      if (umem_) {
        xsk_umem__delete(umem_);
        umem_ = nullptr;
      }
    };
    try {
      // Linux threads inherit the caller's CPU affinity. Socket release can
      // queue DMA unmap work on the CPU that releases the socket.
      std::jthread teardown(release);
    } catch (const std::exception& error) {
      std::fprintf(stderr,
                   "Could not start the AF_XDP cleanup thread (%s). "
                   "Releasing the socket resources on the calling thread.\n",
                   error.what());
      release();
    }
  }
  if (umem_area_) {
    munmap(umem_area_, umem_bytes_);
    umem_area_ = nullptr;
  }
}

void AfXdpSocket::refill_fill_ring() {
  if (fill_stash_.empty()) {
    return;
  }
  // reserve() is all-or-nothing; frame conservation guarantees the fill ring has
  // room for the whole stash whenever we get here, so drain it in one shot or
  // leave it for the next call.
  const uint32_t n = static_cast<uint32_t>(fill_stash_.size());
  uint32_t idx = 0;
  if (xsk_ring_prod__reserve(&ch_.fq, n, &idx) != n) {
    return;
  }
  for (uint32_t i = 0; i < n; ++i) {
    *xsk_ring_prod__fill_addr(&ch_.fq, idx + i) = fill_stash_[i];
  }
  xsk_ring_prod__submit(&ch_.fq, n);
  if (xsk_ring_prod__needs_wakeup(&ch_.fq)) {
    recvfrom(ch_.fd, nullptr, 0, MSG_DONTWAIT, nullptr, nullptr);
  }
  fill_stash_.clear();
}

int AfXdpSocket::tx_post(uint32_t first, uint32_t n, uint32_t len) {
  uint32_t idx = 0;
  const uint32_t got = xsk_ring_prod__reserve(&ch_.tx, n, &idx);
  for (uint32_t i = 0; i < got; ++i) {
    xdp_desc* d = xsk_ring_prod__tx_desc(&ch_.tx, idx + i);
    d->addr = (static_cast<uint64_t>(cfg_.ring_size) + first + i) * cfg_.frame_size;
    d->len = len;
    d->options = 0;
    ++tx_owners_[first + i];
  }
  xsk_ring_prod__submit(&ch_.tx, got);
  const bool needs_wakeup = xsk_ring_prod__needs_wakeup(&ch_.tx);
  if (cfg_.always_tx_kick || needs_wakeup) {
    ++tx_kicks_;
    sendto(ch_.fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
  }
  return static_cast<int>(got);
}

int AfXdpSocket::tx_reap() {
  uint32_t idx = 0;
  const uint32_t c = xsk_ring_cons__peek(&ch_.cq, kCompBatch, &idx);
  if (c == 0) {
    return 0;
  }
  for (uint32_t i = 0; i < c; ++i) {
    uint64_t addr = *xsk_ring_cons__comp_addr(&ch_.cq, idx + i);
    uint64_t frame = addr / cfg_.frame_size - cfg_.ring_size;
    if (frame >= tx_owners_.size() || !tx_owners_[frame])
      die("Checking transmit buffer ownership on completion", EINVAL);
    --tx_owners_[frame];
  }
  xsk_ring_cons__release(&ch_.cq, c);
  return static_cast<int>(c);
}

}  // namespace isaac::eth_motor
