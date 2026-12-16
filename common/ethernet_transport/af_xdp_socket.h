/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// AfXdpSocket: userspace packet I/O over AF_XDP (XSK) using the libxdp/libbpf
// helpers. It binds a single NIC RX queue -- the one the motor flow's 5-tuple
// lands on under RSS -- with its own UMEM, fill/completion/RX/TX rings, and (via
// libxdp's default program) an XDP redirect program on the interface. Unlike
// raw_packet_qp.h this depends on no NIC-vendor API -- AF_XDP works on any
// driver (native XDP where supported, generic/SKB mode otherwise).
//
// Single-queue only: all motors share one UDP 5-tuple, so their traffic hashes
// to one RX queue; bind that queue (see Config::queue) and there is nothing to
// spread across.

#ifndef ISAAC_ETH_MOTOR_AF_XDP_SOCKET_H
#define ISAAC_ETH_MOTOR_AF_XDP_SOCKET_H

#include <sys/socket.h>
#include <xdp/xsk.h>

#include <cstdint>
#include <string>
#include <vector>

namespace isaac::eth_motor {

class AfXdpSocket {
 public:
  struct Config {
    std::string ifname;          // netdev to bind, e.g. "enp97s0f1np1"
    uint32_t queue = 0;          // NIC RX queue id to bind (where RSS lands the flow)
    uint32_t frame_size = 2048;  // bytes per UMEM frame
    // Fill/comp/rx/tx ring depth. This also sets the number of RX UMEM frames
    // (one per fill slot), so it MUST exceed the NIC's HW RX ring (see
    // `ethtool -g`) with headroom for frames in flight to the socket -- otherwise
    // the driver cannot keep its ring armed and silently drops a ring's worth of
    // packets. MGBE's HW ring is 4096, so 8192 gives 2x. (16384 hard-crashed the
    // MGBE nvethernet ZC path -- keep at 2x.)
    uint32_t ring_size = 8192;  // fill/comp/rx/tx ring depth
    uint32_t tx_frames = 4096;  // UMEM frames reserved for the TX pool
    bool skb_mode = false;      // generic XDP (any driver) vs native driver XDP
    bool zerocopy = true;       // XDP_ZEROCOPY (fast, needs driver support) vs COPY
    // >0 enables SO_BUSY_POLL (inline NAPI on the recvfrom wakeup) with this
    // timeout in microseconds, plus SO_PREFER_BUSY_POLL and SO_BUSY_POLL_BUDGET.
    // Pairs with the netdev napi_defer_hard_irqs/gro_flush_timeout knobs.
    uint32_t busy_poll_usec = 0;
    bool prefer_busy_poll = true;
    bool always_tx_kick = false;
    bool always_rx_poll = false;
    uint32_t busy_poll_budget = 64;  // SO_BUSY_POLL_BUDGET when busy_poll_usec > 0
    // Max frames drained per rx() call. Capping this at the motor count makes one
    // rx() pull ~one arrival burst, so the gather-and-reply loop replies to each
    // burst instead of coalescing several drained at once into one reply.
    uint32_t rx_batch = 256;
  };

  // Brings up the UMEM, rings, socket, and XDP redirect program.
  // Throws std::runtime_error on any failure.
  explicit AfXdpSocket(const Config& cfg);
  // Releases the socket on a worker that inherits the caller's CPU affinity.
  // The owner must place the calling thread on a housekeeping CPU before destruction.
  ~AfXdpSocket();

  AfXdpSocket(const AfXdpSocket&) = delete;
  AfXdpSocket& operator=(const AfXdpSocket&) = delete;

  // Drain the RX ring, invoking cb(frame, len) for each received frame, then
  // returning those UMEM frames to the fill ring. Templated so the callback is
  // inlined. Returns the number of frames delivered.
  template <class Fn>
  int rx(Fn&& cb) {
    // Return any frames we couldn't recycle last time before pulling more.
    refill_fill_ring();

    uint32_t idx_rx = 0;
    uint32_t rcvd = xsk_ring_cons__peek(&ch_.rx, cfg_.rx_batch, &idx_rx);
    if (rcvd == 0) {
      if (cfg_.always_rx_poll || xsk_ring_prod__needs_wakeup(&ch_.fq)) {
        recvfrom(ch_.fd, nullptr, 0, MSG_DONTWAIT, nullptr, nullptr);
      }
      return 0;
    }

    // The fill ring is the only free-list for RX frames, and reserve() is
    // all-or-nothing (it returns `rcvd` or 0, never a partial). Frame
    // conservation means the free slots always cover `rcvd`, so this normally
    // succeeds -- but if it ever cannot, stash the addresses and return them
    // next call instead of releasing the RX slots and leaking the frames.
    uint32_t idx_fq = 0;
    const bool recycle = xsk_ring_prod__reserve(&ch_.fq, rcvd, &idx_fq) == rcvd;
    for (uint32_t i = 0; i < rcvd; ++i) {
      const xdp_desc* d = xsk_ring_cons__rx_desc(&ch_.rx, idx_rx + i);
      // Mode-agnostic: extract_addr() is the chunk base (for the fill ring);
      // add_offset_to_addr() is the data pointer (both no-ops in aligned mode).
      const uint64_t base = xsk_umem__extract_addr(d->addr);
      const uint8_t* pkt = static_cast<const uint8_t*>(
          xsk_umem__get_data(umem_area_, xsk_umem__add_offset_to_addr(d->addr)));
      cb(pkt, static_cast<size_t>(d->len));
      if (recycle) {
        *xsk_ring_prod__fill_addr(&ch_.fq, idx_fq + i) = base;
      } else {
        fill_stash_.push_back(base);
      }
    }
    if (recycle) {
      xsk_ring_prod__submit(&ch_.fq, rcvd);
      // Kick if the driver parked on a dry fill ring (and, under
      // SO_PREFER_BUSY_POLL, this syscall is what drives NAPI inline).
      if (xsk_ring_prod__needs_wakeup(&ch_.fq)) {
        recvfrom(ch_.fd, nullptr, 0, MSG_DONTWAIT, nullptr, nullptr);
      }
    }
    xsk_ring_cons__release(&ch_.rx, rcvd);
    return static_cast<int>(rcvd);
  }

  // ---- Fixed-frame TX (ping-pong banks) ----
  // Direct pointer to TX-pool UMEM frame `i` (i in [0, tx_frames)) so the caller
  // can build reply frames in place: headers once at setup, payload per period,
  // with no per-frame copy or rotating free-list.
  bool tx_frame_free(uint32_t i) const { return tx_owners_[i] == 0; }
  void force_rx_poll(bool force) { cfg_.always_rx_poll = force; }
  uint64_t tx_kicks() const { return tx_kicks_; }
  uint64_t tx_reuse_violations() const { return tx_reuse_violations_; }
  uint8_t* tx_frame(uint32_t i) {
    if (tx_owners_[i]) ++tx_reuse_violations_;
    return static_cast<uint8_t*>(umem_area_) +
           (static_cast<uint64_t>(cfg_.ring_size) + i) * cfg_.frame_size;
  }
  // Post `n` consecutive pre-filled TX frames [first, first+n), each `len` bytes,
  // transmitted in place. Kicks the driver. Returns the number posted.
  int tx_post(uint32_t first, uint32_t n, uint32_t len);
  // Reap TX completions; returns how many frames completed since the last call.
  int tx_reap();

 private:
  // The bound RX queue: its rings + socket, sharing the single UMEM.
  struct Channel {
    xsk_socket* xsk = nullptr;
    xsk_ring_prod fq{};  // fill       (userspace -> kernel: RX buffers)
    xsk_ring_cons cq{};  // completion (kernel -> userspace: TX done)
    xsk_ring_cons rx{};  // receive
    xsk_ring_prod tx{};  // transmit
    int fd = -1;
  };

  void initialize();
  void configure_busy_poll();
  void cleanup() noexcept;
  [[noreturn]] void die(const char* what, int err) const;
  // Return any stashed RX frames (from a fill-ring reserve that couldn't fit
  // them) to the fill ring. No-op in the common case; keeps rx() leak-free
  // without an unbounded reserve spin.
  void refill_fill_ring();

  Config cfg_;
  void* umem_area_ = nullptr;
  size_t umem_bytes_ = 0;
  xsk_umem* umem_ = nullptr;
  Channel ch_;
  std::vector<uint32_t> tx_owners_;
  uint64_t tx_reuse_violations_ = 0;
  uint64_t tx_kicks_ = 0;
  std::vector<uint64_t> fill_stash_;  // RX frames awaiting return to the fill ring

  static constexpr uint32_t kCompBatch = 256;
};

}  // namespace isaac::eth_motor

#endif  // ISAAC_ETH_MOTOR_AF_XDP_SOCKET_H
