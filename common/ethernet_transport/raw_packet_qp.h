/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// RawPacketQp: a thin wrapper over an ibverbs Raw Packet QP (IBV_QPT_RAW_PACKET)
// on a ConnectX NIC. It owns the device context, PD, send/recv CQs, the QP, the
// TX/RX buffer rings and their memory regions, and an RX flow-steering rule. It
// exposes send/poll primitives plus helpers to build and parse hand-crafted
// Ethernet+IPv4+UDP frames. This is kernel bypass: no sockets are involved.

#ifndef ISAAC_ETH_MOTOR_RAW_PACKET_QP_H
#define ISAAC_ETH_MOTOR_RAW_PACKET_QP_H

#include <infiniband/verbs.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace isaac::eth_motor {

class RawPacketQp {
 public:
  struct Config {
    std::string dev_name;         // ConnectX device, e.g. "mlx5_0"
    uint8_t ib_port = 1;          // physical port number on the device
    uint8_t local_mac[6] = {};    // this port's MAC (RX flow match + TX source)
    uint32_t local_ip = 0;        // network-order IP (RX flow match + TX source)
    uint16_t local_udp_port = 0;  // host-order UDP port (RX flow match + TX src)
    // 8192 == the device's max_qp_wr on this ConnectX (verified). Deeper rings
    // give a brief consumer stall near saturation more slack before the ring
    // overruns and drops packets; going past max_qp_wr would need an SRQ or a
    // multi-packet receive queue. (The QP's inline cap is kept small enough that
    // the send queue can actually hold 8192 entries -- see raw_packet_qp.cc.)
    int tx_depth = 8192;           // TX ring slots / send queue depth
    int rx_depth = 8192;           // RX ring slots / recv queue depth
    size_t frame_capacity = 2048;  // bytes per buffer (>= 42 + max payload)
    bool hugepages = true;         // back the DMA buffer rings with 2 MB huge pages
    // Signal every send (needed to read a hardware TX timestamp per packet). Set
    // false to signal only the last send of each batch -- fewer completions, so
    // less send-CQ traffic; use when per-send TX timestamps are not needed.
    bool signal_every_send = true;
  };

  // Brings up the full verbs pipeline. Throws std::runtime_error on any failure
  // (the benchmark treats setup errors as fatal).
  explicit RawPacketQp(const Config& cfg);
  ~RawPacketQp();

  RawPacketQp(const RawPacketQp&) = delete;
  RawPacketQp& operator=(const RawPacketQp&) = delete;

  // One frame to transmit in a batch. `frame`/`len` must stay valid only until
  // post_send_batch returns (small frames are sent inline, i.e. copied into the
  // work-queue entry at post time). `user_ctx` is echoed to the send handler.
  struct SendItem {
    const uint8_t* frame;
    uint32_t len;
    uint64_t user_ctx;
  };

  // Transmit all `count` frames with a single ibv_post_send: the work requests
  // are chained via their `next` pointers so the NIC sees one doorbell for the
  // whole batch. Frames within the inline limit are sent inline (no buffer
  // copy); larger frames fall back to a TX-ring copy. Blocks briefly if the send
  // queue is full. Returns false if no requests were posted, including when
  // any frame exceeds the configured capacity. A partial post
  // throws and disables the send queue.
  bool post_send_batch(const SendItem* items, int count);

  // Convenience: transmit a single frame (a batch of one).
  bool post_send(const uint8_t* frame, size_t len, uint64_t user_ctx = 0) {
    if (len > UINT32_MAX) return false;
    SendItem item{frame, static_cast<uint32_t>(len), user_ctx};
    return post_send_batch(&item, 1);
  }

  // Register a handler invoked once per TX completion with (user_ctx, hw_ts),
  // where hw_ts is the NIC hardware completion timestamp (device ticks). Used to
  // capture per-send hardware transmit timestamps.
  void set_send_handler(std::function<void(uint64_t, uint64_t)> cb) { send_cb_ = std::move(cb); }
  // Reports the user context in per-send mode or the post watermark in batch mode.
  void set_send_error_handler(std::function<void(uint64_t)> cb) { send_error_cb_ = std::move(cb); }
  void prepare_single_send() {
    batch_sge_.resize(1);
    batch_wr_.resize(1);
  }

  // Reap TX completions (invoking the send handler for each); returns the number
  // reaped. Call periodically to free TX ring slots.
  int poll_send();

  // In per-send mode, counts posted requests for which no completion was reaped.
  uint64_t pending_send_completions() const { return tx_posted_ - tx_completed_; }

  // Drain the RX completion queue, invoking `cb(frame, len, hw_ts)` for each
  // received frame (hw_ts is the NIC hardware receive timestamp in device
  // ticks), then re-posting all consumed buffers with a single ibv_post_recv.
  // Returns the number of frames delivered. Templated on the callback so it is
  // inlined -- no per-packet std::function indirection on the RX hot path.
  template <class Fn>
  int poll_recv(Fn&& cb) {
    ibv_poll_cq_attr attr;
    std::memset(&attr, 0, sizeof(attr));
    int ret = ibv_start_poll(recv_cq_, &attr);
    if (ret == ENOENT) {
      return 0;
    }
    if (ret) {
      throw_verbs("Polling receive completions", ret);
    }
    int n = 0;
    do {
      int slot = static_cast<int>(recv_cq_->wr_id);
      if (recv_cq_->status == IBV_WC_SUCCESS) {
        cb(rx_buf_ + slot * cfg_.frame_capacity, ibv_wc_read_byte_len(recv_cq_),
           ibv_wc_read_completion_ts(recv_cq_));
      }
      // Stage this slot for a batched re-post once the CQ is drained.
      ibv_sge& sge = rx_repost_sge_[n];
      ibv_recv_wr& wr = rx_repost_wr_[n];
      sge.addr = reinterpret_cast<uintptr_t>(rx_buf_ + slot * cfg_.frame_capacity);
      sge.length = static_cast<uint32_t>(cfg_.frame_capacity);
      sge.lkey = rx_mr_->lkey;
      wr.wr_id = static_cast<uint64_t>(slot);
      wr.sg_list = &sge;
      wr.num_sge = 1;
      ++n;
      ret = ibv_next_poll(recv_cq_);
    } while (ret == 0);
    ibv_end_poll(recv_cq_);

    // Return all of this poll's buffers to the RX ring with one ibv_post_recv.
    if (n > 0) {
      for (int i = 0; i < n - 1; ++i) {
        rx_repost_wr_[i].next = &rx_repost_wr_[i + 1];
      }
      rx_repost_wr_[n - 1].next = nullptr;
      ibv_recv_wr* bad = nullptr;
      if (const int error = ibv_post_recv(qp_, &rx_repost_wr_[0], &bad)) {
        throw_verbs("Reposting a batch of receive buffers", error);
      }
    }
    return n;
  }

  // Convert an elapsed hardware-timestamp delta (rx_ticks - tx_ticks, both from
  // this NIC's clock) to nanoseconds, accounting for counter wraparound.
  uint64_t hw_delta_ns(uint64_t tx_ticks, uint64_t rx_ticks) const {
    return static_cast<uint64_t>(((rx_ticks - tx_ticks) & ts_mask_) * ns_per_tick_);
  }

  const Config& config() const { return cfg_; }
  double ns_per_tick() const { return ns_per_tick_; }
  uint64_t timestamp_mask() const { return ts_mask_; }
  uint32_t inline_cap() const { return inline_cap_; }

 private:
  void initialize();
  void cleanup() noexcept;
  void post_recv_slot(int slot);
  void install_flow_rule();
  void handle_send_completion();
  void handle_batch_completion(ibv_wc_status& unhandled_error);
  [[noreturn]] void throw_verbs(const char* operation, int error) const;

  // Allocate a DMA buffer of `bytes`, preferring 2 MB huge pages when
  // cfg_.hugepages is set. Records the mmap length in `*map_len` (0 => the
  // buffer came from aligned new and needs aligned delete rather than munmap).
  uint8_t* alloc_dma_buffer(size_t bytes, size_t* map_len);
  static void free_dma_buffer(uint8_t* buf, size_t map_len);

  Config cfg_;

  ibv_context* ctx_ = nullptr;
  ibv_pd* pd_ = nullptr;
  // Extended CQs, created with hardware completion timestamps enabled.
  ibv_cq_ex* send_cq_ = nullptr;
  ibv_cq_ex* recv_cq_ = nullptr;
  ibv_qp* qp_ = nullptr;
  ibv_flow* flow_ = nullptr;

  // Hardware-timestamp conversion (from ibv_query_device_ex).
  double ns_per_tick_ = 1.0;
  uint64_t ts_mask_ = ~0ULL;
  std::function<void(uint64_t, uint64_t)> send_cb_;
  std::function<void(uint64_t)> send_error_cb_;

  // TX ring.
  uint8_t* tx_buf_ = nullptr;
  size_t tx_map_len_ = 0;  // >0 if huge-page mmap'd (munmap), 0 if aligned new
  ibv_mr* tx_mr_ = nullptr;
  uint32_t inline_cap_ = 0;
  uint64_t tx_posted_ = 0;
  uint64_t tx_completed_ = 0;
  bool tx_batch_failed_ = false;
  // Reusable, pre-allocated work-request / scatter-gather arrays for batched
  // sends (grown as needed; avoids per-cycle allocation on the hot path).
  std::vector<ibv_send_wr> batch_wr_;
  std::vector<ibv_sge> batch_sge_;

  // RX ring.
  uint8_t* rx_buf_ = nullptr;
  size_t rx_map_len_ = 0;
  ibv_mr* rx_mr_ = nullptr;
  // Reusable, pre-allocated arrays to re-post all of a poll's consumed RX
  // buffers with a single ibv_post_recv (sized to rx_depth in the ctor).
  std::vector<ibv_recv_wr> rx_repost_wr_;
  std::vector<ibv_sge> rx_repost_sge_;
};

}  // namespace isaac::eth_motor

#endif  // ISAAC_ETH_MOTOR_RAW_PACKET_QP_H
