/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Implements the observer's raw Ethernet transport using libibverbs.
// Creates packet queues, registered buffers and flow steering, then exposes
// packet submission and completion polling with NIC hardware timestamps.
// Also handles buffer reuse and cleanup of the NIC resources it owns.

#include "raw_packet_qp.h"

#include <arpa/inet.h>
#include <sys/mman.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

namespace isaac::eth_motor {
namespace {

constexpr size_t kHugePageBytes = 2 * 1024 * 1024;  // 2 MB
constexpr size_t kDmaBufferAlignment = 4096;

}  // namespace

void RawPacketQp::throw_verbs(const char* operation, int error) const {
  throw std::runtime_error(std::string(operation) + " failed on RDMA device " + cfg_.dev_name +
                           " (" + std::strerror(error) + ").");
}

namespace {

// Combined flow-steering rule: match on our L2 dst MAC, IPv4 dst address, and
// UDP dst port so the NIC steers only this benchmark's traffic to our QP.
struct FlowRule {
  ibv_flow_attr attr;
  ibv_flow_spec_eth eth;
  ibv_flow_spec_ipv4 ipv4;
  ibv_flow_spec_tcp_udp udp;
} __attribute__((packed));

}  // namespace

RawPacketQp::RawPacketQp(const Config& cfg) : cfg_(cfg) {
  try {
    initialize();
  } catch (...) {
    cleanup();
    throw;
  }
}

void RawPacketQp::initialize() {
  // ---- Open the requested ConnectX device by name. -----------------------
  int num_devices = 0;
  ibv_device** dev_list = ibv_get_device_list(&num_devices);
  if (!dev_list) {
    throw_verbs("Listing devices", errno);
  }
  ibv_device* dev = nullptr;
  for (int i = 0; i < num_devices; ++i) {
    if (cfg_.dev_name == ibv_get_device_name(dev_list[i])) {
      dev = dev_list[i];
      break;
    }
  }
  if (!dev) {
    ibv_free_device_list(dev_list);
    throw std::runtime_error("RDMA device " + cfg_.dev_name +
                             " was not found. Run ibv_devices to list available devices.");
  }
  ctx_ = ibv_open_device(dev);
  const int open_error = errno;
  ibv_free_device_list(dev_list);
  if (!ctx_) {
    throw_verbs("Opening the device", open_error);
  }

  pd_ = ibv_alloc_pd(ctx_);
  if (!pd_) {
    throw_verbs("Allocating the protection domain", errno);
  }

  // ---- Hardware timestamp parameters. ------------------------------------
  ibv_device_attr_ex dattr;
  std::memset(&dattr, 0, sizeof(dattr));
  if (const int error = ibv_query_device_ex(ctx_, nullptr, &dattr)) {
    throw_verbs("Reading device capabilities", error);
  }
  if (dattr.hca_core_clock == 0) {
    throw std::runtime_error("Hardware completion timestamps are unavailable on RDMA device " +
                             cfg_.dev_name + ".");
  }
  // hca_core_clock is in kHz: ns per tick = 1e6 / kHz.
  ns_per_tick_ = 1e6 / static_cast<double>(dattr.hca_core_clock);
  ts_mask_ = dattr.completion_timestamp_mask ? dattr.completion_timestamp_mask : ~0ULL;

  // ---- Completion queues (with HW timestamps) and the raw-packet QP. ------
  ibv_cq_init_attr_ex cq_attr;
  std::memset(&cq_attr, 0, sizeof(cq_attr));
  cq_attr.wc_flags = static_cast<uint64_t>(IBV_WC_STANDARD_FLAGS) |
                     static_cast<uint64_t>(IBV_WC_EX_WITH_COMPLETION_TIMESTAMP);
  cq_attr.cqe = cfg_.tx_depth;
  send_cq_ = ibv_create_cq_ex(ctx_, &cq_attr);
  cq_attr.cqe = cfg_.rx_depth;
  recv_cq_ = ibv_create_cq_ex(ctx_, &cq_attr);
  if (!send_cq_ || !recv_cq_) {
    throw_verbs("Creating a completion queue with hardware timestamps", errno);
  }

  ibv_qp_init_attr qp_attr;
  std::memset(&qp_attr, 0, sizeof(qp_attr));
  qp_attr.qp_type = IBV_QPT_RAW_PACKET;
  qp_attr.send_cq = ibv_cq_ex_to_cq(send_cq_);
  qp_attr.recv_cq = ibv_cq_ex_to_cq(recv_cq_);
  qp_attr.cap.max_send_wr = cfg_.tx_depth;
  qp_attr.cap.max_recv_wr = cfg_.rx_depth;
  qp_attr.cap.max_send_sge = 1;
  qp_attr.cap.max_recv_sge = 1;
  // 128 B inline keeps the send WQE small enough that the queue can hold the
  // full max_qp_wr (8192) entries; a larger inline cap (e.g. 256) makes each
  // WQE too big and ibv_create_qp rejects 8192-deep queues. 128 still covers our
  // default ~106 B frame (42 B headers + 64 B payload), which is the win: deep
  // rings *and* inline sends. Larger --payload-bytes frames fall back to a ring
  // copy, which is still correct.
  qp_attr.cap.max_inline_data = 128;
  qp_ = ibv_create_qp(pd_, &qp_attr);
  if (!qp_) {
    throw_verbs("Creating a raw-packet queue pair (requires CAP_NET_RAW and a ConnectX device)",
                errno);
  }
  inline_cap_ = qp_attr.cap.max_inline_data;  // driver may report the granted cap

  // ---- RESET -> INIT -> RTR -> RTS. --------------------------------------
  ibv_qp_attr attr;
  std::memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = cfg_.ib_port;
  if (const int error = ibv_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_PORT)) {
    throw_verbs("Initializing the raw-packet queue pair", error);
  }
  std::memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  if (const int error = ibv_modify_qp(qp_, &attr, IBV_QP_STATE)) {
    throw_verbs("Enabling receive on the raw-packet queue pair", error);
  }
  std::memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  if (const int error = ibv_modify_qp(qp_, &attr, IBV_QP_STATE)) {
    throw_verbs("Enabling transmit on the raw-packet queue pair", error);
  }

  // ---- TX / RX buffer rings and their memory regions. --------------------
  // Huge-page-backed buffers shrink the NIC's address-translation footprint
  // (fewer MTT entries) which tightens tail latency at high packet rates.
  const size_t tx_bytes = static_cast<size_t>(cfg_.tx_depth) * cfg_.frame_capacity;
  const size_t rx_bytes = static_cast<size_t>(cfg_.rx_depth) * cfg_.frame_capacity;
  tx_buf_ = alloc_dma_buffer(tx_bytes, &tx_map_len_);
  rx_buf_ = alloc_dma_buffer(rx_bytes, &rx_map_len_);
  if (!tx_buf_ || !rx_buf_) {
    throw_verbs("Allocating DMA buffers", errno);
  }
  std::printf(
      "On %s, the %zu KiB transmit and %zu KiB receive rings use %s and %s, respectively.\n",
      cfg_.dev_name.c_str(), tx_bytes / 1024, rx_bytes / 1024,
      tx_map_len_ ? "huge pages" : "regular pages", rx_map_len_ ? "huge pages" : "regular pages");
  tx_mr_ = ibv_reg_mr(pd_, tx_buf_, tx_bytes, IBV_ACCESS_LOCAL_WRITE);
  rx_mr_ = ibv_reg_mr(pd_, rx_buf_, rx_bytes, IBV_ACCESS_LOCAL_WRITE);
  if (!tx_mr_ || !rx_mr_) {
    throw_verbs("Registering DMA buffers", errno);
  }

  // Scratch arrays for batched RX re-posting (one entry per possible completion).
  rx_repost_wr_.resize(cfg_.rx_depth);
  rx_repost_sge_.resize(cfg_.rx_depth);

  // Pre-post the entire RX ring, then install the steering rule so packets
  // start arriving on this QP.
  for (int i = 0; i < cfg_.rx_depth; ++i) {
    post_recv_slot(i);
  }
  install_flow_rule();
}

RawPacketQp::~RawPacketQp() { cleanup(); }

void RawPacketQp::cleanup() noexcept {
  if (flow_) ibv_destroy_flow(flow_);
  if (qp_) ibv_destroy_qp(qp_);
  if (tx_mr_) ibv_dereg_mr(tx_mr_);
  if (rx_mr_) ibv_dereg_mr(rx_mr_);
  if (send_cq_) ibv_destroy_cq(ibv_cq_ex_to_cq(send_cq_));
  if (recv_cq_) ibv_destroy_cq(ibv_cq_ex_to_cq(recv_cq_));
  if (pd_) ibv_dealloc_pd(pd_);
  if (ctx_) ibv_close_device(ctx_);
  free_dma_buffer(tx_buf_, tx_map_len_);
  free_dma_buffer(rx_buf_, rx_map_len_);
}

uint8_t* RawPacketQp::alloc_dma_buffer(size_t bytes, size_t* map_len) {
  *map_len = 0;
  if (cfg_.hugepages) {
    // Round up to the huge-page size; MAP_HUGETLB requires that.
    size_t len = (bytes + kHugePageBytes - 1) & ~(kHugePageBytes - 1);
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
                   -1, 0);
    if (p != MAP_FAILED) {
      *map_len = len;
      return static_cast<uint8_t*>(p);
    }
    // No huge pages reserved (see README) — fall back to regular pages.
    std::fprintf(stderr,
                 "Huge-page allocation of %zu KiB on %s failed (%s). Using regular pages.\n",
                 bytes / 1024, cfg_.dev_name.c_str(), std::strerror(errno));
  }
  auto* buffer = static_cast<uint8_t*>(
      ::operator new[](bytes, std::align_val_t{kDmaBufferAlignment}, std::nothrow));
  if (!buffer) errno = ENOMEM;
  return buffer;
}

void RawPacketQp::free_dma_buffer(uint8_t* buf, size_t map_len) {
  if (!buf) {
    return;
  }
  if (map_len) {
    munmap(buf, map_len);
  } else {
    ::operator delete[](buf, std::align_val_t{kDmaBufferAlignment});
  }
}

void RawPacketQp::install_flow_rule() {
  FlowRule rule;
  std::memset(&rule, 0, sizeof(rule));

  rule.attr.type = IBV_FLOW_ATTR_NORMAL;
  rule.attr.size = sizeof(rule);
  rule.attr.num_of_specs = 3;
  rule.attr.port = cfg_.ib_port;
  rule.attr.priority = 0;

  // L2: match frames destined to our port MAC.
  rule.eth.type = IBV_FLOW_SPEC_ETH;
  rule.eth.size = sizeof(rule.eth);
  std::memcpy(rule.eth.val.dst_mac, cfg_.local_mac, 6);
  std::memset(rule.eth.mask.dst_mac, 0xFF, 6);

  // L3: match our IPv4 destination address.
  rule.ipv4.type = IBV_FLOW_SPEC_IPV4;
  rule.ipv4.size = sizeof(rule.ipv4);
  rule.ipv4.val.dst_ip = cfg_.local_ip;
  rule.ipv4.mask.dst_ip = 0xFFFFFFFF;

  // L4: match our UDP destination port.
  rule.udp.type = IBV_FLOW_SPEC_UDP;
  rule.udp.size = sizeof(rule.udp);
  rule.udp.val.dst_port = htons(cfg_.local_udp_port);
  rule.udp.mask.dst_port = 0xFFFF;

  // &rule.attr is the first member (offset 0), so it is properly aligned
  // despite the packed struct; silence the conservative warning.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waddress-of-packed-member"
  flow_ = ibv_create_flow(qp_, &rule.attr);
#pragma GCC diagnostic pop
  if (!flow_) {
    throw_verbs("Installing the packet steering rule (requires flow steering and CAP_NET_RAW)",
                errno);
  }
}

void RawPacketQp::post_recv_slot(int slot) {
  ibv_sge sge;
  std::memset(&sge, 0, sizeof(sge));
  sge.addr = reinterpret_cast<uintptr_t>(rx_buf_ + slot * cfg_.frame_capacity);
  sge.length = static_cast<uint32_t>(cfg_.frame_capacity);
  sge.lkey = rx_mr_->lkey;

  ibv_recv_wr wr;
  std::memset(&wr, 0, sizeof(wr));
  wr.wr_id = static_cast<uint64_t>(slot);
  wr.sg_list = &sge;
  wr.num_sge = 1;

  ibv_recv_wr* bad = nullptr;
  if (const int error = ibv_post_recv(qp_, &wr, &bad)) {
    throw_verbs("Posting a receive buffer", error);
  }
}

bool RawPacketQp::post_send_batch(const SendItem* items, int count) {
  if (tx_batch_failed_) {
    throw std::runtime_error("The send queue is disabled after a partial transmit failure.");
  }
  if (count <= 0) {
    return true;
  }
  // Validate the entire batch before any item can touch a DMA slot.
  for (int i = 0; i < count; ++i) {
    if (items[i].len > cfg_.frame_capacity) return false;
  }
  if (static_cast<int>(batch_wr_.size()) < count) {
    batch_wr_.resize(count);
    batch_sge_.resize(count);
  }

  // Ensure the send queue has room for the whole batch before posting so we
  // never overwrite a TX-ring slot that is still being transmitted (only the
  // non-inline fallback uses the ring, but the SQ-depth bound applies to all).
  if (tx_posted_ - tx_completed_ + static_cast<uint64_t>(count) >
      static_cast<uint64_t>(cfg_.tx_depth)) {
    poll_send();
    if (tx_posted_ - tx_completed_ + static_cast<uint64_t>(count) >
        static_cast<uint64_t>(cfg_.tx_depth))
      return false;
  }

  // When not signaling every send, only the last WR of the batch is signaled;
  // its completion implies all earlier (in-order) sends completed. That WR's
  // wr_id carries the post watermark so poll_send can advance the completed
  // count for the whole batch at once.
  const bool sig_all = cfg_.signal_every_send;
  const uint64_t watermark = tx_posted_ + static_cast<uint64_t>(count);

  for (int i = 0; i < count; ++i) {
    const SendItem& it = items[i];
    ibv_sge& sge = batch_sge_[i];
    ibv_send_wr& wr = batch_wr_[i];
    std::memset(&wr, 0, sizeof(wr));

    const bool signaled = sig_all || (i == count - 1);
    unsigned int flags = signaled ? IBV_SEND_SIGNALED : 0;
    if (it.len <= inline_cap_) {
      // Inline: the NIC copies the frame into the WQE now, so the caller's
      // buffer is free to reuse immediately -- no ring slot needed.
      sge.addr = reinterpret_cast<uintptr_t>(it.frame);
      flags |= IBV_SEND_INLINE;
    } else {
      // Fallback for oversized frames: stage into a registered TX-ring slot.
      int slot = static_cast<int>((tx_posted_ + i) % cfg_.tx_depth);
      uint8_t* buf = tx_buf_ + slot * cfg_.frame_capacity;
      std::memcpy(buf, it.frame, it.len);
      sge.addr = reinterpret_cast<uintptr_t>(buf);
    }
    sge.length = it.len;
    sge.lkey = tx_mr_->lkey;  // ignored for inline sends

    // Signal-every mode: wr_id = user_ctx (correlates the HW TX timestamp).
    // Periodic mode: the signaled WR carries the post watermark instead.
    wr.wr_id = sig_all ? it.user_ctx : watermark;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = flags;
    wr.next = (i + 1 < count) ? &batch_wr_[i + 1] : nullptr;
  }

  ibv_send_wr* bad = nullptr;
  const int error = ibv_post_send(qp_, batch_wr_.data(), &bad);  // one doorbell for the batch
  if (error) {
    if (bad == batch_wr_.data()) return false;
    // A posted prefix can still own its DMA slots and may have no signaled WR.
    tx_batch_failed_ = true;
    if (bad) tx_posted_ += static_cast<uint64_t>(bad - batch_wr_.data());
    throw std::runtime_error("Transmit batch failed on " + cfg_.dev_name + " (" +
                             std::strerror(error) + "). The send queue has been disabled.");
  }
  tx_posted_ += static_cast<uint64_t>(count);
  return true;
}

inline void RawPacketQp::handle_send_completion() {
  if (send_cq_->status != IBV_WC_SUCCESS) {
    if (send_error_cb_) send_error_cb_(send_cq_->wr_id);
  } else if (send_cb_) {
    send_cb_(send_cq_->wr_id, ibv_wc_read_completion_ts(send_cq_));
  }
}

inline void RawPacketQp::handle_batch_completion(ibv_wc_status& unhandled_error) {
  const uint64_t watermark = send_cq_->wr_id;
  if (send_cq_->status != IBV_WC_SUCCESS) {
    if (send_error_cb_) {
      send_error_cb_(watermark);
    } else if (unhandled_error == IBV_WC_SUCCESS) {
      unhandled_error = send_cq_->status;
    }
  } else if (watermark > tx_completed_) {
    tx_completed_ = watermark;
  }
}

int RawPacketQp::poll_send() {
  ibv_poll_cq_attr attr;
  std::memset(&attr, 0, sizeof(attr));
  int ret = ibv_start_poll(send_cq_, &attr);
  if (ret == ENOENT) {
    return 0;  // nothing to reap
  }
  if (ret) {
    throw_verbs("Polling transmit completions", ret);
  }
  int n = 0;
  ibv_wc_status unhandled_batch_error = IBV_WC_SUCCESS;
  if (cfg_.signal_every_send) {
    // One completion per send: invoke the handler (HW TX timestamp) and advance
    // the completed count by the number of completions.
    do {
      handle_send_completion();
      ++n;
      ret = ibv_next_poll(send_cq_);
    } while (ret == 0);
    tx_completed_ += static_cast<uint64_t>(n);
  } else {
    // Only a successful batch completion authorizes advancing to its post watermark.
    // A failed completion can also belong to an unsignaled earlier request.
    do {
      handle_batch_completion(unhandled_batch_error);
      ++n;
      ret = ibv_next_poll(send_cq_);
    } while (ret == 0);
  }
  ibv_end_poll(send_cq_);
  if (unhandled_batch_error != IBV_WC_SUCCESS)
    throw std::runtime_error("A transmit batch completion failed on " + cfg_.dev_name + " (" +
                             ibv_wc_status_str(unhandled_batch_error) + ").");
  return n;
}

// poll_recv is defined inline (templated) in raw_packet_qp.h.

}  // namespace isaac::eth_motor
