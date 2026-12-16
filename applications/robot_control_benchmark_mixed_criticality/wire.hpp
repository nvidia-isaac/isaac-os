/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Defines the messages exchanged by the emulated sensor/actuator and controller.
// Sensor states and actuator commands carry seven joint positions, a run ID and
// matching tick IDs so the observer can measure round-trip latency and delivery.
// Provides message encoding, decoding and Ethernet/IPv4/UDP frame validation.
// Both endpoints share this format; network addresses come from configuration.

#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "common/ethernet_transport/udp_frame.h"
#include "common/robot_control_benchmark/motor_protocol.hpp"
#include "options.hpp"
namespace isaac::os::mixed_criticality {
using Joints = std::array<double, 7>;
constexpr size_t state_bytes = 136, command_bytes = 192;
struct Packet {
  uint64_t run = 0, tick = 0, sequence = 0, target = 0, parent = 0, applied = 0, sender_ns = 0;
  Joints q{};
  uint32_t flags = 0;
};
inline void put(uint8_t* p, uint64_t x, int n) {
  for (int i = n - 1; i >= 0; --i) {
    p[i] = uint8_t(x);
    x >>= 8;
  }
}
inline uint64_t get(const uint8_t* p, int n) {
  uint64_t x = 0;
  for (int i = 0; i < n; ++i) x = (x << 8) | p[i];
  return x;
}
inline uint16_t checksum(const uint8_t* p) {
  uint32_t sum = 0;
  for (int i = 0; i < 20; i += 2) sum += uint32_t(p[i]) * 256 + p[i + 1];
  while (sum >> 16) sum = (sum & 65535) + (sum >> 16);
  return uint16_t(~sum);
}
inline void encode(const Packet& x, bool command, uint8_t* p) {
  std::memset(p, 0, command ? command_bytes : state_bytes);
  std::memcpy(p, "RCB1", 4);
  put(p + 4, 1, 2);
  put(p + 6, command ? 2 : 1, 2);
  put(p + 8, 80, 2);
  put(p + 10, command ? 112 : 56, 2);
  put(p + 12, x.flags, 4);
  put(p + 16, x.run, 8);
  put(p + 28, 7, 2);
  put(p + 32, x.tick, 8);
  put(p + 40, x.sequence, 8);
  put(p + 48, x.target, 8);
  put(p + 56, x.parent, 8);
  put(p + 64, x.applied, 8);
  put(p + 72, x.sender_ns, 8);
  for (int j = 0; j < 7; ++j) {
    if (command)
      isaac::os::benchmark::encode_joint_packet(p + 80 + 8 * j, uint8_t(j), float(x.q[j]));
    put(p + 80 + (command ? 56 : 0) + 8 * j, std::bit_cast<uint64_t>(x.q[j]), 8);
  }
}
inline bool decode_joints(const uint8_t* p, bool command, Joints& joints) {
  for (int j = 0; j < 7; ++j) {
    joints[j] = std::bit_cast<double>(get(p + 80 + (command ? 56 : 0) + 8 * j, 8));
    if (!std::isfinite(joints[j])) return false;
    if (command) {
      constexpr double float_max = std::numeric_limits<float>::max();
      if (joints[j] < -float_max || joints[j] > float_max) return false;
      uint8_t expected[8];
      isaac::os::benchmark::encode_joint_packet(expected, j, float(joints[j]));
      if (std::memcmp(expected, p + 80 + 8 * j, 8)) return false;
    }
  }
  return true;
}
inline bool decode(const uint8_t* p, size_t n, bool command, uint64_t run, Packet& x) {
  if (n != (command ? command_bytes : state_bytes) || std::memcmp(p, "RCB1", 4) ||
      get(p + 4, 2) != 1 || get(p + 6, 2) != (command ? 2 : 1) || get(p + 8, 2) != 80 ||
      get(p + 10, 2) != (command ? 112 : 56) || get(p + 24, 4) || get(p + 28, 2) != 7 ||
      get(p + 30, 2) || get(p + 16, 8) != run)
    return false;
  x.flags = get(p + 12, 4);
  if (x.flags > (command ? 0 : 1)) return false;
  x.run = run;
  x.tick = get(p + 32, 8);
  x.sequence = get(p + 40, 8);
  x.target = get(p + 48, 8);
  x.parent = get(p + 56, 8);
  x.applied = get(p + 64, 8);
  x.sender_ns = get(p + 72, 8);
  if (!x.tick || !x.sequence || (command && x.applied) ||
      (!command && ((!x.flags && (x.applied || x.target || x.parent)) || (x.flags && !x.applied))))
    return false;
  return decode_joints(p, command, x.q);
}
inline bool parse(const uint8_t* p, size_t n, bool command, uint64_t run, Packet& x,
                  const Network& network) {
  using namespace isaac::eth_motor;
  if (n != kHeaders + (command ? command_bytes : state_bytes)) return false;
  const auto* ip = reinterpret_cast<const Ipv4Header*>(p + 14);
  const auto* udp = reinterpret_cast<const UdpHeader*>(p + 34);
  const auto* agx_mac = network.controller_mac.data();
  const auto* peer_mac = network.observer_mac.data();
  if (std::memcmp(p, command ? peer_mac : agx_mac, 6) ||
      std::memcmp(p + 6, command ? agx_mac : peer_mac, 6) || get(p + 12, 2) != 0x800 ||
      ip->version_ihl != 0x45 || ip->protocol != 17 || (ntohs(ip->flags_fragment) & 0x3fff) ||
      ntohs(ip->total_length) != n - 14 || checksum(p + 14) != 0 ||
      ip->src_ip != (command ? network.controller_ip : network.observer_ip) ||
      ip->dst_ip != (command ? network.observer_ip : network.controller_ip) ||
      ntohs(udp->src_port) != network.port || ntohs(udp->dst_port) != network.port ||
      ntohs(udp->length) != n - 34 || udp->checksum)
    return false;
  return decode(p + 42, n - 42, command, run, x);
}
inline size_t frame(const Packet& x, bool command, uint8_t* out, const Network& network) {
  using namespace isaac::eth_motor;
  const auto* agx_mac = network.controller_mac.data();
  const auto* peer_mac = network.observer_mac.data();
  uint8_t payload[command_bytes];
  encode(x, command, payload);
  auto n = build_udp_frame(command ? agx_mac : peer_mac, command ? peer_mac : agx_mac,
                           (command ? network.controller_ip : network.observer_ip),
                           (command ? network.observer_ip : network.controller_ip), network.port,
                           network.port, payload, command ? command_bytes : state_bytes, out);
  out[24] = out[25] = 0;
  put(out + 24, checksum(out + 14), 2);
  return n;
}
}  // namespace isaac::os::mixed_criticality
