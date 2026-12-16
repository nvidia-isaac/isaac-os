/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Defines Ethernet, IPv4 and UDP headers and builds frames from caller-owned payloads.

#pragma once

#include <arpa/inet.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace isaac::eth_motor {

constexpr uint16_t kEtherTypeIpv4 = 0x0800;
constexpr uint8_t kIpProtoUdp = 17;

#pragma pack(push, 1)
struct EthHeader {
  uint8_t dst_mac[6];
  uint8_t src_mac[6];
  uint16_t ethertype;  // network order
};

struct Ipv4Header {
  uint8_t version_ihl;    // 0x45: version 4, IHL 5 (20 bytes)
  uint8_t dscp_ecn;       // 0
  uint16_t total_length;  // network order, IP header + UDP + payload
  uint16_t identification;
  uint16_t flags_fragment;  // network order
  uint8_t ttl;
  uint8_t protocol;          // kIpProtoUdp
  uint16_t header_checksum;  // network order, over the 20-byte IP header
  uint32_t src_ip;           // network order
  uint32_t dst_ip;           // network order
};

struct UdpHeader {
  uint16_t src_port;  // network order
  uint16_t dst_port;  // network order
  uint16_t length;    // network order, UDP header + payload
  uint16_t checksum;  // 0 == not computed (valid for IPv4)
};

// Motor -> central: one per simulated motor per control tick.
#pragma pack(pop)

constexpr size_t kEthHdr = sizeof(EthHeader);
constexpr size_t kIpHdr = sizeof(Ipv4Header);
constexpr size_t kUdpHdr = sizeof(UdpHeader);
constexpr size_t kHeaders = kEthHdr + kIpHdr + kUdpHdr;  // 42 bytes

static_assert(kEthHdr == 14, "unexpected Ethernet header size");
static_assert(kIpHdr == 20, "unexpected IPv4 header size");
static_assert(kUdpHdr == 8, "unexpected UDP header size");

// One's-complement checksum over the 20-byte IPv4 header (header_checksum
// field must be zero on entry). Returns the value in network byte order.
inline uint16_t ip_checksum(const Ipv4Header& hdr) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(&hdr);
  uint32_t sum = 0;
  for (size_t offset = 0; offset < kIpHdr; offset += sizeof(uint16_t)) {
    uint16_t word;
    std::memcpy(&word, bytes + offset, sizeof(word));
    sum += word;
  }
  while (sum >> 16) {
    sum = (sum & 0xFFFF) + (sum >> 16);
  }
  return static_cast<uint16_t>(~sum);
}

// Returns zero without writing output if the IPv4 total length cannot represent the payload.
inline size_t build_udp_frame(const uint8_t src_mac[6], const uint8_t dst_mac[6], uint32_t src_ip,
                              uint32_t dst_ip, uint16_t src_port, uint16_t dst_port,
                              const uint8_t* payload, size_t payload_len, uint8_t* out) {
  if (payload_len > UINT16_MAX - kIpHdr - kUdpHdr) return 0;

  auto* eth = reinterpret_cast<EthHeader*>(out);
  std::memcpy(eth->dst_mac, dst_mac, 6);
  std::memcpy(eth->src_mac, src_mac, 6);
  eth->ethertype = htons(kEtherTypeIpv4);

  auto* ip = reinterpret_cast<Ipv4Header*>(out + kEthHdr);
  ip->version_ihl = 0x45;
  ip->dscp_ecn = 0;
  ip->total_length = htons(static_cast<uint16_t>(kIpHdr + kUdpHdr + payload_len));
  ip->identification = 0;
  ip->flags_fragment = htons(0x4000);  // Don't Fragment
  ip->ttl = 64;
  ip->protocol = kIpProtoUdp;
  ip->header_checksum = 0;
  ip->src_ip = src_ip;
  ip->dst_ip = dst_ip;
  ip->header_checksum = ip_checksum(*ip);

  auto* udp = reinterpret_cast<UdpHeader*>(out + kEthHdr + kIpHdr);
  udp->src_port = htons(src_port);
  udp->dst_port = htons(dst_port);
  udp->length = htons(static_cast<uint16_t>(kUdpHdr + payload_len));
  udp->checksum = 0;  // optional for IPv4

  std::memcpy(out + kHeaders, payload, payload_len);
  return kHeaders + payload_len;
}

}  // namespace isaac::eth_motor
