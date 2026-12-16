/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Checks the shared packet format and basic observer reply matching.
// Verifies frame round trips, rejection of malformed or wrong-run packets, and
// handling of duplicate replies and commands for sensor ticks that were not sent.

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "applications/robot_control_benchmark_mixed_criticality/observer_logic.hpp"
namespace {
void test_packet_validation() {
  using namespace isaac::os::mixed_criticality;
  Packet source;
  source.run = 42;
  source.tick = 7;
  source.sequence = 3;
  source.q = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7};
  for (bool command : {false, true}) {
    std::array<uint8_t, command_bytes> bytes{};
    const auto size = command ? command_bytes : state_bytes;
    encode(source, command, bytes.data());
    Packet result;
    assert(decode(bytes.data(), size, command, source.run, result));
    assert(result.q == source.q);
    assert(!decode(bytes.data(), size - 1, command, source.run, result));
    assert(!decode(bytes.data(), size, command, source.run + 1, result));
    auto invalid = source;
    invalid.q[6] = std::numeric_limits<double>::quiet_NaN();
    encode(invalid, command, bytes.data());
    assert(!decode(bytes.data(), size, command, source.run, result));
  }
  std::array<uint8_t, command_bytes> bytes{};
  Packet result;
  encode(source, true, bytes.data());
  bytes[80] ^= 1;  // Reject a command whose motor packet disagrees with its joint value.
  assert(!decode(bytes.data(), command_bytes, true, source.run, result));
  source.applied = 1;
  encode(source, true, bytes.data());
  assert(!decode(bytes.data(), command_bytes, true, source.run, result));
  encode(source, false, bytes.data());
  assert(!decode(bytes.data(), state_bytes, false, source.run, result));
  source.flags = 1;
  encode(source, false, bytes.data());
  assert(decode(bytes.data(), state_bytes, false, source.run, result));
}
void test_command_joint_range() {
  using namespace isaac::os::mixed_criticality;
  Packet source;
  source.run = 42;
  source.tick = 7;
  source.sequence = 3;
  Packet result;
  std::array<uint8_t, command_bytes> bytes{};
  constexpr double float_max = std::numeric_limits<float>::max();
  for (int sign : {-1, 1}) {
    source.q.fill(sign * float_max);
    encode(source, true, bytes.data());
    assert(decode(bytes.data(), command_bytes, true, source.run, result));
    assert(result.q == source.q);
    // The next double outside the float range rounds back to the same motor bytes.
    const double outside =
        std::nextafter(sign * float_max, sign * std::numeric_limits<double>::infinity());
    put(bytes.data() + 136, std::bit_cast<uint64_t>(outside), 8);
    assert(!decode(bytes.data(), command_bytes, true, source.run, result));

    const double largest = sign * std::numeric_limits<double>::max();
    source.q.fill(largest);
    encode(source, false, bytes.data());
    assert(decode(bytes.data(), state_bytes, false, source.run, result));
    assert(result.q == source.q);

    source.q.fill(0);
    encode(source, true, bytes.data());
    // Construct an oversized incoming command without converting double to float.
    put(bytes.data() + 136 + 8 * 6, std::bit_cast<uint64_t>(largest), 8);
    isaac::os::benchmark::encode_joint_packet(bytes.data() + 80 + 8 * 6, 6,
                                              sign * std::numeric_limits<float>::infinity());
    assert(!decode(bytes.data(), command_bytes, true, source.run, result));
  }
}
}  // namespace

int main() {
  test_packet_validation();
  test_command_joint_range();
  using namespace isaac::os::mixed_criticality;
  Network network;
  inet_pton(AF_INET, "198.18.0.1", &network.controller_ip);
  inet_pton(AF_INET, "198.18.0.2", &network.observer_ip);
  network.controller_mac = mac_address("02:00:00:00:00:01");
  network.observer_mac = mac_address("02:00:00:00:00:02");
  Packet source;
  source.run = 1;
  source.tick = 1;
  source.sequence = 1;
  alignas(uint16_t) uint8_t bytes[256];
  Packet decoded;
  auto count = frame(source, false, bytes, network);
  assert(count == 178 && parse(bytes, count, false, 1, decoded, network));
  alignas(uint16_t) uint8_t unaligned[257];
  assert(frame(source, false, unaligned + 1, network) == count);
  assert(std::memcmp(bytes, unaligned + 1, count) == 0);
  assert(!parse(bytes, count, false, 2, decoded, network));
  bytes[42] ^= 1;
  assert(!parse(bytes, count, false, 1, decoded, network));
  count = frame(source, true, bytes, network);
  assert(count == 234 && parse(bytes, count, true, 1, decoded, network));
  // Validate the IPv4 total-length boundary independently of the benchmark packet size.
  using isaac::eth_motor::build_udp_frame;
  constexpr size_t max_payload = UINT16_MAX - isaac::eth_motor::kIpHdr - isaac::eth_motor::kUdpHdr;
  const std::vector<uint8_t> payload(max_payload + 1, 0x5a);
  const std::vector<uint8_t> untouched(isaac::eth_motor::kHeaders + payload.size(), 0x33);
  auto frame_buffer = untouched;
  const auto build = [&](size_t length) {
    return build_udp_frame(network.observer_mac.data(), network.controller_mac.data(),
                           network.observer_ip, network.controller_ip, network.port, network.port,
                           payload.data(), length, frame_buffer.data());
  };
  assert(build(max_payload + 1) == 0 && frame_buffer == untouched);
  assert(build(max_payload) == isaac::eth_motor::kHeaders + max_payload);
  assert(frame_buffer[16] == 0xff && frame_buffer[17] == 0xff);
  assert(frame_buffer[frame_buffer.size() - 2] == 0x5a && frame_buffer.back() == 0x33);

  std::vector<TickRecord> ledger(3);
  ledger[1].sent = true;
  ledger[1].sequence = 1;
  ReplyState replies(ledger, source);
  assert(replies.receive(decoded, 100));
  assert(!replies.receive(decoded, 101) && replies.duplicates == 1);
  decoded.tick = 2;
  assert(!replies.receive(decoded, 102) && replies.invalid == 1);
}
