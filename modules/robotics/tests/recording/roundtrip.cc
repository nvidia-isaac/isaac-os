/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <holoscan/robotics/recording/mcap_logger/mcap_sink.h>
#include <holoscan/robotics/recording/mcap_replayer/decoder.h>
#include <holoscan/robotics/recording/mcap_replayer/mcap_file.h>
#include <holoscan/robotics/schemas/joint.hpp>
#include <holoscan/schema/binary_schema.hpp>
#include <holoscan/schema/schema_package.hpp>

static_assert(__cplusplus >= 202002L, "Installed targets must propagate C++20");

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<std::byte> joint_payload(float position) {
  isaac::JointStateCpuT state;
  state.position = {position, -position};
  state.velocity = {0.25F, -0.25F};
  state.name = {"shoulder", "elbow"};
  state.effort = {2.0F, 3.0F};
  flatbuffers::FlatBufferBuilder builder;
  isaac::FinishJointStateCpuBuffer(builder, isaac::JointStateCpu::Pack(builder, &state));
  const auto bytes = std::as_bytes(std::span(builder.GetBufferPointer(), builder.GetSize()));
  return {bytes.begin(), bytes.end()};
}

void roundtrip(const std::filesystem::path& path) {
  using isaac::os::mcap_logger::McapSink;
  using isaac::os::mcap_logger::McapSinkOptions;
  using isaac::os::mcap_replayer::McapFile;
  using isaac::os::mcap_replayer::ReadResult;
  using isaac::os::mcap_replayer::RecordedMessage;

  constexpr std::array<std::uint64_t, 2> kTimes{1000, 2000};
  const std::array payloads{joint_payload(1.0F), joint_payload(2.0F)};
  const auto& schema = holoscan::binary_schema<isaac::JointStateCpu>();
  const auto name = holoscan::schema_package<isaac::JointStateCpu>().identity().canonical_name;
  {
    McapSink sink(McapSinkOptions{.output_path = path});
    // Reverse write order proves that the installed reader uses recorded log time.
    for (std::size_t i : {1U, 0U}) {
      require(sink.write_flatbuffer_schema("joints", name, schema, kTimes[i], payloads[i]),
              "The installed writer failed to record a joint message.");
    }
  }  // Finalize the summary before the reader opens the file.

  McapFile file = McapFile::open(path);
  const auto channel = file.channel_of("joints");
  require(channel.has_value(), "The recorded joint channel is missing.");
  require(file.channel_ids().size() == 1, "The recording has an unexpected channel count.");
  require(file.topic_of(*channel) == "joints", "The recorded topic name changed.");
  require(file.message_count(*channel) == payloads.size(), "The recorded message count changed.");
  require(file.verify_topic<isaac::JointStateCpu>("joints"),
          "The installed reader rejected the recorded joint schema.");
  require(!file.verify_topic<isaac::JointCommandCpu>("joints"),
          "The installed reader accepted an incompatible command schema.");

  auto decode = isaac::os::mcap_replayer::make_message_builder<isaac::JointStateCpuT>();
  for (std::size_t i = 0; i < payloads.size(); ++i) {
    RecordedMessage message;
    require(file.next(message) == ReadResult::kMessage,
            "The recording ended before both messages.");
    require(message.channel_id == *channel, "The reader returned an unexpected channel.");
    require(message.log_time_ns == kTimes[i], "The reader did not preserve log-time order.");
    require(message.sidecar.empty(), "A plain joint message unexpectedly has a video sidecar.");
    require(std::ranges::equal(message.payload, payloads[i]),
            "The recorded payload bytes changed.");
    flatbuffers::Verifier verifier(reinterpret_cast<const std::uint8_t*>(message.payload.data()),
                                   message.payload.size());
    require(isaac::VerifyJointStateCpuBuffer(verifier), "The recorded joint payload is invalid.");
    auto decoded = decode(message.payload, {}, message.log_time_ns);
    require(decoded.has_value(), "The installed decoder could not materialize a joint state.");
    const auto* state =
        dynamic_cast<const isaac::os::mcap_replayer::FlatbufferMessage<isaac::JointStateCpuT>*>(
            decoded->get());
    require(state != nullptr, "The installed decoder returned the wrong message type.");
    require(state->log_time_ns == kTimes[i], "The decoded message lost its log time.");
    require(state->value.position ==
                    std::vector<float>{static_cast<float>(i + 1), -static_cast<float>(i + 1)} &&
                state->value.velocity == std::vector<float>{0.25F, -0.25F} &&
                state->value.name == std::vector<std::string>{"shoulder", "elbow"} &&
                state->value.effort == std::vector<float>{2.0F, 3.0F},
            "The decoded joint state differs from the source values.");
    require(!decode(message.payload.first(4), {}, message.log_time_ns),
            "The installed decoder accepted a truncated joint payload.");
  }
  RecordedMessage message;
  require(file.next(message) == ReadResult::kEnd, "The recording has extra messages.");
  require(file.next(message) == ReadResult::kEnd, "A finite recording unexpectedly restarted.");
  require(file.read_problem().empty(), "The reader reported a damaged recording.");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Pass a new output file path for the recording test.\n";
    return 1;
  }
  const std::filesystem::path path(argv[1]);
  if (std::filesystem::exists(path)) {
    std::cerr << "The recording test will not replace an existing file: " << path << '\n';
    return 1;
  }
  int result = 0;
  try {
    roundtrip(path);
  } catch (const std::exception& error) {
    std::cerr << "Recording roundtrip failed: " << error.what() << '\n';
    result = 1;
  }
  std::error_code error;
  std::filesystem::remove(path, error);
  if (error) {
    std::cerr << "The recording test could not remove " << path << ": " << error.message() << '\n';
    return 1;
  }
  return result;
}
