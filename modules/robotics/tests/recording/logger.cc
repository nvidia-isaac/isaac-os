/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tensor_frame_bfbs_generated.h>
#include <tensor_frame_generated.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <system_error>

#include <flatbuffers/flatbuffers.h>
#include <holoscan/robotics/recording/mcap_logger/frame_encoder.h>
#include <holoscan/robotics/recording/mcap_logger/mcap_sink.h>

static_assert(__cplusplus >= 202002L, "Installed targets must propagate C++20");

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::exists(argv[1])) {
    std::cerr << "Pass a new output file path for the logger consumer test.\n";
    return 1;
  }
  const std::filesystem::path path(argv[1]);
  int result = 0;
  try {
    // Resolve the compiled codec dependency chain even when this host has no encoder.
    static_cast<void>(isaac::os::mcap_logger::FrameEncoder::hardware_available(0));
    namespace format = isaac::mcap_logger;
    flatbuffers::FlatBufferBuilder builder;
    format::FinishTensorFrameBuffer(builder, format::CreateTensorFrame(builder));
    const auto schema = std::as_bytes(std::span(format::TensorFrameBinarySchema::data(),
                                                format::TensorFrameBinarySchema::size()));
    const auto payload = std::as_bytes(std::span(builder.GetBufferPointer(), builder.GetSize()));
    {
      isaac::os::mcap_logger::McapSink sink({.output_path = path});
      if (!sink.write_flatbuffer_schema("envelope", "isaac.mcap_logger.TensorFrame", schema, 1000,
                                        payload)) {
        throw std::runtime_error("The installed logger could not write a tensor envelope.");
      }
    }
    // Check finalization without linking the replay component or an MCAP reader.
    constexpr std::array<unsigned char, 8> kMagic{0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
    std::array<unsigned char, 8> magic{};
    std::ifstream recording(path, std::ios::binary);
    recording.seekg(-static_cast<std::streamoff>(magic.size()), std::ios::end);
    recording.read(reinterpret_cast<char*>(magic.data()), magic.size());
    if (!recording || magic != kMagic) {
      throw std::runtime_error("The installed logger did not finalize the MCAP file.");
    }
  } catch (const std::exception& error) {
    std::cerr << "Logger consumer failed: " << error.what() << '\n';
    result = 1;
  }
  std::error_code error;
  std::filesystem::remove(path, error);
  if (error) {
    std::cerr << "The logger test could not remove " << path << ": " << error.message() << '\n';
    return 1;
  }
  return result;
}
