/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tensor_frame_generated.h>

#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <holoscan/robotics/recording/schema/tensor_dtype.h>

static_assert(__cplusplus >= 202002L, "Installed targets must propagate C++20");
static_assert(isaac::mcap_logger::TensorDType_UInt8 == 0);
static_assert(isaac::mcap_logger::TensorDType_Float32 == 6);
static_assert(isaac::mcap_logger::TensorDType_Float64 == 7);

int main() {
  namespace format = isaac::mcap_logger;
  namespace adapters = isaac::os::mcap_logger;
  const auto dtype = adapters::ToTensorDType(DLDataType{kDLUInt, 8U, 1U});
  const auto restored = adapters::FromTensorDType(format::TensorDType_UInt8);
  if (dtype != format::TensorDType_UInt8 || !restored || restored->code != kDLUInt ||
      restored->bits != 8 || restored->lanes != 1 ||
      adapters::ToTensorDType(DLDataType{kDLFloat, 16U, 1U})) {
    std::cerr << "The installed recording format changed tensor type conversion.\n";
    return 1;
  }

  flatbuffers::FlatBufferBuilder builder;
  const auto shape = builder.CreateVector(std::vector<std::uint32_t>{2});
  const auto data = builder.CreateVector(std::vector<std::uint8_t>{7, 9});
  const auto entry = format::CreateTensorEntry(builder, shape, *dtype, data);
  const auto entries = builder.CreateVector(std::vector{entry});
  format::FinishTensorFrameBuffer(builder, format::CreateTensorFrame(builder, entries));
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  if (std::string_view(format::TensorFrameIdentifier()) != "ISTF" ||
      !format::TensorFrameBufferHasIdentifier(builder.GetBufferPointer()) ||
      !format::VerifyTensorFrameBuffer(verifier)) {
    std::cerr << "The installed recording format produced an invalid tensor envelope.\n";
    return 1;
  }
  const auto* frame = format::GetTensorFrame(builder.GetBufferPointer());
  const auto* tensor = frame->tensors()->Get(0);
  if (frame->tensors()->size() != 1 || tensor->dtype() != *dtype || tensor->shape()->size() != 1 ||
      tensor->shape()->Get(0) != 2 || tensor->data()->size() != 2 || tensor->data()->Get(0) != 7 ||
      tensor->data()->Get(1) != 9) {
    std::cerr << "The installed recording format did not preserve the tensor envelope.\n";
    return 1;
  }
  return 0;
}
