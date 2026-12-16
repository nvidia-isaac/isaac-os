/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include "robotics_contract_generated.h"

bool custom_schema_roundtrip() {
  robotics_contract::SnapshotT snapshot;
  snapshot.joints = std::make_unique<isaac::JointStateCpuT>();
  snapshot.joints->position = {1.0F};
  snapshot.joints->velocity = {2.0F};
  flatbuffers::FlatBufferBuilder builder;
  const auto packed = robotics_contract::Snapshot::Pack(builder, &snapshot);
  robotics_contract::FinishSnapshotBuffer(builder, packed);
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  if (!robotics_contract::VerifySnapshotBuffer(verifier)) return false;
  const auto* restored = robotics_contract::GetSnapshot(builder.GetBufferPointer());
  return restored->joints()->position()->Get(0) == 1.0F &&
         restored->joints()->velocity()->Get(0) == 2.0F;
}
