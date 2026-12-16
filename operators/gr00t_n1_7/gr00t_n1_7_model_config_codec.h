/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_OPERATORS_GR00T_N1_7_GR00T_N1_7_MODEL_CONFIG_CODEC_H
#define ISAAC_OS_OPERATORS_GR00T_N1_7_GR00T_N1_7_MODEL_CONFIG_CODEC_H

#include <string>
#include <tl/expected.hpp>
#include <tuple>

#include <holoscan/config/codec.hpp>
#include <holoscan/params/config.hpp>

#include "common/tensorrt_engine/tensorrt_engine.h"
#include "operators/gr00t_n1_7/gr00t_n1_7_fused_op.h"

// Keep precision names in YAML while passing the enum to TensorRT.
template <>
struct holoscan::config::ConfigCodec<isaac::TensorRTPrecision> {
  static ConfigResult<isaac::TensorRTPrecision> decode(ConfigView view, const DecodeOptions&,
                                                       DecodeContext& context) {
    const auto name = view.try_as_string();
    if (!name) return tl::make_unexpected(name.error());
    if (*name == "fp32") return isaac::TensorRTPrecision::kFp32;
    if (*name == "bf16") return isaac::TensorRTPrecision::kBf16;
    return tl::make_unexpected(ConfigError::make(ConfigErrorCode::kUnsupportedValue,
                                                 "Model precision must be fp32 or bf16.",
                                                 context.path()));
  }

  static ConfigResult<ConfigValue> encode(isaac::TensorRTPrecision precision,
                                          const EncodeOptions& options, EncodeContext& context) {
    switch (precision) {
      case isaac::TensorRTPrecision::kFp32:
        return ConfigCodec<std::string>::encode("fp32", options, context);
      case isaac::TensorRTPrecision::kBf16:
        return ConfigCodec<std::string>::encode("bf16", options, context);
    }
    return tl::make_unexpected(ConfigError::make(ConfigErrorCode::kInvalidArgument,
                                                 "Model precision must be fp32 or bf16.",
                                                 context.path()));
  }
};

// A model is only a nested YAML value, so define its fields directly; precision may be omitted.
template <>
struct holoscan::config::ConfigCodec<isaac::os::ops::Gr00tN17Model>
    : holoscan::config::ObjectCodec<isaac::os::ops::Gr00tN17Model> {
  static constexpr auto fields = std::tuple{
      object_field("path", &isaac::os::ops::Gr00tN17Model::path),
      object_field("inputs", &isaac::os::ops::Gr00tN17Model::inputs),
      object_field("outputs", &isaac::os::ops::Gr00tN17Model::outputs),
      defaulted_object_field("precision", &isaac::os::ops::Gr00tN17Model::precision),
  };
};

// Inference parameters have an HSDK parameter schema, so reuse it and require every field.
template <>
struct holoscan::config::ConfigCodec<isaac::os::ops::Gr00tN17InferenceParams>
    : holoscan::params::RequiredParamSchemaCodec<isaac::os::ops::Gr00tN17InferenceParams> {};

static_assert(holoscan::config::ConfigCodable<isaac::os::ops::Gr00tN17Model>);
static_assert(holoscan::config::ConfigCodable<isaac::os::ops::Gr00tN17InferenceParams>);

#endif  // ISAAC_OS_OPERATORS_GR00T_N1_7_GR00T_N1_7_MODEL_CONFIG_CODEC_H
