/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Checks CUDA errors and verifies the controller and load stream allocations.

#pragma once

#include <iostream>
#include <stdexcept>
#include <string>

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace isaac::os::ops {
inline void cuda_check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + " failed (" + cudaGetErrorString(error) +
                             ").");
}
inline void verify_green_stream(cudaStream_t stream, unsigned expected, const char* name) {
  const auto stream_name = std::string(name) + " CUDA stream";
  const auto requested = std::to_string(expected) + " SMs";
  const auto check_driver = [&](CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* detail = nullptr;
    cuGetErrorString(result, &detail);
    throw std::runtime_error(std::string(operation) + " failed for the " + stream_name +
                             " requested with " + requested + " (" +
                             (detail ? detail : std::to_string(result)) + ").");
  };
  if (!stream)
    throw std::runtime_error("The " + stream_name + " requested with " + requested +
                             " is missing.");
  CUgreenCtx green{};
  check_driver(cuStreamGetGreenCtx(reinterpret_cast<CUstream>(stream), &green),
               "Green Context lookup");
  if (!green)
    throw std::runtime_error("The " + stream_name + " has no Green Context. Requested " +
                             requested + ".");
  CUdevResource actual{};
  check_driver(cuGreenCtxGetDevResource(green, &actual, CU_DEV_RESOURCE_TYPE_SM),
               "Green Context SM count readback");
  if (actual.sm.smCount != expected)
    throw std::runtime_error("The " + stream_name + " has " + std::to_string(actual.sm.smCount) +
                             " SMs. Requested " + requested + ".");
  unsigned flags{};
  cuda_check(cudaStreamGetFlags(stream, &flags), "Reading Green Context stream flags");
  if (!(flags & cudaStreamNonBlocking))
    throw std::runtime_error("The " + stream_name + " must be nonblocking.");
  std::cout << "The " << stream_name << " uses a Green Context with " << actual.sm.smCount
            << " SMs.\n";
}
}  // namespace isaac::os::ops
