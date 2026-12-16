/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Implements the fixed BF16 GEMM load and records its execution and publication times.

#include "gpu_contention_op.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <sstream>

#include <cuda_bf16.h>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "controller_cuda.hpp"

namespace isaac::os::ops {
namespace {
void blas_check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("The GPU contention workload failed: " +
                             std::string(cublasGetStatusString(status)));
}
}  // namespace

using namespace isaac::os::mixed_criticality;
// Input fingerprints are for workload identification, not cryptographic verification.
inline std::string fingerprint(std::span<const std::byte> data) {
  uint64_t hash = 14695981039346656037ULL;
  for (const auto byte : data) {
    hash ^= std::to_integer<unsigned char>(byte);
    hash *= 1099511628211ULL;
  }
  std::ostringstream out;
  out << std::hex << hash;
  return out.str();
}
// MR !719 e82bbad: BF16 GEMMs / FP32 accumulation, calibrated to 50 ms on 8 SMs.
class GpuContentionOp::Matrix {
  static constexpr int N = 4096, K = 30;
  __nv_bfloat16 *a = nullptr, *b = nullptr, *c = nullptr, *samples = nullptr;
  cublasHandle_t handle = nullptr;
  cudaStream_t own_stream = nullptr;
  std::array<double, 8> expected{};
  const std::array<std::pair<int, int>, 8> points{{{0, 0},
                                                   {0, N - 1},
                                                   {N - 1, 0},
                                                   {N - 1, N - 1},
                                                   {N / 2, N / 2},
                                                   {N / 3, 2 * N / 3},
                                                   {2 * N / 3, N / 3},
                                                   {N / 2, 0}}};

 public:
  void initialize(Shared& state) {
    const size_t bytes = size_t(N) * N * sizeof(__nv_bfloat16);
    std::vector<__nv_bfloat16> ha(size_t(N) * N), hb(ha.size());
    std::mt19937 generator{0};
    std::uniform_real_distribution<float> values{-1.0F, 1.0F};
    for (auto& v : ha) v = __float2bfloat16(values(generator));
    const float scale = 1.0F / std::sqrt(float(N));
    for (auto& v : hb) v = __float2bfloat16(values(generator) * scale);
    for (size_t i = 0; i < 8; ++i) {
      auto [r, col] = points[i];
      for (int k = 0; k < N; ++k)
        expected[i] += double(__bfloat162float(ha[r + k * N])) * __bfloat162float(hb[k + col * N]);
    }
    state.hash_a = fingerprint(std::as_bytes(std::span{ha}));
    state.hash_b = fingerprint(std::as_bytes(std::span{hb}));
    state.matrix_expected = expected;
    cuda_check(cudaMalloc(&a, bytes), "Allocating GPU input matrix A");
    cuda_check(cudaMalloc(&b, bytes), "Allocating GPU input matrix B");
    cuda_check(cudaMalloc(&c, bytes), "Allocating the GPU output matrix");
    cuda_check(cudaMallocHost(&samples, 8 * sizeof(__nv_bfloat16)),
               "Allocating pinned validation samples");
    cuda_check(cudaMemcpy(a, ha.data(), bytes, cudaMemcpyHostToDevice),
               "Copying matrix A to the GPU");
    cuda_check(cudaMemcpy(b, hb.data(), bytes, cudaMemcpyHostToDevice),
               "Copying matrix B to the GPU");
    cuda_check(cudaMemset(c, 0, bytes), "Clearing the GPU output matrix");
    blas_check(cublasCreate(&handle));
    cuda_check(cudaStreamCreateWithFlags(&own_stream, cudaStreamNonBlocking),
               "Creating the GPU workload stream");
    unsigned flags = 0;
    cuda_check(cudaStreamGetFlags(own_stream, &flags), "Reading the GPU workload stream flags");
    if (!(flags & cudaStreamNonBlocking))
      throw std::runtime_error("The GPU workload requires a nonblocking CUDA stream.");
  }
  ~Matrix() {
    if (handle) cublasDestroy(handle);
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    cudaFreeHost(samples);
    if (own_stream) cudaStreamDestroy(own_stream);
  }
  double execute(cudaStream_t stream, Shared* state = nullptr, uint64_t* completed = nullptr) {
    if (!stream) stream = own_stream;
    try {
      blas_check(cublasSetStream(handle, stream));
      const float alpha = 1, beta = 0;
      for (int gemm = 0; gemm < K; ++gemm)
        blas_check(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, a, CUDA_R_16BF,
                                N, b, CUDA_R_16BF, N, &beta, c, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
      for (size_t i = 0; i < 8; ++i) {
        auto [r, col] = points[i];
        cuda_check(cudaMemcpyAsync(samples + i, c + r + N * col, sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream),
                   "Copying a GPU validation sample to the host");
      }
      cuda_check(cudaStreamSynchronize(stream),
                 "Waiting for the GPU workload and validation samples");
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream));
      throw;
    }
    if (completed && state) *completed = state->now();
    double worst = 0;
    for (size_t i = 0; i < 8; ++i) {
      const double actual = __bfloat162float(samples[i]);
      double error = std::abs(actual - expected[i]);
      worst = std::max(worst, error);
      const double tolerance = 1e-3 + 1e-2 * std::abs(expected[i]);
      if (!std::isfinite(actual) || error > tolerance)
        throw std::runtime_error("BF16 matrix sample " + std::to_string(i) + " was " +
                                 std::to_string(actual) + ". Expected " +
                                 std::to_string(expected[i]) + " within a tolerance of " +
                                 std::to_string(tolerance) + ".");
    }
    return worst;
  }
};
GpuContentionOp::GpuContentionOp(SharedHandle state) : s(state.get()) {}

GpuContentionOp::~GpuContentionOp() = default;

holoscan::LifecycleStatus GpuContentionOp::begin(holoscan::LifecycleContext& ctx) noexcept {
  try {
    if (s.scenario == "shared" || s.scenario == "isolated") {
      auto workload = std::make_unique<Matrix>();
      workload->initialize(s);
      matrix = std::move(workload);
    } else {
      s.load_ready.store(true);
    }
    return holoscan::LifecycleStatus::kOk;
  } catch (const std::exception& e) {
    ctx.report_error(holoscan::ErrorCode::kFailure, e.what());
    s.failed.store(true);
    return holoscan::LifecycleStatus::kFatalFailure;
  }
}

holoscan::LifecycleStatus GpuContentionOp::end(holoscan::LifecycleContext&) noexcept {
  matrix.reset();
  return holoscan::LifecycleStatus::kOk;
}

void GpuContentionOp::setup(holoscan::OperatorSpec& spec) {
  spec.lifecycle()
      .stage(holoscan::LifecycleStage::kStart, &GpuContentionOp::begin)
      .stage(holoscan::LifecycleStage::kStop, &GpuContentionOp::end);
}

holoscan::Contract GpuContentionOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnClock{.period = std::chrono::nanoseconds{76923076},
                              .tick_policy = holoscan::ClockTickPolicy::kCoalesceLateTicks});
  return c;
}

holoscan::expected<void, holoscan::Error> GpuContentionOp::compute(
    holoscan::ExecutionContext& ctx) {
  if (matrix && !warmed) {
    try {
      auto stream = ctx.cuda_stream().get();
      if (s.scenario == "isolated") verify_green_stream(stream, s.config.load_sms, "load");
      // The assigned stream becomes available in compute. Complete warmup before
      // the main thread starts the standalone clock or allows observer traffic.
      for (int i = 0; i < 3; ++i) matrix->execute(stream);
      warmed = true;
      s.load_ready.store(true);
      return {};
    } catch (...) {
      s.failed.store(true);
      throw;
    }
  }
  uint64_t start = s.now(), scheduled = ctx.activation_time().timestamp_ns;
  if (!epoch) epoch = scheduled;
  auto next = s.s2_count + 1;
  if (next >= s.supervisors.size())
    throw std::runtime_error("GPU workload timing records are full. Stored " +
                             std::to_string(next - 1) + " of " +
                             std::to_string(s.supervisors.size() - 1) + " records.");
  auto& j = s.supervisors[next];
  j.start = start;
  j.scheduled = scheduled;
  auto slot = (scheduled - epoch) / 76923076;
  j.skipped = slot > last_slot ? slot - last_slot - 1 : 0;
  last_slot = slot;
  if (matrix) {
    if (s.scenario == "isolated" && !ctx.cuda_stream().get())
      throw std::runtime_error("The isolated GPU contention workload requires a CUDA stream.");
    j.deviation = matrix->execute(ctx.cuda_stream().get(), &s, &j.gpu_complete);
  }
  Supervisor v;
  v.version = next;
  v.scheduled = scheduled;
  v.published = j.published = s.now();
  s.s2_count = next;
  if (!s.supervisor.publish(v)) {
    ++s.mailbox_rejected;
    j.published = 0;
  }
  j.end = s.now();
  return {};
}
}  // namespace isaac::os::ops
