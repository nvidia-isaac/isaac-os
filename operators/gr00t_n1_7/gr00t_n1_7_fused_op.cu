/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Disable bitint support in fmt: nvcc cannot parse `_BitInt`. Must precede the header (-> holoscan
// -> fmt) include, same as gr00t_wbc_op.cu.
#define FMT_USE_BITINT 0

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda.h>
#include <holoscan/core/predicate.hpp>
#include <holoscan/logger/logger.hpp>

#include "common/joint_command_chunk_cpu/joint_command_chunk_cpu.h"
#include "common/joint_mapping/joint_mapping.h"
#include "operators/gr00t_n1_7/gr00t_n1_7_fused_op.h"

namespace isaac::os::ops {

namespace {

const std::string kOperatorName{"Gr00tN17FusedOp"};
const holoscan::TensorInputSpec kDeviceImage{
    .representation =
        {
            .memory_kind = holoscan::MemoryKind::kCudaDevice,
            .dtype = DLDataType{kDLUInt, 8U, 1U},
            .rank = 3U,
        },
};

// Destroy a one-time initialization or graph-capture stream on every exit path.
struct StreamGuard {
  cudaStream_t s;
  ~StreamGuard() {
    if (s) cudaStreamDestroy(s);
  }
};

void require_cuda(cudaError_t result, const char* message) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string{message} + ": " + cudaGetErrorString(result));
  }
}

void require_cuda_driver(CUresult result, const char* message) {
  if (result != CUDA_SUCCESS) {
    const char* detail = nullptr;
    cuGetErrorString(result, &detail);
    throw std::runtime_error(std::string{message} + ": " +
                             (detail ? detail : "Unknown CUDA driver error"));
  }
}

cudaStream_t make_capture_stream(cudaStream_t reference) {
  CUcontext cuda_context = nullptr;
  CUgreenCtx green_context = nullptr;
  require_cuda_driver(cuStreamGetCtx_v2(reference, &cuda_context, &green_context),
                      "Unable to identify the inference stream's CUDA context");
  int priority = 0;
  require_cuda(cudaStreamGetPriority(reference, &priority),
               "Unable to read the inference stream's priority");

  StreamGuard capture{nullptr};
  if (green_context) {
    require_cuda_driver(
        cuGreenCtxStreamCreate(&capture.s, green_context, CU_STREAM_NON_BLOCKING, priority),
        "Unable to create a private capture stream in the inference Green Context");
  } else {
    require_cuda_driver(cuCtxPushCurrent(cuda_context),
                        "Unable to activate the inference CUDA context");
    const auto created = cuStreamCreateWithPriority(&capture.s, CU_STREAM_NON_BLOCKING, priority);
    CUcontext popped = nullptr;
    const auto restored = cuCtxPopCurrent(&popped);
    require_cuda_driver(created, "Unable to create a private inference capture stream");
    require_cuda_driver(restored, "Unable to restore the previous CUDA context");
  }
  return std::exchange(capture.s, nullptr);
}

// TensorRT dtype -> element size in bytes; buffers are sized from TRT binding shapes.
const std::unordered_map<nvinfer1::DataType, size_t> kTrtElemBytes = {
    {nvinfer1::DataType::kFLOAT, 4}, {nvinfer1::DataType::kHALF, 2},
    {nvinfer1::DataType::kINT8, 1},  {nvinfer1::DataType::kINT32, 4},
    {nvinfer1::DataType::kINT64, 8},
};
size_t trt_elem_bytes(nvinfer1::DataType dtype) {
  auto it = kTrtElemBytes.find(dtype);
  if (it == kTrtElemBytes.end()) {
    throw std::runtime_error(
        "A model binding uses an unsupported data type (supported: float32, float16, int8, int32, "
        "int64).");
  }
  return it->second;
}

// crop + drop-alpha (keep first 3 channels) + cast-to-float32. src [srcH, srcW, srcC] row-major HWC
// -> dst [cropH, cropW, 3] f32, matching the torch preprocessor's
// slice(0,0,cropH).slice(1,0,cropW).slice(2,0,3).to(float32).
// Templated on the source element type; the fused op instantiates it for uint8 only.
template <typename T>
__global__ void image_prep_kernel(const T* __restrict__ src, float* __restrict__ dst, int src_w,
                                  int src_c, int crop_h, int crop_w) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= crop_w || y >= crop_h) return;
#pragma unroll
  for (int c = 0; c < 3; ++c)
    dst[(y * crop_w + x) * 3 + c] = static_cast<float>(src[(y * src_w + x) * src_c + c]);
}

// Collapse leading unit dims to reach HWC. Returns false if the tensor is not rank-3 after
// collapsing.
bool extract_hwc(const holoscan::Tensor& img, int64_t& h, int64_t& w, int64_t& c) {
  std::vector<int64_t> s = img.shape();
  while (s.size() > 3 && s.front() == 1) s.erase(s.begin());
  if (s.size() != 3) return false;
  h = s[0];
  w = s[1];
  c = s[2];
  return true;
}

bool valid_inference_period(const double seconds) {
  constexpr std::chrono::duration<double> minimum{std::chrono::nanoseconds{1}};
  constexpr std::chrono::duration<double> maximum{std::chrono::nanoseconds::max()};
  const std::chrono::duration<double> period{seconds};
  return period >= minimum && period < maximum;
}

std::chrono::nanoseconds clock_offset(const holoscan::TimePoint time) {
  return std::chrono::nanoseconds{time.timestamp_ns};
}

}  // namespace

bool select_gr00t_n17_frame(const std::chrono::nanoseconds capture_time,
                            const std::chrono::nanoseconds period,
                            std::optional<std::int64_t>& last_period,
                            const bool defer_initial_interval) {
  const auto capture_period = capture_time / period;
  // Compare interval indices to skip missed periods without shifting the cadence.
  if (!last_period) {
    last_period = capture_period;
    return !defer_initial_interval;
  }
  if (capture_period <= *last_period) return false;
  last_period = capture_period;
  return true;
}

holoscan::expected<void, holoscan::Error> validate_gr00t_n17_params(const Gr00tN17Params& config) {
  const auto invalid = [](std::string message) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument, std::move(message)});
  };
  if (config.inference.models.empty()) {
    return invalid("At least one GR00T N1.7 model must be configured.");
  }
  if (config.sdk_joint_order.empty() ||
      config.sdk_joint_order.size() != static_cast<std::size_t>(config.inference.num_joints)) {
    return invalid("The SDK joint order must match the configured joint count.");
  }
  if (config.joint_order.empty() ||
      config.joint_order.size() != static_cast<std::size_t>(config.num_motors)) {
    return invalid("The output joint order must match the configured motor count.");
  }
  if (config.crop_height <= 0 || config.crop_width <= 0 ||
      config.inference.max_action_horizon <= 0 || config.inference.max_state_dim <= 0 ||
      config.inference.chunk_size <= 0 || config.prediction_horizon <= 0) {
    return invalid("GR00T N1.7 dimensions must be positive.");
  }
  if (!valid_inference_period(config.inference_period)) {
    return invalid("The inference period must fit in a positive nanosecond duration.");
  }
  if (!config.trigger_camera.empty() && config.align_observations) {
    return invalid(
        "GR00T N1.7 can infer on camera frames or on aligned observations, not both; choose one.");
  }
  const std::size_t noise_count = static_cast<std::size_t>(config.inference.max_action_horizon) *
                                  static_cast<std::size_t>(config.inference.max_state_dim);
  if (noise_count % 4U != 0U) {
    return invalid("The GR00T N1.7 noise element count must be divisible by four.");
  }
  for (const Gr00tN17Model& model : config.inference.models) {
    if (model.path.empty() || model.inputs.empty() || model.outputs.empty()) {
      return invalid("Each GR00T N1.7 model needs a path plus input and output bindings.");
    }
  }

  return validate_joint_groups(config.sdk_joint_order, config.state_output_spec, config.joint_order,
                               config.input_spec, config.kp, config.kd, "GR00T N1.7");
}

holoscan::expected<void, holoscan::Error> validate_gr00t_n17_inputs(
    const Gr00tN17Params& config, const isaac::JointStateCpuT& state,
    const holoscan::Tensor& input_image) {
  const auto invalid = [](std::string message) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument, std::move(message)});
  };
  if (state.position.size() < config.sdk_joint_order.size()) {
    return invalid("The GR00T N1.7 joint state does not contain every configured SDK joint.");
  }
  const DLDataType dtype = input_image.dtype();
  if (dtype.code != kDLUInt || dtype.bits != 8U || dtype.lanes != 1U ||
      !input_image.is_contiguous() || input_image.data() == nullptr) {
    return invalid("The GR00T N1.7 image must be a packed uint8 Tensor.");
  }
  std::int64_t height{};
  std::int64_t width{};
  std::int64_t channels{};
  if (!extract_hwc(input_image, height, width, channels) || channels < 3 ||
      height < config.crop_height || width < config.crop_width) {
    return invalid("The GR00T N1.7 image does not satisfy the configured HWC crop.");
  }
  return {};
}

Gr00tN17FusedOp::Gr00tN17FusedOp() { views_.push_back(CameraView{.input = &image}); }

Gr00tN17FusedOp::Gr00tN17FusedOp(std::vector<std::string> camera_views) : Gr00tN17FusedOp() {
  if (camera_views.empty()) {
    throw std::invalid_argument("GR00T N1.7 needs at least one named camera view.");
  }
  for (const std::string& view : camera_views) {
    if (view.empty() || std::ranges::count(camera_views, view) != 1) {
      throw std::invalid_argument(
          "Each GR00T N1.7 camera view needs a distinct, non-empty name; '" + view + "' is not.");
    }
  }
  views_.front().name = std::move(camera_views.front());
  for (std::size_t i = 1; i < camera_views.size(); ++i) {
    auto& input =
        auxiliary_inputs_.emplace_back(std::make_unique<holoscan::Input<holoscan::Tensor>>());
    views_.push_back(CameraView{.name = std::move(camera_views[i]), .input = input.get()});
  }
}

const holoscan::Input<holoscan::Tensor>& Gr00tN17FusedOp::camera(std::string_view view) const {
  const auto found = std::ranges::find(views_, view, &CameraView::name);
  if (view.empty() || found == views_.end()) {
    throw std::invalid_argument("The GR00T N1.7 operator has no camera view named '" +
                                std::string{view} + "'.");
  }
  return *found->input;
}

const std::string& Gr00tN17FusedOp::view_name(const CameraView& view) const {
  return view.name.empty() ? params().view_name : view.name;
}

const holoscan::Input<holoscan::Tensor>& Gr00tN17FusedOp::trigger_input() const {
  if (params().trigger_camera.empty() || params().trigger_camera == view_name(views_.front())) {
    return image;
  }
  return camera(params().trigger_camera);
}

void Gr00tN17FusedOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(joint_state, "in_joint_state").queue_depth(1U);
  spec.input(image, "in_image").queue_depth(1U).expects_tensor(kDeviceImage);
  for (const CameraView& view : std::span{views_}.subspan(1)) {
    spec.input(*view.input, "in_image_" + view.name).queue_depth(1U).expects_tensor(kDeviceImage);
  }
  spec.output(action_chunk, "out_action_chunk");
}

holoscan::Contract Gr00tN17FusedOp::contract() const {
  if (!valid_inference_period(params().inference_period)) {
    throw std::runtime_error("The inference period must fit in a positive nanosecond duration.");
  }
  holoscan::Contract contract;
  const auto& trigger = params().align_observations ? image : trigger_input();
  if (params().align_observations) {
    contract.trigger(holoscan::OnAligned{.ports = holoscan::ports(joint_state, image),
                                         .window = std::chrono::nanoseconds{0}});
    contract.input(joint_state, holoscan::Exact{});
  } else {
    contract.trigger(holoscan::OnPredicate{
        .evaluate_on = holoscan::OnInputUpdate{trigger},
        .predicate = holoscan::predicate(
            "inference-cadence",
            holoscan::bind_predicate(*this, &Gr00tN17FusedOp::select_inference_frame)),
        .firing = holoscan::PredicateFiring::kOnEveryTrueEvaluation,
    });
    contract.input(joint_state, holoscan::LatestWithin{.max_age = std::chrono::nanoseconds::max()});
    contract.on_missing(joint_state,
                        holoscan::ReuseLast{.max_age = std::chrono::nanoseconds::max()});
  }
  for (const CameraView& view : views_) {
    if (view.input == &trigger) {
      contract.input(*view.input, holoscan::Exact{});
    } else {
      contract.input(*view.input,
                     holoscan::LatestWithin{.max_age = std::chrono::nanoseconds::max()});
      contract.on_missing(*view.input,
                          holoscan::ReuseLast{.max_age = std::chrono::nanoseconds::max()});
    }
  }
  return contract;
}

bool Gr00tN17FusedOp::is_new_camera_period(
    const std::chrono::nanoseconds capture_time) const noexcept {
  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(params().inference_period));
  const std::chrono::nanoseconds accepted{last_observation_time_ns_.load()};
  return capture_time >= std::chrono::nanoseconds::zero() &&
         (accepted < std::chrono::nanoseconds::zero() || capture_time / period > accepted / period);
}

bool Gr00tN17FusedOp::select_inference_frame(
    const holoscan::PredicateEvaluationContext&,
    const holoscan::PredicateInputView<holoscan::Tensor>& frame) const noexcept {
  const auto captured = frame.sample().metadata.capture_time();
  // Only a successful prediction advances the watermark.
  return captured.valid() && is_new_camera_period(clock_offset(captured));
}

// TensorRT plumbing uses fixed staging buffers for CUDA Graph replay.

void Gr00tN17FusedOp::load_engines() {
  model_entries_.clear();
  for (std::size_t index = 0; index < params().inference.models.size(); ++index) {
    const Gr00tN17Model& configured = params().inference.models[index];
    ModelEntry model;
    model.path = configured.path;

    const std::string log_prefix =
        "GR00T N1.7 fused '" + kOperatorName + "', model at index " + std::to_string(index);
    auto result = isaac::TensorRTEngine::create(log_prefix, model.path, configured.precision);
    if (!result) throw result.error();
    model.engine = std::move(*result);
    model.input_symbols.insert(configured.inputs.begin(), configured.inputs.end());
    model.output_symbols.insert(configured.outputs.begin(), configured.outputs.end());
    model_entries_.push_back(std::move(model));
  }
}

void Gr00tN17FusedOp::resolve_and_alloc_intermediates() {
  // Any symbol that is neither an operator input ref (input.*) nor an operator output ref
  // (output.*) is an intermediate or noise buffer that this op cudaMalloc's directly.
  const auto needs_alloc = [](const std::string& sym) {
    if (sym.starts_with("input.")) return false;
    if (sym.starts_with("output.")) return false;
    return true;
  };

  const auto alloc_for_output_binding = [&](size_t engine_idx, const std::string& binding_name,
                                            const std::string& symbol) {
    auto& trt_engine = model_entries_[engine_idx].engine->engine();
    const std::string& path = model_entries_[engine_idx].path;

    bool found = false;
    for (int32_t t = 0; t < trt_engine.getNbIOTensors(); ++t) {
      if (std::string(trt_engine.getIOTensorName(t)) == binding_name) {
        found = true;
        if (trt_engine.getTensorIOMode(binding_name.c_str()) != nvinfer1::TensorIOMode::kOUTPUT) {
          throw std::runtime_error("Model file '" + path + "' does not provide '" + binding_name +
                                   "' as an output. Fix the \"outputs\" map for this model.");
        }
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("Model file '" + path + "' does not contain a tensor named '" +
                               binding_name + "'. Fix the \"outputs\" map for this model.");
    }

    const auto dims = trt_engine.getTensorShape(binding_name.c_str());
    size_t n_elems = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      if (dims.d[d] < 0) {
        throw std::runtime_error("Model file '" + path + "' uses a variable-sized output '" +
                                 binding_name + "'; CUDA-graph replay requires static shapes.");
      }
      n_elems *= static_cast<size_t>(dims.d[d]);
    }

    IntermediateBuffer buf;
    buf.bytes = n_elems * trt_elem_bytes(trt_engine.getTensorDataType(binding_name.c_str()));
    if (cudaMalloc(&buf.ptr, buf.bytes) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not reserve GPU memory for intermediate data '" + symbol +
                               "'.");
    }
    intermediate_buffers_[symbol] = buf;
  };

  // Phase 1: allocate intermediates written by OUTPUT bindings (stage.*, _unused_*).
  for (size_t i = 0; i < model_entries_.size(); ++i) {
    for (const auto& [binding_name, symbol] : model_entries_[i].output_symbols) {
      if (!needs_alloc(symbol)) continue;
      if (intermediate_buffers_.count(symbol)) continue;
      alloc_for_output_binding(i, binding_name, symbol);
    }
  }

  // Phase 2: validate INPUT bindings - every intermediate must be produced by an earlier model, or
  // be noise.* (allocated explicitly in initialize()).
  for (size_t i = 0; i < model_entries_.size(); ++i) {
    for (const auto& [binding_name, symbol] : model_entries_[i].input_symbols) {
      if (!needs_alloc(symbol)) continue;
      if (symbol.starts_with("noise.")) continue;
      if (!intermediate_buffers_.count(symbol)) {
        throw std::runtime_error("Model file '" + model_entries_[i].path + "' needs input '" +
                                 binding_name +
                                 "', but no earlier model or application input provides it.");
      }
    }
  }

  // Phase 3: stable staging buffers for the captured graph. Operator inputs (input.*) and outputs
  // (output.*) arrive/leave on per-tick messages; the de-torched pre/post write/read these fixed
  // buffers, and a captured graph binds them by address.
  for (size_t i = 0; i < model_entries_.size(); ++i) {
    for (const auto& [binding_name, symbol] : model_entries_[i].input_symbols) {
      if (symbol.starts_with("input.") && !input_staging_.count(symbol)) {
        alloc_staging(i, binding_name, symbol, input_staging_);
      }
    }
    for (const auto& [binding_name, symbol] : model_entries_[i].output_symbols) {
      if (symbol.starts_with("output.") && !output_staging_.count(symbol)) {
        alloc_staging(i, binding_name, symbol, output_staging_);
      }
    }
  }
}

void Gr00tN17FusedOp::alloc_staging(size_t engine_idx, const std::string& binding_name,
                                    const std::string& symbol,
                                    std::unordered_map<std::string, IntermediateBuffer>& target) {
  auto& trt_engine = model_entries_[engine_idx].engine->engine();
  const std::string& path = model_entries_[engine_idx].path;
  const auto dims = trt_engine.getTensorShape(binding_name.c_str());
  size_t n_elems = 1;
  for (int d = 0; d < dims.nbDims; ++d) {
    if (dims.d[d] < 0) {
      throw std::runtime_error("Model file '" + path + "' uses a variable-sized binding '" +
                               binding_name + "'; CUDA-graph replay requires static shapes.");
    }
    n_elems *= static_cast<size_t>(dims.d[d]);
  }
  IntermediateBuffer buf;
  buf.bytes = n_elems * trt_elem_bytes(trt_engine.getTensorDataType(binding_name.c_str()));
  if (cudaMalloc(&buf.ptr, buf.bytes) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not reserve GPU memory for model data '" + symbol + "'.");
  }
  target[symbol] = buf;
}

void* Gr00tN17FusedOp::resolve_symbol_fixed(const std::string& symbol) const {
  if (symbol.starts_with("input.")) {
    auto it = input_staging_.find(symbol);
    if (it == input_staging_.end()) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' has no prepared input buffer for '" + symbol + "'.");
    }
    return it->second.ptr;
  }
  if (symbol.starts_with("output.")) {
    auto it = output_staging_.find(symbol);
    if (it == output_staging_.end()) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' has no prepared output buffer for '" + symbol + "'.");
    }
    return it->second.ptr;
  }
  auto it = intermediate_buffers_.find(symbol);
  if (it == intermediate_buffers_.end()) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' has no prepared buffer for intermediate data '" + symbol + "'.");
  }
  return it->second.ptr;
}

void Gr00tN17FusedOp::run_inference_chain_fixed(cudaStream_t stream) {
  for (const auto& model : model_entries_) {
    auto& ctx = model.engine->context();
    for (const auto& [binding, sym] : model.input_symbols) {
      if (!ctx.setTensorAddress(binding.c_str(), resolve_symbol_fixed(sym))) {
        throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                                 "' could not prepare model input '" + binding + "' in file '" +
                                 model.path + "'.");
      }
    }
    for (const auto& [binding, sym] : model.output_symbols) {
      if (!ctx.setTensorAddress(binding.c_str(), resolve_symbol_fixed(sym))) {
        throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                                 "' could not prepare model output '" + binding + "' in file '" +
                                 model.path + "'.");
      }
    }
    if (!ctx.enqueueV3(stream)) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' could not run model file '" +
                               model.path + "'. Check preceding TensorRT messages for details.");
    }
  }
}

void Gr00tN17FusedOp::sample_noise(void* dst, cudaStream_t stream) {
  // No per-tick reseed: the generator is seeded once in initialize(); each curandGenerateNormal
  // advances its sequence, producing fresh Gaussian noise without re-running curandGenerateSeeds
  // (which device-syncs). Called OUTSIDE the graph (curand is not capturable), stream-ordered
  // before the launch so action_head reads it from the fixed noise.initial buffer.
  if (curandSetStream(curand_gen_, stream) != CURAND_STATUS_SUCCESS) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not prepare GPU work for inference noise.");
  }
  const size_t n_floats = static_cast<size_t>(params().inference.max_action_horizon) *
                          static_cast<size_t>(params().inference.max_state_dim);
  if (curandGenerateNormal(curand_gen_, static_cast<float*>(dst), n_floats, /*mean=*/0.0f,
                           /*stddev=*/1.0f) != CURAND_STATUS_SUCCESS) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not generate inference noise.");
  }
}

void Gr00tN17FusedOp::start() {
  last_aligned_period_.reset();
  last_observation_time_ns_.store(-1);
  if (const auto valid = validate_gr00t_n17_params(params()); !valid) {
    throw std::runtime_error(valid.error().message);
  }

  if (cudaEventCreateWithFlags(&completion_event_, cudaEventDisableTiming) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not create the GPU completion event.");
  }

  load_engines();
  resolve_and_alloc_intermediates();

  // Noise buffer plus seed-once cuRAND warmup.
  if (!intermediate_buffers_.count("noise.initial")) {
    const size_t noise_bytes = static_cast<size_t>(params().inference.max_action_horizon) *
                               static_cast<size_t>(params().inference.max_state_dim) *
                               sizeof(float);
    IntermediateBuffer buf;
    buf.bytes = noise_bytes;
    if (cudaMalloc(&buf.ptr, noise_bytes) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not reserve GPU memory for inference noise.");
    }
    intermediate_buffers_["noise.initial"] = buf;
  }
  if (curandCreateGenerator(&curand_gen_, CURAND_RNG_PSEUDO_DEFAULT) != CURAND_STATUS_SUCCESS) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not initialize the inference random-number generator.");
  }
  // Seed EXACTLY ONCE. Reseeding per tick would re-run curandGenerateSeeds, a device-wide sync.
  uint64_t seed = params().inference.noise_seed;
  if (seed == 0) {
    seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  }
  if (curandSetPseudoRandomGeneratorSeed(curand_gen_, seed) != CURAND_STATUS_SUCCESS) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not set the inference random seed.");
  }
  const size_t noise_floats = static_cast<size_t>(params().inference.max_action_horizon) *
                              static_cast<size_t>(params().inference.max_state_dim);
  if (noise_floats % 4 != 0) {
    throw std::runtime_error(
        "GR00T N1.7 '" + kOperatorName +
        "' has an unsupported inference-noise size. In the YAML configuration, make the product "
        "of \"max_action_horizon\" and \"max_state_dim\" divisible by four.");
  }
  // Warm up the generator now so its one-time curandGenerateSeeds (and device-wide sync) runs here,
  // off the runtime hot path. The noise buffer is scratch; it is overwritten on the first tick.
  if (curandGenerateNormal(curand_gen_,
                           static_cast<float*>(intermediate_buffers_.at("noise.initial").ptr),
                           noise_floats, 0.0f, 1.0f) != CURAND_STATUS_SUCCESS) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not prepare the inference random-number generator.");
  }

  // A private non-blocking stream carries initialization only. Runtime work uses the stream from
  // ExecutionContext.
  cudaStream_t init_stream{};
  if (cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not create a GPU work stream.");
  }
  StreamGuard init_guard{init_stream};

  n_sdk_joints_ = static_cast<int>(params().sdk_joint_order.size());
  if (n_sdk_joints_ <= 0) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' has no robot joints configured. Add joint names to the YAML "
                             "\"sdk_joint_order\" list.");
  }
  matx::make_tensor(t_joint_pos_raw_, {static_cast<matx::index_t>(n_sdk_joints_)},
                    matx::MATX_DEVICE_MEMORY, init_stream);

  // Validate the crop here; the raw-image scratch is sized from the FIRST frame's true resolution
  // and lazily allocated on the first tick (before any capture), so a camera larger than the crop
  // is handled - not just a crop-sized feed.
  const int crop_h = params().crop_height;
  const int crop_w = params().crop_width;
  if (crop_h <= 0 || crop_w <= 0) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' has an invalid camera crop. Set positive \"crop_height\" and "
                             "\"crop_width\" values in the YAML configuration.");
  }

  const auto nmot = static_cast<matx::index_t>(params().num_motors);
  const auto nhor = static_cast<matx::index_t>(params().prediction_horizon);
  if (nmot <= 0 || nhor <= 0) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' has an invalid action layout. Set positive \"num_motors\" and "
                             "\"prediction_horizon\" values in the YAML configuration.");
  }
  matx::make_tensor(t_pos_chunk_, {nmot, nhor}, matx::MATX_DEVICE_MEMORY, init_stream);
  matx::make_tensor(t_eff_chunk_, {nmot, nhor}, matx::MATX_DEVICE_MEMORY, init_stream);
  // Zero the chunks ONCE: each tick GR00T scatters the SAME disjoint rows (arms/hands/waist); the
  // rows it never writes (e.g. legs, filled downstream by the WBC combiner) stay 0 for the process
  // lifetime, keeping the graph body to scatter + D2H (no per-tick re-zero).
  require_cuda(cudaMemsetAsync(t_pos_chunk_.Data(), 0, sizeof(float) * nmot * nhor, init_stream),
               "Unable to initialize the GR00T position output");
  require_cuda(cudaMemsetAsync(t_eff_chunk_.Data(), 0, sizeof(float) * nmot * nhor, init_stream),
               "Unable to initialize the GR00T effort output");

  // Pinned (MATX_HOST_MEMORY) D2H targets: the graph's final nodes copy the chunks directly here.
  matx::make_tensor(t_pos_host_, {nmot, nhor}, matx::MATX_HOST_MEMORY);
  matx::make_tensor(t_eff_host_, {nmot, nhor}, matx::MATX_HOST_MEMORY);

  prepare_camera_staging();
  prepare_state_mapping(init_stream);
  prepare_action_mapping(init_stream);

  HOLOSCAN_LOG_INFO(
      "GR00T N1.7 '{}': ready with {} models, {} input joints, {} output motors, and a {}-step "
      "prediction horizon.",
      kOperatorName, model_entries_.size(), n_sdk_joints_, params().num_motors,
      params().prediction_horizon);
}

void Gr00tN17FusedOp::prepare_camera_staging() {
  for (CameraView& view : views_) {
    const auto& name = view_name(view);
    auto it = input_staging_.find("input.video." + name);
    if (it == input_staging_.end()) {
      throw std::runtime_error(
          "GR00T N1.7 '" + kOperatorName + "' has no prepared camera input for view '" + name +
          "'. In the YAML model list, make the camera input reference that view.");
    }
    const size_t want =
        static_cast<size_t>(params().crop_height) * params().crop_width * 3 * sizeof(float);
    if (it->second.bytes != want) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' camera input for view '" + name +
                               "' has " + std::to_string(it->second.bytes) +
                               " bytes, but the configured crop requires " + std::to_string(want) +
                               ". Ensure the YAML crop dimensions match the ONNX model.");
    }
    view.staging = static_cast<float*>(it->second.ptr);
  }
  // Every model camera input must be fed, or it would keep whatever its buffer held.
  for (const auto& [symbol, buffer] : input_staging_) {
    if (symbol.starts_with("input.video.") &&
        std::ranges::none_of(views_, [this, &symbol](const CameraView& view) {
          return symbol == "input.video." + view_name(view);
        })) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' model input '" + symbol +
                               "' has no camera. Give the operator that camera view.");
    }
  }
}
void Gr00tN17FusedOp::prepare_state_mapping(cudaStream_t stream) {
  gathers_.clear();
  const auto groups = resolve_joint_indices(params().sdk_joint_order, params().state_output_spec);
  for (const auto& [group, idx] : groups) {
    const std::string sym = "input.state." + group;
    auto sit = input_staging_.find(sym);
    if (sit == input_staging_.end()) {
      throw std::runtime_error(
          "GR00T N1.7 '" + kOperatorName + "' has no prepared state input for group '" + group +
          "'. Ensure the YAML \"state_output_spec\" entry matches the ONNX model input.");
    }
    if (sit->second.bytes != idx.size() * sizeof(float)) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' state group '" + group +
                               "' has " + std::to_string(idx.size()) +
                               " joints, but its ONNX model input "
                               "expects " +
                               std::to_string(sit->second.bytes / sizeof(float)) +
                               ". Update the YAML joint list to match the ONNX model.");
    }
    GatherEntry ge;
    matx::make_tensor(ge.idx, {static_cast<matx::index_t>(idx.size())}, matx::MATX_DEVICE_MEMORY,
                      stream);
    cudaMemcpyAsync(ge.idx.Data(), idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice,
                    stream);
    ge.dst = static_cast<float*>(sit->second.ptr);
    ge.n = static_cast<matx::index_t>(idx.size());
    gathers_.push_back(std::move(ge));
  }
}
void Gr00tN17FusedOp::prepare_action_mapping(cudaStream_t stream) {
  const auto action_rows = resolve_joint_indices(params().joint_order, params().input_spec);
  kp_ = expand_joint_gains(params().num_motors, action_rows, params().kp);
  kd_ = expand_joint_gains(params().num_motors, action_rows, params().kd);
  // Build the scatter work list from the output staging buffers: an "output.<group>" whose group is
  // a known action group scatters into the position chunk; an "output.effort_<group>" scatters into
  // the effort chunk (strip "effort_" and reuse the same group indices, like the postprocessor).
  scatters_.clear();
  // Earlier iterations may queue uploads from action_rows before a later iteration throws.
  // Catch setup errors here so those uploads finish before the local buffers are destroyed.
  try {
    for (const auto& [symbol, buf] : output_staging_) {
      const std::string key = symbol.substr(std::strlen("output."));  // strip "output."
      std::string group;
      bool is_effort;
      if (action_rows.count(key)) {
        group = key;
        is_effort = false;
      } else if (key.rfind("effort_", 0) == 0 &&
                 action_rows.count(key.substr(std::strlen("effort_")))) {
        group = key.substr(std::strlen("effort_"));
        is_effort = true;
      } else {
        continue;  // unmapped output (e.g. navigate/base-height are routed to _unused_, not
                   // output.*)
      }
      const auto& rows = action_rows.at(group);
      const size_t want =
          static_cast<size_t>(params().prediction_horizon) * rows.size() * sizeof(float);
      if (buf.bytes != want) {
        throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' action output for group '" +
                                 group + "' has " + std::to_string(buf.bytes) +
                                 " bytes, but the configured "
                                 "prediction horizon and group size require " +
                                 std::to_string(want) +
                                 ". Ensure the YAML action configuration matches the ONNX model.");
      }
      ScatterEntry se;
      matx::make_tensor(se.idx, {static_cast<matx::index_t>(rows.size())}, matx::MATX_DEVICE_MEMORY,
                        stream);
      cudaMemcpyAsync(se.idx.Data(), rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice,
                      stream);
      se.src = static_cast<float*>(buf.ptr);
      se.is_effort = is_effort;
      se.horizon = static_cast<matx::index_t>(params().prediction_horizon);
      se.group_size = static_cast<matx::index_t>(rows.size());
      scatters_.push_back(std::move(se));
    }
  } catch (...) {
    (void)cudaStreamSynchronize(stream);
    throw;
  }
  require_cuda(cudaStreamSynchronize(stream), "Unable to finish GR00T initialization");
}

void Gr00tN17FusedOp::run_fused_chain_fixed(cudaStream_t stream) {
  matx::cudaExecutor exec{stream};

  //  De-torched preprocess
  // Video: crop + drop-alpha + cast-to-float32, once per view: each view's uint8 scratch ->
  // its input.video.<view> staging.
  {
    const int crop_h = params().crop_height;
    const int crop_w = params().crop_width;
    const dim3 blk(16, 16);
    const dim3 grd((crop_w + 15) / 16, (crop_h + 15) / 16);
    for (const CameraView& view : views_) {
      image_prep_kernel<uint8_t><<<grd, blk, 0, stream>>>(static_cast<const uint8_t*>(view.scratch),
                                                          view.staging, view.src_w, view.src_c,
                                                          crop_h, crop_w);
    }
  }
  // State: per-group gather positions[idx] -> input.state.<group> staging.
  for (const auto& g : gathers_) {
    auto dst = matx::make_tensor(g.dst, {g.n});  // non-owning view over the staging buffer
    (dst = matx::select(t_joint_pos_raw_, g.idx)).run(exec);
  }

  //  5-engine TRT chain (fixed staging/intermediate addresses)
  run_inference_chain_fixed(stream);

  //  De-torched postprocess
  // Scatter each decode_action group into its [num_motors, horizon] chunk (transposed remap):
  // chunk[idx[j], h] = group[h, j].
  for (const auto& sc : scatters_) {
    auto group = matx::make_tensor(sc.src, {sc.horizon, sc.group_size});  // [horizon, J] view
    auto& chunk = sc.is_effort ? t_eff_chunk_ : t_pos_chunk_;
    (matx::remap<0>(chunk, sc.idx) = group.Permute({1, 0})).run(exec);
  }
  // D2H the position + effort chunks into the pinned host buffers (fixed addresses).
  const size_t chunk_bytes =
      static_cast<size_t>(params().num_motors) * params().prediction_horizon * sizeof(float);
  cudaMemcpyAsync(t_pos_host_.Data(), t_pos_chunk_.Data(), chunk_bytes, cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(t_eff_host_.Data(), t_eff_chunk_.Data(), chunk_bytes, cudaMemcpyDeviceToHost,
                  stream);
}

holoscan::expected<void, holoscan::Error> Gr00tN17FusedOp::compute(
    holoscan::ExecutionContext& context) {
  if (joint_state.is_missing() || std::ranges::any_of(views_, [](const CameraView& view) {
        return view.input->is_missing();
      })) {
    return {};
  }
  auto received_state = joint_state.receive();
  if (!received_state) {
    return holoscan::make_unexpected(std::move(received_state).error());
  }
  const isaac::JointStateCpuT& state = received_state->data;
  const auto& trigger = params().align_observations ? image : trigger_input();
  std::vector<holoscan::Tensor> frames;
  frames.reserve(views_.size());
  holoscan::TimePoint reference_time{};
  for (const CameraView& view : views_) {
    auto received = view.input->receive();
    if (!received) return holoscan::make_unexpected(std::move(received).error());
    if (view.input == &trigger) {
      reference_time = received->metadata.capture_time();
    }
    frames.push_back(std::move(received->data));
  }
  const auto observation_time = clock_offset(reference_time);
  if (!reference_time.valid() || observation_time < std::chrono::nanoseconds::zero()) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kInvalidArgument,
        "The camera frame has no valid capture time; inference cannot select its interval."});
  }
  if (params().align_observations) {
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(params().inference_period));
    if (!select_gr00t_n17_frame(observation_time, period, last_aligned_period_, true)) {
      return {};
    }
  } else if (!is_new_camera_period(observation_time)) {
    return {};
  }

  for (std::size_t index = 0; index < views_.size(); ++index) {
    CameraView& view = views_[index];
    const holoscan::Tensor& frame = frames[index];
    if (const auto valid = validate_gr00t_n17_inputs(params(), state, frame); !valid) {
      return holoscan::make_unexpected(holoscan::Error{
          valid.error().code, valid.error().message + " (camera '" + view_name(view) + "')"});
    }
    int64_t img_h = 0;
    int64_t img_w = 0;
    int64_t img_c = 0;
    // The frame's HWC shape was checked by validate_gr00t_n17_inputs above.
    extract_hwc(frame, img_h, img_w, img_c);
    const size_t img_bytes = static_cast<size_t>(img_h) * img_w * img_c;
    // src_w / src_c are baked into the captured graph's image_prep launch, so they must be stable;
    // each view's scratch is sized from its first frame and allocated once, before any capture.
    if (view.scratch == nullptr) {
      view.src_w = static_cast<int>(img_w);
      view.src_c = static_cast<int>(img_c);
      view.scratch_bytes = img_bytes;
      if (cudaMalloc(&view.scratch, view.scratch_bytes) != cudaSuccess) {
        throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                                 "' could not reserve GPU memory for frames from camera '" +
                                 view_name(view) + "'.");
      }
    } else if (view.src_w != static_cast<int>(img_w) || view.src_c != static_cast<int>(img_c) ||
               img_bytes != view.scratch_bytes) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName + "' received a frame from camera '" +
                               view_name(view) +
                               "' whose dimensions changed during the run. Keep the camera "
                               "format constant.");
    }
  }

  cudaStream_t stream = context.cuda_stream().get();

  //  OUTSIDE the graph (stream-ordered before the launch)
  // Stage the raw joint position and camera frames into the fixed scratch buffers, and sample fresh
  // noise. cudaMemcpyDefault lets the message data live on host OR device (mock vs real feeds).
  if (cudaMemcpyAsync(t_joint_pos_raw_.Data(), state.position.data(),
                      static_cast<size_t>(n_sdk_joints_) * sizeof(float), cudaMemcpyDefault,
                      stream) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not copy the joint positions to the GPU.");
  }
  for (std::size_t index = 0; index < views_.size(); ++index) {
    if (cudaMemcpyAsync(views_[index].scratch, frames[index].data(), views_[index].scratch_bytes,
                        cudaMemcpyDefault, stream) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not copy the frame from camera '" + views_[index].name +
                               "' to the GPU.");
    }
  }
  sample_noise(intermediate_buffers_.at("noise.initial").ptr, stream);

  //  Warmup -> capture -> replay (GR00T needs one eager warmup to flush TRT's non-capturable
  // first-enqueue phase).
  if (!graph_warmup_done_) {
    run_fused_chain_fixed(stream);
    graph_warmup_done_ = true;
  } else if (!graph_captured_) {
    // Drain the pre-capture staging (H2D + noise) so the stream is idle before capture begins - the
    // fused chain alone gets recorded.
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not prepare GPU work for acceleration.");
    }
    // Capture on a private stream in the same CUDA context to exclude tensor-retirement events.
    // Replay uses the SDK stream for input/output ordering.
    StreamGuard capture{make_capture_stream(stream)};
    if (cudaStreamBeginCapture(capture.s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not start GPU acceleration setup.");
    }
    try {
      run_fused_chain_fixed(capture.s);
    } catch (...) {
      // Close the open capture before propagating so the stream isn't left in capture mode.
      cudaGraph_t partial = nullptr;
      cudaStreamEndCapture(capture.s, &partial);
      if (partial != nullptr) {
        cudaGraphDestroy(partial);
      }
      throw;
    }
    if (cudaStreamEndCapture(capture.s, &graph_) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not finish GPU acceleration setup.");
    }
    if (cudaGraphInstantiate(&graph_exec_, graph_, 0) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not prepare accelerated inference.");
    }
    graph_captured_ = true;
    HOLOSCAN_LOG_INFO("GR00T N1.7 '{}': accelerated inference is ready.", kOperatorName);
    if (cudaGraphLaunch(graph_exec_, stream) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not run accelerated inference.");
    }
  } else {
    if (cudaGraphLaunch(graph_exec_, stream) != cudaSuccess) {
      throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                               "' could not run accelerated inference.");
    }
  }

  // Block until the whole chain (including the pinned D2H) completes; GR00T's long compute favors a
  // blocking wait over a busy-spin (no CPU core burned spinning).
  if (cudaEventRecord(completion_event_, stream) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' could not track inference completion.");
  }
  if (cudaEventSynchronize(completion_event_) != cudaSuccess) {
    throw std::runtime_error("GR00T N1.7 '" + kOperatorName +
                             "' did not complete inference successfully.");
  }

  const std::size_t value_count = static_cast<std::size_t>(params().num_motors) *
                                  static_cast<std::size_t>(params().prediction_horizon);
  // Normal sample metadata remains tied to joint-state benchmark lineage. Carry image time in the
  // message so action selection can account for inference latency independently.
  auto chunk = isaac::os::make_joint_command_chunk_cpu(
      std::span<const float>{t_pos_host_.Data(), value_count},
      std::span<const float>{t_eff_host_.Data(), value_count}, kp_, kd_,
      static_cast<std::uint32_t>(params().num_motors),
      static_cast<std::uint32_t>(params().prediction_horizon), observation_time.count());

  if (!chunk) {
    return holoscan::make_unexpected(std::move(chunk).error());
  }

  holoscan::EmitOptions options{.flags = received_state->metadata.flags};
  const holoscan::TimePoint capture_time = received_state->metadata.capture_time();
  if (capture_time.valid()) {
    options.capture_time = capture_time;
  } else if (const auto now = context.clock().now()) {
    options.capture_time = *now;
  }
  auto emitted = action_chunk.emit(std::move(*chunk), options);
  if (emitted && !params().align_observations) {
    last_observation_time_ns_.store(observation_time.count());
  }
  return emitted;
}

void Gr00tN17FusedOp::free_all_device_buffers() {
  for (auto* map : {&intermediate_buffers_, &input_staging_, &output_staging_}) {
    for (auto& [sym, buf] : *map) {
      if (buf.ptr) {
        cudaFree(buf.ptr);
        buf.ptr = nullptr;
      }
    }
    map->clear();
  }
}

void Gr00tN17FusedOp::stop() {
  if (completion_event_) {
    cudaEventDestroy(completion_event_);
    completion_event_ = nullptr;
  }
  if (graph_exec_) {
    cudaGraphExecDestroy(graph_exec_);
    graph_exec_ = nullptr;
  }
  if (graph_) {
    cudaGraphDestroy(graph_);
    graph_ = nullptr;
  }
  if (curand_gen_) {
    curandDestroyGenerator(curand_gen_);
    curand_gen_ = nullptr;
  }
  // Tear down the TRT contexts before freeing device buffers so contexts release while the device
  // is still accessible. matx tensors free themselves via RAII after this body.
  model_entries_.clear();
  free_all_device_buffers();
  // Keep each view's name and input, which outlive a run; drop its per-run buffers.
  for (CameraView& view : views_) {
    if (view.scratch != nullptr) {
      cudaFree(view.scratch);
    }
    view = CameraView{.name = std::move(view.name), .input = view.input};
  }
  graph_warmup_done_ = false;
  graph_captured_ = false;
}

Gr00tN17FusedOp::~Gr00tN17FusedOp() { stop(); }

}  // namespace isaac::os::ops
