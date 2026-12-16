/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs the mixed-criticality controller as a Holoscan graph on AGX Thor.
// One real-time thread receives sensor states over AF_XDP, computes CPU or GPU
// inverse kinematics, limits joint commands and sends replies with the same tick ID.
// Independent target-pose and GPU-load operators provide lower-criticality work.
// Configures CPU placement and optional Green Contexts, then saves raw timing data.

#include <cstdlib>
#include <iostream>
#include <optional>
#include <ranges>
#include <string_view>
#include <thread>
#include <tuple>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/version_config.hpp>

#include "common/robot_control_benchmark/iceoryx2_config.hpp"
#include "controller_ops.hpp"
#include "gpu_contention_op.hpp"
#include "mixed_benchmark_build_info.hpp"

namespace {
using namespace isaac::os::ops;
using namespace isaac::os::mixed_criticality;
constexpr auto controller_wake = holoscan::WakeMode::kSleepingWaitset;

void report_diagnostics(const holoscan::RunSession& session) {
  for (const auto& diagnostic : session.diagnostics())
    std::cerr << diagnostic.token << ' ' << diagnostic.service << '\n';
}

bool successful_run(const holoscan::RunSession& session, bool window_complete) {
  const auto termination = session.termination();
  if (!window_complete) {
    std::cerr << "The benchmark stopped before the measurement window completed.\n";
  }
  if (termination != holoscan::RunTermination::kStopped &&
      termination != holoscan::RunTermination::kCompleted &&
      termination != holoscan::RunTermination::kRequestedCompleted) {
    std::cerr << "The benchmark graph did not shut down successfully.\n";
    return false;
  }
  return window_complete && session.diagnostics().empty();
}

void wait_for_startup(holoscan::RunSession& session, Shared& s, bool profile) {
  const auto ready = [&s, profile] {
    return s.load_ready && (profile || (s.ready && s.motion_ready));
  };
  const auto ready_deadline = mono_ns() + 20000000000ULL;
  while (!stop_requested() && session.is_running() && !s.failed && !ready() &&
         mono_ns() < ready_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  if (!ready() || s.failed || stop_requested() || !session.is_running()) {
    session.request_stop();
    session.wait();
    report_diagnostics(session);
    throw std::runtime_error(profile
                                 ? "The GPU load profile did not complete startup warmup."
                                 : "The controller did not complete transport and GPU startup.");
  }
}

int run_load_profile(Shared& s) {
  const auto& cfg = s.config;
  holoscan::Graph profile("mixed-criticality-load-profile");
  auto load = profile.op<GpuContentionOp>("gpu_load", SharedHandle{&s});
  profile.partition("bench.load").add(load);
  profile.set_default_clock(profile.bind_shared_clock("controller_software", s.clock));
  holoscan::CompileOptions deployment;
  deployment.deployment.bind_thread_placement(
      "bench.load", {.affinity = holoscan::CPUAffinity{static_cast<unsigned>(cfg.load_cpu)}});
  deployment.deployment.bind_cuda_green_context(
      "bench.load", {.device = holoscan::DeviceId{0}, .sm_count = cfg.load_sms});
  auto plan = holoscan::compile(profile, std::move(deployment));
  auto evidence = artifact(cfg.output + "/execution-plan.json");
  evidence << plan.json();
  evidence.flush();
  if (!plan.ok())
    throw std::runtime_error(
        "The GPU load profile could not be compiled. See execution-plan.json.");
  rusage before{}, after{};
  getrusage(RUSAGE_SELF, &before);
  auto session = holoscan::run_async(plan);
  wait_for_startup(session, s, true);
  const auto epoch = s.now();
  s.sensor_epoch.store(epoch);
  std::cout << "LOAD_PROFILE_READY\n" << std::flush;
  const auto measurement_end = epoch + s.total * 1000000;
  while (!stop_requested() && session.is_running() && !s.failed && s.now() < measurement_end)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const bool window_complete = s.now() >= measurement_end;
  session.request_stop();
  session.wait();
  getrusage(RUSAGE_SELF, &after);
  save(s, before, after);
  report_diagnostics(session);
  return successful_run(session, window_complete) && !s.failed ? 0 : 1;
}

void compose_controller(holoscan::Graph& graph, Shared& s) {
  const auto& cfg = s.config;
  auto receive = graph.op<ReceiveJointsOp>("receive_joints", SharedHandle{&s}, cfg.queue);
  auto motion = graph.op<MotionPlannerOp>("motion_planner", SharedHandle{&s});
  auto safety = graph.op<JointLimiterOp>("joint_limiter", SharedHandle{&s});
  auto write = graph.op<WriteJointsOp>("write_joints", SharedHandle{&s});
  auto target = graph.op<TargetPoseOp>("target", SharedHandle{&s});
  auto supervisor = graph.op<GpuContentionOp>("load", SharedHandle{&s});
  graph.partition("bench.controller").add(receive).add(motion).add(safety).add(write);
  graph.partition("bench.target").add(target);
  graph.partition("bench.load").add(supervisor);
  holoscan::ConnectionOptions channel{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                      .queue_depth = 1};
  graph.add_flow(receive->out, motion->in, channel);
  graph.add_flow(motion->out, safety->in, channel);
  graph.add_flow(safety->out, write->in, channel);
  graph.set_default_clock(graph.bind_shared_clock("agx_software", s.clock));
}

void configure_thread_placement(holoscan::CompileOptions& options, const Options& cfg) {
  for (auto [name, cpu, priority] :
       {std::tuple{"bench.controller", cfg.control_cpu, cfg.control_priority},
        std::tuple{"bench.target", cfg.target_cpu, 0}, std::tuple{"bench.load", cfg.load_cpu, 0}}) {
    holoscan::ThreadPlacement p{.affinity = holoscan::CPUAffinity{static_cast<unsigned>(cpu)}};
    if (name == std::string_view{"bench.controller"}) p.wake_mode = controller_wake;
    if (priority)
      p.scheduling = {.policy = holoscan::SchedulingPolicy::kFIFO, .priority = priority};
    options.deployment.bind_thread_placement(name, p);
  }
  options.deployment.bind_support_thread_affinity(holoscan::SupportThreadRole::kController,
                                                  holoscan::CPUAffinity{cfg.support_cpus});
  options.deployment.bind_support_thread_affinity(holoscan::SupportThreadRole::kChannelPump,
                                                  holoscan::CPUAffinity{cfg.support_cpus});
}

std::pair<uint32_t, uint32_t> configure_green_contexts(holoscan::CompileOptions& options,
                                                       const Shared& s) {
  const auto& cfg = s.config;
  const auto& scenario = s.scenario;
  const auto& backend = s.backend;
  uint32_t sm0 = 0, sm2 = 0;
  if (scenario == "isolated" || (scenario == "alone" && backend == "gpu-ik")) {
    auto capability = holoscan::query_cuda_green_context_capability(holoscan::DeviceId{0});
    if (!capability)
      throw std::runtime_error("CUDA Green Context discovery failed: " +
                               holoscan::runtime_error_message(capability.error()));
    sm0 = backend == "gpu-ik" ? cfg.control_sms : 0;
    sm2 = scenario == "isolated" ? cfg.load_sms : 0;
    const auto quantum = capability->structured_sm_quantum;
    if (!quantum || sm0 % quantum || (sm2 && sm2 % quantum) ||
        uint64_t(sm0) + sm2 > uint64_t(quantum) * capability->max_structured_context_count)
      throw std::runtime_error(
          "The requested SM split is unsupported by this SDK, driver, or GPU. No substitute "
          "split was selected.");
    if (sm0)
      options.deployment.bind_cuda_green_context(
          "bench.controller", {.device = holoscan::DeviceId{0}, .sm_count = sm0});
    if (sm2)
      options.deployment.bind_cuda_green_context(
          "bench.load", {.device = holoscan::DeviceId{0}, .sm_count = sm2});
  }
  return {sm0, sm2};
}

holoscan::CudaGreenContextAssignmentPlanRecord validate_gpu_partition(
    const holoscan::ExecutionPlan& plan, std::string_view name) {
  const auto partitions = plan.execution_partitions();
  const auto assignments = plan.cuda_green_context_assignments();
  const auto streams = plan.cuda_compute_streams();
  const auto resources = plan.cuda_green_context_resources();
  const auto p = std::ranges::find_if(
      partitions, [&](const auto& p) { return p.authored_name && *p.authored_name == name; });
  if (p == partitions.end())
    throw std::runtime_error("The execution plan has no GPU partition for " + std::string(name) +
                             ".");
  const auto a =
      std::ranges::find_if(assignments, [&](const auto& a) { return a.partition == p->id; });
  if (a == assignments.end() ||
      a->source != holoscan::CudaGreenContextAssignmentSource::kDeveloperBinding)
    throw std::runtime_error("The requested Green Context binding is missing for " +
                             std::string(name) + ".");
  const auto stream = std::ranges::find_if(streams, [&](const auto& t) {
    return t.partition == p->id && t.green_context_id && *t.green_context_id == a->green_context_id;
  });
  const auto resource = std::ranges::find_if(
      resources, [&](const auto& r) { return r.green_context_id == a->green_context_id; });
  if (stream == streams.end() || resource == resources.end())
    throw std::runtime_error("The Green Context resource or stream is missing for " +
                             std::string(name) + ".");
  return *a;
}

void validate_green_context_sizes(const holoscan::ExecutionPlan& plan, uint32_t sm0, uint32_t sm2) {
  unsigned accepted = 0;
  for (const auto& r : plan.cuda_green_context_requests())
    if (r.accepted && ((r.authored_name == "bench.controller" && r.accepted->sm_count == sm0) ||
                       (r.authored_name == "bench.load" && r.accepted->sm_count == sm2)))
      ++accepted;
  if (accepted != unsigned(bool(sm0)) + unsigned(bool(sm2)))
    throw std::runtime_error("Holoscan could not apply the requested Green Context sizes (" +
                             std::to_string(sm0) + " controller SMs and " + std::to_string(sm2) +
                             " GPU-load SMs). See execution-plan.json.");
}

void validate_green_contexts(const holoscan::ExecutionPlan& plan, uint32_t sm0, uint32_t sm2) {
  if (!sm0 && !sm2) return;
  validate_green_context_sizes(plan, sm0, sm2);
  if (!sm2) {
    const auto partitions = plan.execution_partitions();
    const auto assignments = plan.cuda_green_context_assignments();
    const auto p = std::ranges::find_if(partitions, [](const auto& p) {
      return p.authored_name && *p.authored_name == "bench.load";
    });
    if (p == partitions.end() ||
        std::ranges::any_of(assignments, [&](const auto& a) { return a.partition == p->id; }))
      throw std::runtime_error("The load supervisor must run on the CPU only in the Alone case.");
  }
  std::optional<holoscan::CudaGreenContextAssignmentPlanRecord> previous;
  for (const auto [name, count] :
       {std::pair{"bench.controller", sm0}, std::pair{"bench.load", sm2}}) {
    if (!count) continue;
    const auto assignment = validate_gpu_partition(plan, name);
    if (previous && (previous->pool_id != assignment.pool_id ||
                     previous->green_context_id == assignment.green_context_id))
      throw std::runtime_error(
          "The controller and GPU load require distinct Green Contexts in the same pool.");
    previous = assignment;
  }
}

void validate_wake_policy(const holoscan::ExecutionPlan& plan) {
  for (const auto& placement : plan.partition_placements()) {
    const auto expected = placement.authored_name == "bench.controller"
                              ? controller_wake
                              : holoscan::WakeMode::kSleepingWaitset;
    if (!placement.accepted || placement.accepted->wake_mode != expected)
      throw std::runtime_error("Holoscan could not apply the requested wake policy to " +
                               placement.authored_name + ". See execution-plan.json.");
  }
}

int run_controller(Shared& s) {
  const auto& cfg = s.config;
  holoscan::Graph graph("mixed-criticality");
  compose_controller(graph, s);
  holoscan::CompileOptions options;
  configure_thread_placement(options, cfg);
  const auto [sm0, sm2] = configure_green_contexts(options, s);
  auto plan = holoscan::compile(graph, std::move(options));
  auto plan_file = artifact(cfg.output + "/execution-plan.json");
  plan_file << plan.json();
  plan_file.flush();
  if (!plan.ok())
    throw std::runtime_error("Holoscan 5 could not compile the graph. See execution-plan.json.");
  validate_wake_policy(plan);
  validate_green_contexts(plan, sm0, sm2);
  auto session = holoscan::run_async(plan);
  wait_for_startup(session, s, false);
  lock_memory();
  rusage before{}, after{};
  getrusage(RUSAGE_SELF, &before);
  place(cfg.housekeeping_cpu);
  std::cout << "CONTROLLER_READY\n" << std::flush;
  const auto first_state_deadline = mono_ns() + 120000000000ULL;
  while (!stop_requested() && session.is_running() && !s.failed && !s.sensor_epoch.load() &&
         mono_ns() < first_state_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const auto epoch = s.sensor_epoch.load();
  if (!stop_requested() && !epoch) s.failed = true;
  const auto measurement_end = epoch + s.total * 1000000;
  // Leave time for the observer to drain replies before autonomous shutdown.
  const auto shutdown_deadline = measurement_end + 1000000000;
  while (!stop_requested() && session.is_running() && !s.failed && s.now() < shutdown_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const bool window_complete = epoch && s.now() >= measurement_end;
  session.request_stop();
  session.wait();
  getrusage(RUSAGE_SELF, &after);
  place(cfg.housekeeping_cpu);
  s.transport.reset();
  save(s, before, after);
  report_diagnostics(session);
  if (!successful_run(session, window_complete) || s.failed) return 1;
  std::cout << "CONTROLLER_DONE\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
    std::cout << "endpoint=controller\n"
              << mixed_benchmark_build_info << "holoscan=" << HOLOSCAN_VERSION_MAJOR << '.'
              << HOLOSCAN_VERSION_MINOR << '.' << HOLOSCAN_VERSION_PATCH << '\n';
    return 0;
  }
  try {
    CLI::App cli{"Mixed-criticality controller benchmark"};
    Options cfg;
    try {
      parse_options(cli, argc, argv, cfg, false);
    } catch (const CLI::ParseError& e) {
      return cli.exit(e);
    }
    const char* connections = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    if (!connections || std::string_view(connections) != "32")
      throw std::runtime_error(
          "Set CUDA_DEVICE_MAX_CONNECTIONS=32 before starting the controller.");
    if (cfg.profile_load) cfg.scenario = "isolated";
    const auto& scenario = cfg.scenario;
    const auto& backend = cfg.backend;
    install_stop_handlers();
    place(cfg.housekeeping_cpu);
    const uint64_t run = cfg.run_id, seconds = cfg.seconds;
    Shared s(cfg, run, (seconds + 1) * 1000, cfg.output, scenario, backend);
    isaac::os::benchmark::configure_iceoryx2("mixed_criticality_" + std::to_string(run) + "_");
    return cfg.profile_load ? run_load_profile(s) : run_controller(s);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
