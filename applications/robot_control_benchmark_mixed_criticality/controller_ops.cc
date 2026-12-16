/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Implements the serial control loop and periodic target-pose publication.

#include "controller_ops.hpp"

#include <algorithm>
#include <exception>
#include <iostream>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "controller_cuda.hpp"
#include "controller_transport.hpp"

namespace isaac::os::ops {
using namespace isaac::os::mixed_criticality;
inline holoscan::expected<void, holoscan::Error> emitted(
    Shared& s, holoscan::expected<void, holoscan::Error> result) {
  if (!result && (result.error().code == holoscan::ErrorCode::kBackpressured ||
                  result.error().code == holoscan::ErrorCode::kPublicationIndeterminate)) {
    ++s.stage_drops;
    s.control_active = false;
    return {};
  }
  return result;
}
holoscan::LifecycleStatus ReceiveJointsOp::begin(holoscan::LifecycleContext&) noexcept {
  try {
    place(s.config.housekeeping_cpu);
    s.transport = std::make_shared<Transport>(s, queue);
    lock_memory();
    place(s.config.control_cpu, s.config.control_priority, "controller_io");
    s.ready.store(true);
    return holoscan::LifecycleStatus::kOk;
  } catch (const std::exception& e) {
    s.failed = true;
    std::cerr << "Combined I/O startup failure: " << e.what() << '\n';
    return holoscan::LifecycleStatus::kFatalFailure;
  }
}

holoscan::LifecycleStatus ReceiveJointsOp::end(holoscan::LifecycleContext&) noexcept {
  try {
    place(s.config.housekeeping_cpu);
    s.transport.reset();
    return holoscan::LifecycleStatus::kOk;
  } catch (const std::exception& error) {
    s.failed = true;
    std::cerr << "Could not place AF_XDP cleanup on housekeeping CPU " << s.config.housekeeping_cpu
              << " (" << error.what() << ").\n";
    return holoscan::LifecycleStatus::kFatalFailure;
  }
}

ReceiveJointsOp::ReceiveJointsOp(SharedHandle state, int q) : s(state.get()), queue(q) {
  cached.pose = isaac::os::benchmark::trajectory_pose(0);
}

void ReceiveJointsOp::setup(holoscan::OperatorSpec& spec) {
  spec.output(out, "joint_state").max_emits_per_compute(1);
  spec.lifecycle()
      .stage(holoscan::LifecycleStage::kStart, &ReceiveJointsOp::begin)
      .stage(holoscan::LifecycleStage::kStop, &ReceiveJointsOp::end);
}

holoscan::Contract ReceiveJointsOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnClock{.period = std::chrono::nanoseconds{1000}});
  return c;
}

holoscan::expected<void, holoscan::Error> ReceiveJointsOp::compute(holoscan::ExecutionContext&) {
  if (s.control_active) return {};
  State state;
  if (!s.transport->receive(state)) return {};
  s.control_active = true;
  s.joints.publish(state);
  s.target.read(cached);
  Flow v;
  v.id[0] = state.packet.tick;
  v.id[1] = state.packet.sequence;
  v.id[2] = cached.version;
  v.id[3] = cached.parent;
  v.id[4] = state.I;
  v.id[5] = state.N;
  v.id[6] = s.now();
  v.id[10] = cached.published;
  std::copy(state.packet.q.begin(), state.packet.q.end(), v.q);
  std::copy_n(v.q, 7, v.measured);
  v.pose[0] = cached.pose.x;
  v.pose[1] = cached.pose.y;
  v.pose[2] = cached.pose.z;
  v.pose[3] = cached.pose.rx;
  v.pose[4] = cached.pose.ry;
  v.pose[5] = cached.pose.rz;
  s.traces[v.id[0]].B = v.id[6];
  s.traces[v.id[0]].target = cached.version;
  s.traces[v.id[0]].parent = cached.parent;
  s.traces[v.id[0]].target_published = cached.published;
  s.traces[v.id[0]].supervisor_published =
      cached.parent ? s.supervisors[cached.parent].published : 0;
  return emitted(s, out.emit(v));
}

MotionPlannerOp::MotionPlannerOp(SharedHandle state) : s(state.get()) {}

holoscan::LifecycleStatus MotionPlannerOp::begin(holoscan::LifecycleContext& ctx) noexcept {
  try {
    backend = isaac::os::benchmark::create_motion_backend(s.backend);
    stream_verified = false;
    s.motion_ready.store(true);
    return holoscan::LifecycleStatus::kOk;
  } catch (const std::exception& e) {
    ctx.report_error(holoscan::ErrorCode::kFailure, e.what());
    s.failed.store(true);
    return holoscan::LifecycleStatus::kFatalFailure;
  }
}

holoscan::LifecycleStatus MotionPlannerOp::end(holoscan::LifecycleContext&) noexcept {
  backend.reset();
  return holoscan::LifecycleStatus::kOk;
}

void MotionPlannerOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(in, "joint_state").queue_depth(1);
  spec.output(out, "setpoints").max_emits_per_compute(1);
  spec.lifecycle()
      .stage(holoscan::LifecycleStage::kStart, &MotionPlannerOp::begin)
      .stage(holoscan::LifecycleStage::kStop, &MotionPlannerOp::end);
}

holoscan::Contract MotionPlannerOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnEach{in});
  return c;
}

holoscan::expected<void, holoscan::Error> MotionPlannerOp::compute(
    holoscan::ExecutionContext& ctx) {
  auto sample = in.receive();
  if (!sample) return holoscan::make_unexpected(sample.error());
  auto v = sample->data;
  if (s.backend == "gpu-ik" && !stream_verified) {
    if (v.id[0] > 1000)
      throw std::runtime_error(
          "GPU inverse kinematics did not receive a startup sample for warmup.");
    if (s.scenario == "isolated" || s.scenario == "alone")
      verify_green_stream(ctx.cuda_stream().get(), s.config.control_sms, "controller");
    // The first startup solve prepares the graph on the actual execution stream.
    stream_verified = true;
  }
  s.traces[v.id[0]].M = s.now();
  isaac::os::benchmark::MotionInput input;
  std::copy_n(v.measured, 7, input.measured_q.begin());
  input.q_warm_start = input.measured_q;
  std::copy_n(v.pose, 3, input.target_p);
  input.target_R = isaac::os::benchmark::rpy_to_rotation(v.pose[3], v.pose[4], v.pose[5]);
  if ((s.backend == "gpu-ik" && (s.scenario == "isolated" || s.scenario == "alone")) &&
      !ctx.cuda_stream().get())
    throw std::runtime_error("The isolated inverse kinematics workload requires a CUDA stream.");
  backend->compute(input, ctx.cuda_stream().get());
  std::copy(input.q_warm_start.begin(), input.q_warm_start.end(), v.q);
  v.id[7] = s.now();
  s.traces[v.id[0]].K = v.id[7];
  return emitted(s, out.emit(v));
}

JointLimiterOp::JointLimiterOp(SharedHandle state) : s(state.get()) {}

void JointLimiterOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(in, "setpoints").queue_depth(1);
  spec.output(out, "safe_commands").max_emits_per_compute(1);
}

holoscan::Contract JointLimiterOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnEach{in});
  return c;
}

holoscan::expected<void, holoscan::Error> JointLimiterOp::compute(holoscan::ExecutionContext&) {
  auto sample = in.receive();
  if (!sample) return holoscan::make_unexpected(sample.error());
  auto v = sample->data;
  Joints q;
  std::copy_n(v.q, 7, q.begin());
  s.traces[v.id[0]].L = s.now();
  isaac::os::benchmark::JointState measured;
  measured.sequence = v.id[1];
  std::copy_n(v.measured, 7, measured.position.begin());
  auto r = safety.validate_and_clamp(q, measured);
  s.safety.non_finite += r.non_finite;
  s.safety.range_clamps += r.range_clamps;
  s.safety.step_clamps += r.step_clamps;
  s.safety.recovery_steps += r.recovery_steps;
  std::copy(q.begin(), q.end(), v.q);
  s.traces[v.id[0]].S = s.now();
  return emitted(s, out.emit(v));
}

WriteJointsOp::WriteJointsOp(SharedHandle state) : s(state.get()) {}

void WriteJointsOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(in, "safe_commands").queue_depth(1);
}

holoscan::Contract WriteJointsOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnEach{in});
  return c;
}

holoscan::expected<void, holoscan::Error> WriteJointsOp::compute(holoscan::ExecutionContext&) {
  auto sample = in.receive();
  if (!sample) return holoscan::make_unexpected(sample.error());
  auto v = sample->data;
  v.id[8] = s.now();
  s.traces[v.id[0]].C = v.id[8];
  s.transport->send(v);
  s.control_active = false;
  return {};
}

TargetPoseOp::TargetPoseOp(SharedHandle state) : s(state.get()) {}

holoscan::Contract TargetPoseOp::contract() const {
  holoscan::Contract c;
  c.trigger(holoscan::OnClock{.period = std::chrono::nanoseconds{7299270}});
  return c;
}

holoscan::expected<void, holoscan::Error> TargetPoseOp::compute(holoscan::ExecutionContext& ctx) {
  uint64_t start = s.now(), scheduled = ctx.activation_time().timestamp_ns;
  if (!epoch) epoch = scheduled;
  if (!s.joints.read(joints) && !joints.packet.sequence) return {};
  s.supervisor.read(cached);
  auto next = s.s1_count + 1;
  if (next >= s.targets.size())
    throw std::runtime_error("Target timing records are full. Stored " + std::to_string(next - 1) +
                             " of " + std::to_string(s.targets.size() - 1) + " records.");
  auto& j = s.targets[next];
  j.start = start;
  j.scheduled = scheduled;
  j.parent = cached.version;
  j.state = joints.packet.tick;
  auto slot = (scheduled - epoch) / 7299270;
  j.skipped = slot > last_slot ? slot - last_slot - 1 : 0;
  last_slot = slot;
  Target target;
  target.pose =
      isaac::os::benchmark::trajectory_pose(double(scheduled - epoch) * 1e-9, cached.params);
  target.version = next;
  target.parent = cached.version;
  target.state = joints.packet.sequence;
  target.scheduled = scheduled;
  target.published = j.published = s.now();
  s.s1_count = next;
  if (!s.target.publish(target)) {
    ++s.mailbox_rejected;
    j.published = 0;
  }
  j.end = s.now();
  return {};
}
}  // namespace isaac::os::ops
