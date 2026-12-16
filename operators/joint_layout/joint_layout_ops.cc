/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/joint_layout/joint_layout_ops.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include <holoscan/logger/logger.hpp>
#include <holoscan/sensor_io/provenance.hpp>

namespace isaac::os::ops {

void JointCommandCombinerOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(primary_command, "in_primary_joint_command").queue_depth(1U);
  spec.input(overlay_command, "in_overlay_joint_command").queue_depth(1U);
  spec.output(command, "out_joint_command");
}

holoscan::Contract JointCommandCombinerOp::contract() const {
  holoscan::Contract contract;
  contract.trigger(holoscan::OnEach{primary_command});
  // LatestWithin consumes each overlay sample once. SafeDefault keeps primary ticks running between
  // samples, while the operator cache preserves the latest overlay command.
  contract.input(overlay_command,
                 holoscan::LatestWithin{.max_age = std::chrono::nanoseconds::max()});
  contract.on_missing(overlay_command, holoscan::SafeDefault{});
  return contract;
}

void JointCommandCombinerOp::start() {
  const auto& config = params();
  if (config.joint_order.empty()) {
    throw std::runtime_error("The joint order must not be empty.");
  }

  const std::unordered_set<std::string> primary_joints(config.joint_names_from_primary.begin(),
                                                       config.joint_names_from_primary.end());
  const std::unordered_set<std::string> overlay_joints(config.joint_names_from_overlay.begin(),
                                                       config.joint_names_from_overlay.end());
  if (primary_joints.size() != config.joint_names_from_primary.size() ||
      overlay_joints.size() != config.joint_names_from_overlay.size()) {
    throw std::runtime_error("Each configured joint must appear only once in its command group.");
  }

  take_from_overlay_.clear();
  take_from_overlay_.reserve(config.joint_order.size());
  for (const auto& name : config.joint_order) {
    const bool from_primary = primary_joints.contains(name);
    const bool from_overlay = overlay_joints.contains(name);
    if (from_primary == from_overlay) {
      throw std::runtime_error("Joint '" + name + "' must belong to exactly one command group.");
    }
    take_from_overlay_.push_back(from_overlay);
  }
  cached_overlay_command_ = {};
  cached_overlay_flags_ = holoscan::SampleFlags::kNone;
  overlay_seen_ = false;
  first_tick_time_ = {};
  first_tick_seen_ = false;
}

bool JointCommandCombinerOp::command_size_is_valid(
    const isaac::JointCommandCpuT& value) const noexcept {
  const std::size_t count = take_from_overlay_.size();
  return value.position.size() >= count && value.velocity.size() >= count &&
         value.effort.size() >= count && value.kp.size() >= count && value.kd.size() >= count;
}

holoscan::expected<void, holoscan::Error> JointCommandCombinerOp::compute(
    holoscan::ExecutionContext&) {
  if (!overlay_command.is_missing()) {
    auto selected = overlay_command.receive();
    if (!selected) {
      return holoscan::make_unexpected(std::move(selected).error());
    }
    if (selected->metadata.valid() && command_size_is_valid(selected->data)) {
      cached_overlay_command_ = std::move(selected->data);
      cached_overlay_flags_ = selected->metadata.flags;
      overlay_seen_ = true;
    } else {
      HOLOSCAN_LOG_ERROR(
          "The overlay joint command is invalid or has fewer values than the configured joint "
          "count; retaining the previous overlay command.");
    }
  }

  auto received_primary = primary_command.receive();
  if (!received_primary) {
    return holoscan::make_unexpected(std::move(received_primary).error());
  }
  if (!received_primary->metadata.valid() || !command_size_is_valid(received_primary->data)) {
    HOLOSCAN_LOG_ERROR(
        "The primary joint command is invalid or has fewer values than the configured joint count; "
        "no combined command was sent.");
    return {};
  }

  if (!first_tick_seen_) {
    // Enable the learned-policy overlay after real elapsed time, independent of the runtime clock.
    first_tick_seen_ = true;
    first_tick_time_ = std::chrono::steady_clock::now();
  }
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - first_tick_time_).count();
  const bool use_overlay = overlay_seen_ && elapsed_s >= params().overlay_startup_delay_s;

  isaac::JointCommandCpuT combined = std::move(received_primary->data);
  if (use_overlay) {
    for (std::size_t index = 0; index < take_from_overlay_.size(); ++index) {
      if (!take_from_overlay_[index]) {
        continue;
      }
      combined.position[index] = cached_overlay_command_.position[index];
      combined.velocity[index] = cached_overlay_command_.velocity[index];
      combined.effort[index] = cached_overlay_command_.effort[index];
      combined.kp[index] = cached_overlay_command_.kp[index];
      combined.kd[index] = cached_overlay_command_.kd[index];
    }
  }
  const holoscan::SampleMetadata& primary_metadata = received_primary->metadata;
  const holoscan::TimePoint command_source = primary_metadata.capture_time();
  holoscan::EmitOptions options{
      .flags = primary_metadata.flags |
               (use_overlay ? cached_overlay_flags_ : holoscan::SampleFlags::kNone)};
  // The fallback remains usable, but does not yet contain all configured command sources.
  if (!use_overlay && !params().joint_names_from_overlay.empty()) {
    options.flags |= holoscan::SampleFlags::kDegraded;
  }
  if (command_source.valid()) {
    options.capture_time = command_source;
  }
  if (primary_metadata.frame_id != 0U) {
    options.frame_id = primary_metadata.frame_id;
  }
  if (primary_metadata.trace_id != 0U) {
    options.trace = holoscan::TraceContext::root(primary_metadata.trace_id);
  }
  return command.emit(std::move(combined), options);
}

namespace {

std::vector<float> joined(const std::vector<float>& head, const std::vector<float>& tail) {
  std::vector<float> values;
  values.reserve(head.size() + tail.size());
  values.insert(values.end(), head.begin(), head.end());
  values.insert(values.end(), tail.begin(), tail.end());
  return values;
}

std::vector<float> slice(const std::vector<float>& values, std::size_t first, std::size_t count) {
  const auto begin = values.begin() + static_cast<std::ptrdiff_t>(first);
  return {begin, begin + static_cast<std::ptrdiff_t>(count)};
}

bool has_joints(const isaac::JointCommandCpuT& command, std::size_t count) {
  return command.position.size() == count && command.velocity.size() == count &&
         command.effort.size() == count && command.kp.size() == count && command.kd.size() == count;
}

}  // namespace

std::optional<isaac::JointStateCpuT> join_joint_states(const isaac::JointStateCpuT& body,
                                                       const isaac::JointStateCpuT& hands,
                                                       std::size_t body_count,
                                                       std::size_t hand_count) {
  if (body.position.size() != body_count || body.velocity.size() != body_count ||
      hands.position.size() != hand_count || hands.velocity.size() != hand_count) {
    return std::nullopt;
  }
  isaac::JointStateCpuT state;
  state.position = joined(body.position, hands.position);
  state.velocity = joined(body.velocity, hands.velocity);
  if (body.effort.size() == body_count && hands.effort.size() == hand_count) {
    state.effort = joined(body.effort, hands.effort);
  }
  return state;
}

std::optional<isaac::JointCommandCpuT> extend_joint_command(const isaac::JointCommandCpuT& command,
                                                            std::size_t command_count,
                                                            std::size_t count, float position,
                                                            float kp, float kd) {
  if (!has_joints(command, command_count)) {
    return std::nullopt;
  }
  isaac::JointCommandCpuT extended = command;
  extended.position.insert(extended.position.end(), count, position);
  extended.velocity.insert(extended.velocity.end(), count, 0.0F);
  extended.effort.insert(extended.effort.end(), count, 0.0F);
  extended.kp.insert(extended.kp.end(), count, kp);
  extended.kd.insert(extended.kd.end(), count, kd);
  return extended;
}

std::optional<std::pair<isaac::JointCommandCpuT, isaac::JointCommandCpuT>> split_joint_command(
    const isaac::JointCommandCpuT& command, std::size_t head_count, std::size_t tail_count) {
  if (head_count > std::numeric_limits<std::size_t>::max() - tail_count ||
      !has_joints(command, head_count + tail_count)) {
    return std::nullopt;
  }
  const auto part = [&command](std::size_t first, std::size_t count) {
    isaac::JointCommandCpuT result;
    result.position = slice(command.position, first, count);
    result.velocity = slice(command.velocity, first, count);
    result.effort = slice(command.effort, first, count);
    result.kp = slice(command.kp, first, count);
    result.kd = slice(command.kd, first, count);
    return result;
  };
  return std::pair{part(0U, head_count), part(head_count, tail_count)};
}

void JointStateJoinOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(body_state, "in_body_state").queue_depth(1U);
  spec.input(hand_state, "in_hand_state").queue_depth(1U);
  spec.output(joint_state, "out_joint_state");
}

holoscan::Contract JointStateJoinOp::contract() const {
  holoscan::Contract contract;
  contract.trigger(holoscan::OnEach{body_state});
  contract.input(hand_state, holoscan::LatestWithin{.max_age = max_hand_age_});
  // Slower hand feedback can be reused until the hand session's freshness deadline.
  contract.on_missing(hand_state, holoscan::ReuseLast{max_hand_age_});
  return contract;
}

holoscan::expected<void, holoscan::Error> JointStateJoinOp::compute(holoscan::ExecutionContext&) {
  auto hands = hand_state.receive();
  if (!hands) return holoscan::make_unexpected(std::move(hands).error());
  auto body = body_state.receive();
  if (!body) {
    return holoscan::make_unexpected(std::move(body).error());
  }
  auto state = join_joint_states(body->data, hands->data, body_count_, hand_count_);
  if (!state) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kInvalidArgument,
        std::format("The body joint state has {} position values and {} velocity values "
                    "(expected {} of each); the hand joint state has {} position values and "
                    "{} velocity values (expected {} of each).",
                    body->data.position.size(), body->data.velocity.size(), body_count_,
                    hands->data.position.size(), hands->data.velocity.size(), hand_count_)});
  }
  auto options = holoscan::sensor_io::derive_from(body->metadata);
  options.flags |= hands->metadata.flags & holoscan::SampleFlags::kDegraded;
  return joint_state.emit(std::move(*state), options);
}

void JointCommandExtendOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(command, "in_joint_command").queue_depth(1U);
  spec.output(extended_command, "out_joint_command");
}

holoscan::expected<void, holoscan::Error> JointCommandExtendOp::compute(
    holoscan::ExecutionContext&) {
  auto received = command.receive();
  if (!received) {
    return holoscan::make_unexpected(std::move(received).error());
  }
  auto extended = extend_joint_command(received->data, command_count_, count_, position_, kp_, kd_);
  if (!extended) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kInvalidArgument,
        std::format("The body command has {} position values, {} velocity values, "
                    "{} effort values, {} proportional gains, and {} derivative gains; "
                    "expected {} of each.",
                    received->data.position.size(), received->data.velocity.size(),
                    received->data.effort.size(), received->data.kp.size(),
                    received->data.kd.size(), command_count_)});
  }
  return extended_command.emit(std::move(*extended),
                               holoscan::sensor_io::derive_from(received->metadata));
}

void JointCommandSplitOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(command, "in_joint_command").queue_depth(1U);
  spec.output(body_command, "out_body_command");
  spec.output(hand_command, "out_hand_command");
}

holoscan::expected<void, holoscan::Error> JointCommandSplitOp::compute(
    holoscan::ExecutionContext&) {
  auto received = command.receive();
  if (!received) {
    return holoscan::make_unexpected(std::move(received).error());
  }
  auto parts = split_joint_command(received->data, body_count_, hand_count_);
  if (!parts) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kInvalidArgument,
        std::format("The robot command has {} position values, {} velocity values, "
                    "{} effort values, {} proportional gains, and {} derivative gains; "
                    "expected {} body joints and {} hand joints in each field.",
                    received->data.position.size(), received->data.velocity.size(),
                    received->data.effort.size(), received->data.kp.size(),
                    received->data.kd.size(), body_count_, hand_count_)});
  }
  if (auto emitted = body_command.emit(std::move(parts->first),
                                       holoscan::sensor_io::derive_from(received->metadata));
      !emitted) {
    return emitted;
  }
  return hand_command.emit(std::move(parts->second),
                           holoscan::sensor_io::derive_from(received->metadata));
}

}  // namespace isaac::os::ops
