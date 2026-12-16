/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <fmt/format.h>
#include <holoscan/core/graph.hpp>
#include <holoscan/robotics/ros2/default_converters.h>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#include <holoscan/time/realtime_clock.hpp>

#include "applications/ros2_bridge_reference/image_check_op.h"
#include "applications/ros2_bridge_reference/image_generator_op.h"
#include "applications/ros2_bridge_reference/pose_generator_op.h"
#include "applications/ros2_bridge_reference/pose_logger_op.h"
#include "applications/ros2_bridge_reference/pose_snapshot_op.h"
#include "ros2_geometry_msgs_pose_stamped_converter.h"

namespace isaac::os::ros2_bridge_reference {

// PoseGeneratorOp -> to_ros2 -> kPoseOutRos2Topic: what the graph publishes out to ROS2.
inline constexpr char kPoseOutRos2Topic[] = "/ros2_bridge_reference/pose_out";
// kPoseInRos2Topic -> from_ros2 -> PoseLoggerOp: what the graph subscribes back in from ROS2.
// A distinct topic from kPoseOutRos2Topic -- main.cc's PoseRelayNode is the external ROS2
// participant that bridges the two, republishing everything it receives on the former back out on
// the latter.
inline constexpr char kPoseInRos2Topic[] = "/ros2_bridge_reference/pose_in";

// A service answered in plain C++, and one answered by the graph (PoseSnapshotOp).
inline constexpr char kPingService[] = "/ros2_bridge_reference/ping";
inline constexpr char kCaptureService[] = "/ros2_bridge_reference/capture_pose";

#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
// The GPU image path, present only when ros2_bridge has the CUDA buffer backend. ImageGeneratorOp
// -> to_ros2 -> kImageOutRos2Topic -> ImageRelayNode -> kImageInRos2Topic -> from_ros2 ->
// ImageCheckOp, with the pixels in GPU memory the whole way.
inline constexpr char kImageOutRos2Topic[] = "/ros2_bridge_reference/image_out";
inline constexpr char kImageInRos2Topic[] = "/ros2_bridge_reference/image_in";
#endif

// A service the app answers in plain C++: no graph involved, so it also shows how a service can be
// mocked.
class PingHandler final : public holoscan::robotics::ros2::ServiceHandler<std_srvs::srv::Trigger> {
 public:
  Response handle(const Request&) override {
    Response response;
    response.success = true;
    response.message = "pong";
    return response;
  }
};

// A service the graph answers. A Trigger request carries no data, so to_request() builds the
// message that goes into the graph from outside information instead: here, the time the call was
// made. to_response() renders the pose the graph answers with into the Trigger response, or says
// why there is none.
class CaptureHandler final
    : public holoscan::robotics::ros2::GraphServiceHandler<std_srvs::srv::Trigger, isaac::PoseCpuT,
                                                           isaac::PoseCpuT> {
 public:
  holoscan::expected<RequestHsdk, holoscan::Error> to_request(const Request&) override {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    isaac::PoseCpuT request;
    request.position = holoscan::schema::Vector3d(0.0, 0.0, 0.0);
    request.orientation = holoscan::schema::Quaterniond(0.0, 0.0, 0.0, 1.0);
    request.header = std::make_shared<holoscan::schema::HeaderT>();
    request.header->frame_id = "world";
    request.header->capture_timestamp_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    return request;
  }

  Response to_response(const holoscan::expected<ResponseHsdk, holoscan::Error>& reply) override {
    Response response;
    if (!reply) {
      response.success = false;
      response.message =
          fmt::format("capture failed: {}", holoscan::runtime_error_message(reply.error()));
      return response;
    }
    const ResponseHsdk& pose = *reply;
    response.success = true;
    response.message = fmt::format("pose snapshot {} at ({:.1f}, {:.1f}, {:.1f})",
                                   static_cast<std::int64_t>(pose.position.x()), pose.position.x(),
                                   pose.position.y(), pose.position.z());
    return response;
  }
};

// Minimal worked example of the Holoscan Robotics ROS 2 bridge: PoseGeneratorOp emits the generated
// mirror of a geometry_msgs/PoseStamped, to_ros2 publishes it as a geometry_msgs/PoseStamped on
// kPoseOutRos2Topic, from_ros2 subscribes kPoseInRos2Topic back into the graph, and PoseLoggerOp
// logs what came back -- a full Holoscan -> ROS2 -> Holoscan round trip through a genuinely
// external ROS2 node (main.cc's PoseRelayNode), which is how ros2_bridge is meant to be used:
// talking to a ROS2 participant outside the graph, not looping a topic back to itself. It also
// serves two ROS2 services: a plain C++ ping, and a pose capture that the graph answers.
//
// With `with_cuda_image` (only available when ros2_bridge has the CUDA buffer backend) the graph
// also round-trips a 640x480 Image through ROS2 as a CUDA buffer; see ImageGeneratorOp. The caller
// must then bind the image topics' devices when it compiles (main.cc).
class ReferenceGraph final : public holoscan::Graph {
 public:
  explicit ReferenceGraph(holoscan::robotics::ros2::Ros2Bridge& bridge,
                          bool with_cuda_image = false)
      : Graph("ros2_bridge_reference"), bridge_(bridge), with_cuda_image_(with_cuda_image) {}

 protected:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));

    auto generator = op<PoseGeneratorOp>("pose_generator");
    bridge_.to_ros2<ros2::geometry_msgs::PoseStampedConverter>(
        *this, generator->out_pose, {.port_name = "out_pose", .ros2_topic = kPoseOutRos2Topic});

    auto logger = op<PoseLoggerOp>("pose_logger");
    bridge_.from_ros2<ros2::geometry_msgs::PoseStampedConverter>(
        *this, logger->in_pose, {.port_name = "in_pose", .ros2_topic = kPoseInRos2Topic});

    // A plain C++ service, and a service answered by the graph: the call becomes a PoseCpu on
    // snapshot->in_request, and the pose PoseSnapshotOp emits on out_response becomes the response.
    bridge_.serve(kPingService, PingHandler{});
    auto snapshot = op<PoseSnapshotOp>("pose_snapshot");
    bridge_.serve(
        {.name = kCaptureService, .timeout = std::chrono::seconds(5)}, CaptureHandler{},
        holoscan::robotics::ros2::GraphRoute{*this, snapshot->in_request, snapshot->out_response});

#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
    if (with_cuda_image_) {
      // memory_kind = kCudaDevice keeps the pixels in GPU memory on both sides of the bridge.
      auto image_generator = op<ImageGeneratorOp>("image_generator", bridge_.pool_device());
      bridge_.to_ros2<holoscan::robotics::ros2::ImageConverter>(
          *this, image_generator->out_image,
          {.port_name = "out_image",
           .ros2_topic = kImageOutRos2Topic,
           .memory_kind = holoscan::robotics::ros2::Ros2MemoryKind::kCudaDevice});

      auto image_check = op<ImageCheckOp>("image_check");
      // The default publisher_memory (kCudaDevice) matches the relay node, which publishes CUDA
      // buffers.
      bridge_.from_ros2<holoscan::robotics::ros2::ImageConverter>(
          *this, image_check->in_image,
          {.port_name = "in_image",
           .ros2_topic = kImageInRos2Topic,
           .memory_kind = holoscan::robotics::ros2::Ros2MemoryKind::kCudaDevice});
    }
#endif
  }

 private:
  holoscan::robotics::ros2::Ros2Bridge& bridge_;
  [[maybe_unused]] bool with_cuda_image_;
};

}  // namespace isaac::os::ros2_bridge_reference
