/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Must fail to compile: a GraphServiceHandler passed to the overload that serves a plain handler.
#include <std_srvs/srv/trigger.hpp>

#include <holoscan/robotics/ros2/ros2_bridge.h>

namespace isaac::os::ros2_bridge {
namespace {

class PoseGraphHandler final
    : public GraphServiceHandler<std_srvs::srv::Trigger, isaac::PoseCpuT, isaac::PoseCpuT> {
 public:
  holoscan::expected<RequestHsdk, holoscan::Error> to_request(const Request&) override {
    return RequestHsdk{};
  }
  Response to_response(const holoscan::expected<ResponseHsdk, holoscan::Error>&) override {
    return Response{};
  }
};

void Wire(Ros2Bridge& bridge) { bridge.serve("/x", PoseGraphHandler{}); }

}  // namespace
}  // namespace isaac::os::ros2_bridge

int main() { return 0; }
