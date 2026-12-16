/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Must fail to compile: a GraphRoute whose request port type is not the handler's request type.
#include <std_srvs/srv/trigger.hpp>

#include <holoscan/robotics/ros2/default_converters.h>
#include <holoscan/robotics/ros2/ros2_bridge.h>

namespace isaac::os::ros2_bridge {
namespace {

class PoseGraphHandler final
    : public GraphServiceHandler<std_srvs::srv::Trigger, PoseCpuT, PoseCpuT> {
 public:
  holoscan::expected<RequestHsdk, holoscan::Error> to_request(const Request&) override {
    return RequestHsdk{};
  }
  Response to_response(const holoscan::expected<ResponseHsdk, holoscan::Error>&) override {
    return Response{};
  }
};

// The handler injects a PoseCpu, but this route's request input takes a TwistCpu.
void Wire(Ros2Bridge& bridge, holoscan::Graph& graph, const holoscan::Input<TwistCpuT>& in,
          const holoscan::Output<PoseCpuT>& out) {
  bridge.serve("/x", PoseGraphHandler{}, GraphRoute{graph, in, out});
}

}  // namespace
}  // namespace isaac::os::ros2_bridge

int main() { return 0; }
