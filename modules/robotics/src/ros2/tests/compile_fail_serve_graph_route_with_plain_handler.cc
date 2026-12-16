/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Must fail to compile: a plain ServiceHandler passed to the overload that serves a graph route.
#include <std_srvs/srv/trigger.hpp>

#include <holoscan/robotics/ros2/default_converters.h>
#include <holoscan/robotics/ros2/ros2_bridge.h>

namespace isaac::os::ros2_bridge {
namespace {

class PingHandler final : public ServiceHandler<std_srvs::srv::Trigger> {
 public:
  Response handle(const Request&) override { return Response{}; }
};

void Wire(Ros2Bridge& bridge, holoscan::Graph& graph, const holoscan::Input<isaac::PoseCpuT>& in,
          const holoscan::Output<isaac::PoseCpuT>& out) {
  bridge.serve("/x", PingHandler{}, GraphRoute{graph, in, out});
}

}  // namespace
}  // namespace isaac::os::ros2_bridge

int main() { return 0; }
