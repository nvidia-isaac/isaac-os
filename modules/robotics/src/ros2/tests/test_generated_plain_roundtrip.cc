/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <sensor_msgs/msg/battery_state.hpp>
#include <stop_token>
#include <string>
#include <thread>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#include <holoscan/time/realtime_clock.hpp>
#include <rclcpp/rclcpp.hpp>

#include "ros2_sensor_msgs_battery_state_converter.h"

namespace isaac::os::ops {
namespace {

// Echoes the generated message it receives straight back out, so the ROS2 side can observe its own
// message having crossed the graph through the generated converter in both directions.
template <typename HsdkT>
class GeneratedEchoOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(message_in, "message_in");
    spec.output(message_out, "message_out");
  }

  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto received = message_in.receive();
    if (!received) {
      return holoscan::make_unexpected(received.error());
    }
    return message_out.emit(received->data);
  }

  holoscan::Input<HsdkT> message_in;
  holoscan::Output<HsdkT> message_out;
};

}  // namespace
}  // namespace isaac::os::ops

namespace isaac::os::ros2_bridge {
namespace {

// The generated converter is named in the calls: no custom converter class and no registration.
template <typename ConverterT>
class GeneratedPlainRoundtripGraph final : public holoscan::Graph {
  using HsdkT = typename ConverterT::HsdkType;

 public:
  GeneratedPlainRoundtripGraph(Ros2Bridge& bridge, std::string in_topic, std::string out_topic)
      : Graph("generated_plain_roundtrip_test"),
        bridge_(bridge),
        in_topic_(std::move(in_topic)),
        out_topic_(std::move(out_topic)) {}

 private:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));
    auto echo = op<isaac::os::ops::GeneratedEchoOp<HsdkT>>("echo");
    bridge_.from_ros2<ConverterT>(*this, echo->message_in,
                                  {.port_name = "message_in", .ros2_topic = in_topic_});
    bridge_.to_ros2<ConverterT>(*this, echo->message_out,
                                {.port_name = "message_out", .ros2_topic = out_topic_});
  }

  Ros2Bridge& bridge_;
  std::string in_topic_;
  std::string out_topic_;
};

// Publishes `published` into the graph and returns what came back out of it, if anything did.
template <typename ConverterT>
std::optional<typename ConverterT::Ros2Type> Roundtrip(
    const std::string& name, const typename ConverterT::Ros2Type& published) {
  using Ros2T = typename ConverterT::Ros2Type;
  EnsureRclcppInit();
  const std::string in_topic = "/generated_plain_roundtrip_" + name + "_in";
  const std::string out_topic = "/generated_plain_roundtrip_" + name + "_out";

  Ros2Bridge bridge("generated_plain_roundtrip_bridge_" + name);
  GeneratedPlainRoundtripGraph<ConverterT> graph(bridge, in_topic, out_topic);
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  if (!plan.ok()) {
    ADD_FAILURE() << "the graph did not compile";
    return std::nullopt;
  }

  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);

  auto node = std::make_shared<rclcpp::Node>("generated_plain_roundtrip_external_" + name);
  auto publisher = node->create_publisher<Ros2T>(in_topic, rclcpp::QoS(10));
  std::mutex received_mutex;
  std::optional<Ros2T> received;
  auto subscription = node->create_subscription<Ros2T>(
      out_topic, rclcpp::QoS(10), [&](const std::shared_ptr<Ros2T> msg) {
        const std::scoped_lock lock(received_mutex);
        received = *msg;
      });

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::jthread spin([&](const std::stop_token& token) {
    while (!token.stop_requested()) {
      executor.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });

  // Republish until something arrives: DDS discovery between this publisher and the bridge's own
  // subscription is not instantaneous, so one publish right after setup can be dropped.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    publisher->publish(published);
    {
      const std::scoped_lock lock(received_mutex);
      if (received.has_value()) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  spin.request_stop();
  spin.join();
  run_session.request_stop();
  run_session.wait();

  const std::scoped_lock lock(received_mutex);
  return received;
}

TEST(GeneratedPlainRoundtrip, AMessageWithScalarsStringsAndSequencesCrossesTheGraph) {
  sensor_msgs::msg::BatteryState published;
  published.header.stamp.sec = 12;
  published.header.stamp.nanosec = 34;
  published.header.frame_id = "battery";
  published.voltage = 12.5F;
  published.temperature = 25.0F;
  published.current = -1.5F;
  published.charge = 3.0F;
  published.capacity = 4.0F;
  published.design_capacity = 5.0F;
  published.percentage = 0.75F;
  published.power_supply_status = sensor_msgs::msg::BatteryState::POWER_SUPPLY_STATUS_CHARGING;
  published.power_supply_health = sensor_msgs::msg::BatteryState::POWER_SUPPLY_HEALTH_GOOD;
  published.power_supply_technology = sensor_msgs::msg::BatteryState::POWER_SUPPLY_TECHNOLOGY_LION;
  published.present = true;
  published.cell_voltage = {3.5F, 3.75F, 4.0F};
  published.cell_temperature = {24.0F, 25.0F, 26.0F};
  published.location = "bay 2";
  published.serial_number = "SN-0042";

  const auto received = Roundtrip<ros2::sensor_msgs::BatteryStateConverter>("battery", published);
  ASSERT_TRUE(received.has_value());
  EXPECT_EQ(*received, published);
}

}  // namespace
}  // namespace isaac::os::ros2_bridge
