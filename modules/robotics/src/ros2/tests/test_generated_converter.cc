/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <functional>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rcl_interfaces/msg/parameter_value.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joy_feedback_array.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#include <holoscan/time/realtime_clock.hpp>

#include "ros2_diagnostic_msgs_diagnostic_array_converter.h"
#include "ros2_rcl_interfaces_parameter_descriptor_converter.h"
#include "ros2_rcl_interfaces_parameter_value_converter.h"
#include "ros2_sensor_msgs_battery_state_converter.h"
#include "ros2_sensor_msgs_imu_converter.h"
#include "ros2_sensor_msgs_joy_feedback_array_converter.h"
#include "ros2_shape_msgs_solid_primitive_converter.h"
#include "ros2_std_msgs_empty_converter.h"

namespace isaac::os::ops {
namespace {

class BatterySinkOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.input(in, "in").queue_depth(1U); }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract contract;
    contract.trigger(holoscan::OnEach{in});
    return contract;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto sample = in.receive();
    return sample ? holoscan::expected<void, holoscan::Error>{}
                  : holoscan::make_unexpected(sample.error());
  }
  holoscan::Input<ros2::sensor_msgs::BatteryStateT> in;
};

class ImuSourceOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.output(out, "out"); }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract contract;
    contract.trigger(holoscan::OnClock{.period = std::chrono::milliseconds(20)});
    return contract;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    return out.emit(ros2::sensor_msgs::ImuT{});
  }
  holoscan::Output<ros2::sensor_msgs::ImuT> out;
};

}  // namespace
}  // namespace isaac::os::ops

namespace isaac::os::ros2_bridge {
namespace {

// The generated header names a plain converter next to the mirror type.
static_assert(PlainConverter<ros2::sensor_msgs::BatteryStateConverter>);
static_assert(PlainConverter<ros2::sensor_msgs::ImuConverter>);

TEST(GeneratedConverter, RoundTripsNestedMessagesStringsAndSequences) {
  sensor_msgs::msg::BatteryState msg;
  msg.header.stamp.sec = 12;
  msg.header.stamp.nanosec = 345;
  msg.header.frame_id = "battery_link";
  msg.voltage = 24.5F;
  msg.cell_voltage = {4.1F, 4.2F, 4.3F};
  msg.present = true;
  msg.location = "bay 2";

  const auto hsdk = ros2::sensor_msgs::BatteryStateConverter::to_hsdk(msg);
  ASSERT_NE(hsdk.header, nullptr);
  ASSERT_NE(hsdk.header->stamp, nullptr);
  EXPECT_EQ(hsdk.header->stamp->sec, 12);
  EXPECT_EQ(hsdk.header->frame_id, "battery_link");
  EXPECT_EQ(hsdk.cell_voltage.size(), 3U);

  const auto back = ros2::sensor_msgs::BatteryStateConverter::to_ros2(hsdk);
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, msg);
}

TEST(GeneratedConverter, RoundTripsFixedSizeArrays) {
  sensor_msgs::msg::Imu msg;
  msg.header.frame_id = "imu_link";
  msg.orientation.w = 0.5;
  msg.linear_acceleration.z = 9.81;
  for (std::size_t i = 0; i < msg.orientation_covariance.size(); ++i) {
    msg.orientation_covariance[i] = static_cast<double>(i) * 0.25;
  }

  const auto back =
      ros2::sensor_msgs::ImuConverter::to_ros2(ros2::sensor_msgs::ImuConverter::to_hsdk(msg));
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, msg);
}

TEST(GeneratedConverter, ReportsAFixedSizeArrayOfTheWrongLength) {
  auto hsdk = ros2::sensor_msgs::ImuConverter::to_hsdk(sensor_msgs::msg::Imu{});
  hsdk.orientation_covariance.resize(3);

  const auto result = ros2::sensor_msgs::ImuConverter::to_ros2(hsdk);
  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().message.find("orientation_covariance"), std::string::npos);
}

TEST(GeneratedConverter, LeavesAnUnsetFixedSizeArrayAtItsDefault) {
  // FlatBuffers cannot tell an unset vector from an empty one, so an empty one means unset.
  auto hsdk = ros2::sensor_msgs::ImuConverter::to_hsdk(sensor_msgs::msg::Imu{});
  hsdk.orientation_covariance.clear();

  const auto result = ros2::sensor_msgs::ImuConverter::to_ros2(hsdk);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->orientation_covariance, sensor_msgs::msg::Imu{}.orientation_covariance);
}

TEST(GeneratedConverter, LeavesUnsetNestedMessagesAtTheirDefaults) {
  ros2::sensor_msgs::BatteryStateT hsdk;
  hsdk.voltage = 3.0F;

  const auto back = ros2::sensor_msgs::BatteryStateConverter::to_ros2(hsdk);
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(back->voltage, 3.0F);
  EXPECT_EQ(back->header, std_msgs::msg::Header{});
}

// Field kinds the BatteryState and Imu tests above do not reach, on real ROS 2 messages.
TEST(GeneratedConverter, RoundTripsEveryKindOfSequenceAndScalar) {
  rcl_interfaces::msg::ParameterValue msg;
  msg.type = rcl_interfaces::msg::ParameterType::PARAMETER_STRING_ARRAY;
  msg.bool_value = true;
  msg.integer_value = -9000000000;
  msg.double_value = 2.5;
  msg.string_value = "text";
  msg.byte_array_value = {0, 7, 255};
  msg.bool_array_value = {true, false, true};  // std::vector<bool> on both sides
  msg.integer_array_value = {1, -2, 3};
  msg.double_array_value = {0.5, 1.5};
  msg.string_array_value = {"a", "", "c"};

  using Converter = ros2::rcl_interfaces::ParameterValueConverter;
  const auto back = Converter::to_ros2(Converter::to_hsdk(msg));
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, msg);
}

TEST(GeneratedConverter, RoundTripsAVectorOfMessagesThatHoldVectors) {
  diagnostic_msgs::msg::DiagnosticArray msg;
  msg.header.frame_id = "robot";
  msg.status.resize(2);
  msg.status[0].level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
  msg.status[0].name = "motor";
  msg.status[0].values.resize(2);
  msg.status[0].values[1].key = "temperature";
  msg.status[0].values[1].value = "71";
  msg.status[1].name = "camera";

  using Converter = ros2::diagnostic_msgs::DiagnosticArrayConverter;
  const auto back = Converter::to_ros2(Converter::to_hsdk(msg));
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, msg);
}

TEST(GeneratedConverter, RoundTripsAMessageWithOnlyAVectorOfMessages) {
  sensor_msgs::msg::JoyFeedbackArray msg;
  msg.array.resize(2);
  msg.array[1].type = sensor_msgs::msg::JoyFeedback::TYPE_RUMBLE;
  msg.array[1].intensity = 0.75F;

  using Converter = ros2::sensor_msgs::JoyFeedbackArrayConverter;
  const auto back = Converter::to_ros2(Converter::to_hsdk(msg));
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, msg);
}

// An empty message has no field for either parameter of either function to use.
TEST(GeneratedConverter, RoundTripsAnEmptyMessage) {
  using Converter = ros2::std_msgs::EmptyConverter;
  const auto back = Converter::to_ros2(Converter::to_hsdk(std_msgs::msg::Empty{}));
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(*back, std_msgs::msg::Empty{});
}

// A ROS 2 bounded vector throws once it is asked to hold more than its bound. The mirror has no
// bound, so a producer can build a message that breaks it; that must come back as an error, since
// an exception here would leave the relay thread and end the process.
TEST(GeneratedConverter, ReportsABoundedVectorThatIsTooLong) {
  using Converter = ros2::shape_msgs::SolidPrimitiveConverter;
  ros2::shape_msgs::SolidPrimitiveT hsdk;
  hsdk.dimensions = {1.0, 2.0, 3.0};
  const auto within = Converter::to_ros2(hsdk);
  ASSERT_TRUE(within.has_value());
  EXPECT_EQ(within->dimensions.size(), 3U);

  hsdk.dimensions = {1.0, 2.0, 3.0, 4.0};
  EXPECT_NO_THROW({
    const auto result = Converter::to_ros2(hsdk);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("dimensions"), std::string::npos);
    EXPECT_NE(result.error().message.find("bound of 3"), std::string::npos);
    // Names the message, so a log line says which topic's type broke its bound.
    EXPECT_NE(result.error().message.find("shape_msgs/msg/SolidPrimitive"), std::string::npos);
  });
}

TEST(GeneratedConverter, ReportsABoundedVectorOfMessagesThatIsTooLong) {
  using Converter = ros2::rcl_interfaces::ParameterDescriptorConverter;
  ros2::rcl_interfaces::ParameterDescriptorT hsdk;
  hsdk.floating_point_range.push_back(
      std::make_shared<ros2::rcl_interfaces::FloatingPointRangeT>());
  ASSERT_TRUE(Converter::to_ros2(hsdk).has_value());

  hsdk.floating_point_range.push_back(
      std::make_shared<ros2::rcl_interfaces::FloatingPointRangeT>());
  EXPECT_NO_THROW({
    const auto result = Converter::to_ros2(hsdk);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("floating_point_range"), std::string::npos);
  });
}

class WiringGraph final : public holoscan::Graph {
 public:
  using Body = std::function<void(WiringGraph&)>;
  explicit WiringGraph(Body body) : Graph("generated_converter_wiring"), body_(std::move(body)) {}

 private:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));
    body_(*this);
  }

 private:
  Body body_;
};

// A generated converter is named in the call like a shipped one, in both directions.
TEST(GeneratedConverter, WiresInBothDirections) {
  Ros2Bridge bridge("generated_converter_node");
  WiringGraph graph([&](WiringGraph& self) {
    auto sink = self.op<ops::BatterySinkOp>("sink");
    auto source = self.op<ops::ImuSourceOp>("source");
    bridge.from_ros2<ros2::sensor_msgs::BatteryStateConverter>(
        self, sink->in, {.port_name = "battery", .ros2_topic = "/generated_battery"});
    bridge.to_ros2<ros2::sensor_msgs::ImuConverter>(
        self, source->out, {.port_name = "imu", .ros2_topic = "/generated_imu"});
  });
  EXPECT_TRUE(holoscan::compile(graph).ok());
}

}  // namespace
}  // namespace isaac::os::ros2_bridge
