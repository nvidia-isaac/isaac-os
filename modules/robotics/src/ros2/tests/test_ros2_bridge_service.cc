/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <memory>
#include <std_srvs/srv/trigger.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#include <rclcpp/rclcpp.hpp>

#include "blocked_handler.h"

namespace isaac::os::ros2_bridge {
namespace {

using Trigger = std_srvs::srv::Trigger;
using namespace std::chrono_literals;

// A graph with nothing in it: a pure handler does not touch the graph, but start() still needs a
// compiled plan's endpoint catalog.
class EmptyGraph final : public holoscan::Graph {
 public:
  EmptyGraph() : Graph("service_test") {}

 private:
  void compose() override {
    // Nothing to compose: the handlers under test do not touch the graph.
  }
};

class PingHandler final : public ServiceHandler<Trigger> {
 public:
  explicit PingHandler(std::shared_ptr<std::atomic<int>> calls = nullptr)
      : calls_(std::move(calls)) {}
  Response handle(const Request&) override {
    if (calls_) ++*calls_;
    Response response;
    response.success = true;
    response.message = "pong";
    return response;
  }

 private:
  std::shared_ptr<std::atomic<int>> calls_;
};

class RefusingHandler final : public ServiceHandler<Trigger> {
 public:
  Response handle(const Request&) override {
    Response response;
    response.success = false;
    response.message = "refused";
    return response;
  }
};

// Throws something that is not a std::exception: nothing may escape a service's thread.
class ThrowingHandler final : public ServiceHandler<Trigger> {
 public:
  Response handle(const Request&) override { throw 42; }
};

// Calls `service_name` from an external node and returns the response, or nullptr if none arrived.
std::shared_ptr<Trigger::Response> CallTrigger(const std::string& service_name,
                                               std::chrono::seconds limit = 5s) {
  auto node = std::make_shared<rclcpp::Node>(
      "service_test_client_" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  auto client = node->create_client<Trigger>(service_name);
  if (!client->wait_for_service(limit)) return nullptr;
  auto future = client->async_send_request(std::make_shared<Trigger::Request>());
  if (rclcpp::spin_until_future_complete(node, future, limit) !=
      rclcpp::FutureReturnCode::SUCCESS) {
    return nullptr;
  }
  return future.get();
}

TEST(Ros2BridgeService, APlainHandlerAnswersAnExternalClient) {
  EnsureRclcppInit();
  auto calls = std::make_shared<std::atomic<int>>(0);
  Ros2Bridge bridge("service_pure_bridge_node");
  EmptyGraph graph;
  bridge.serve("/service_test/ping", PingHandler{calls});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  const auto response = CallTrigger("/service_test/ping");
  ASSERT_NE(response, nullptr);
  EXPECT_TRUE(response->success);
  EXPECT_EQ(response->message, "pong");
  EXPECT_EQ(calls->load(), 1);
}

TEST(Ros2BridgeService, ABlockedServiceDoesNotDelayAnotherService) {
  EnsureRclcppInit();
  auto gate = std::make_shared<CallGate>();
  Ros2Bridge bridge("service_independent_bridge_node");
  ScopedRelease release_on_exit(*gate);
  EmptyGraph graph;
  bridge.serve("/service_test/blocked", BlockedHandler{gate});
  bridge.serve("/service_test/fast", PingHandler{});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  auto blocked_node = std::make_shared<rclcpp::Node>("service_independent_blocked_client");
  auto blocked_client = blocked_node->create_client<Trigger>("/service_test/blocked");
  ASSERT_TRUE(blocked_client->wait_for_service(5s));
  auto blocked_future = blocked_client->async_send_request(std::make_shared<Trigger::Request>());
  ASSERT_TRUE(gate->wait_until_entered(5s)) << "the call never reached its handler";

  // The first service's call is still held, so this answer cannot have waited for it.
  const auto fast = CallTrigger("/service_test/fast");
  ASSERT_NE(fast, nullptr);
  EXPECT_EQ(fast->message, "pong");

  gate->release();
  EXPECT_EQ(rclcpp::spin_until_future_complete(blocked_node, blocked_future, 5s),
            rclcpp::FutureReturnCode::SUCCESS);
}

TEST(Ros2BridgeService, AHandlerCanAnswerWithAFailureResponse) {
  EnsureRclcppInit();
  Ros2Bridge bridge("service_failure_bridge_node");
  EmptyGraph graph;
  bridge.serve("/service_test/refuse", RefusingHandler{});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  const auto response = CallTrigger("/service_test/refuse");
  ASSERT_NE(response, nullptr);
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "refused");
}

TEST(Ros2BridgeService, AServiceAnswersAgainAfterTheBridgeIsStoppedAndStartedAgain) {
  EnsureRclcppInit();
  auto calls = std::make_shared<std::atomic<int>>(0);
  Ros2Bridge bridge("service_restart_bridge_node");
  EmptyGraph graph;
  bridge.serve("/service_test/restart", PingHandler{calls});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());

  bridge.start(plan.endpoint_catalog());
  const auto first = CallTrigger("/service_test/restart");
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->message, "pong");
  bridge.stop();
  bridge.stop();  // Safe to repeat.

  bridge.start(plan.endpoint_catalog());
  const auto second = CallTrigger("/service_test/restart");
  ASSERT_NE(second, nullptr);
  EXPECT_TRUE(second->success);
  EXPECT_EQ(second->message, "pong");
  EXPECT_EQ(calls->load(), 2);
}

TEST(Ros2BridgeService, ADuplicateServiceNameThrows) {
  Ros2Bridge bridge("service_duplicate_bridge_node");
  bridge.serve("/service_test/dup", PingHandler{});
  EXPECT_THROW(bridge.serve("/service_test/dup", PingHandler{}), std::runtime_error);
}

TEST(Ros2BridgeService, AnEmptyServiceNameThrows) {
  Ros2Bridge bridge("service_empty_bridge_node");
  EXPECT_THROW(bridge.serve("", PingHandler{}), std::invalid_argument);
}

TEST(Ros2BridgeService, ANonPositiveTimeoutThrows) {
  Ros2Bridge bridge("service_timeout_bridge_node");
  EXPECT_THROW(bridge.serve({.name = "/service_test/zero", .timeout = 0ms}, PingHandler{}),
               std::invalid_argument);
}

TEST(Ros2BridgeService, AHandlerThatThrowsIsAnsweredWithADefaultResponseAndTheServiceStaysUp) {
  EnsureRclcppInit();
  Ros2Bridge bridge("service_throws_bridge_node");
  EmptyGraph graph;
  bridge.serve("/service_test/throws", ThrowingHandler{});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  const auto first = CallTrigger("/service_test/throws");
  ASSERT_NE(first, nullptr);
  EXPECT_FALSE(first->success);  // A value-initialized response.
  EXPECT_TRUE(first->message.empty());
  const auto second = CallTrigger("/service_test/throws");  // The service's thread is still up.
  ASSERT_NE(second, nullptr);
  EXPECT_FALSE(second->success);
}

}  // namespace
}  // namespace isaac::os::ros2_bridge
