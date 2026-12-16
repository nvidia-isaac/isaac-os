/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <memory>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/robotics/ros2/default_converters.h>
#include <holoscan/robotics/ros2/ros2_bridge.h>
#include <holoscan/time/realtime_clock.hpp>
#include <rclcpp/rclcpp.hpp>

#include "blocked_handler.h"

namespace isaac::os::ops {
namespace {

// What a test can change about the operator while the graph runs.
struct EchoControl {
  std::atomic<int> delay_ms{0};      // How long each request takes to answer.
  std::atomic<bool> swallow{false};  // Take requests but never answer them.
  std::atomic<int> processed{0};     // Requests that reached the operator.
  std::atomic<int> emitted{0};       // Responses the operator has sent.
};

// Answers each request with the same pose, after an optional delay: the chain a graph-routed
// service call travels (imported topic -> operator -> exported topic).
class PoseEchoOp final : public holoscan::Operator<> {
 public:
  explicit PoseEchoOp(std::shared_ptr<EchoControl> control) : control_(std::move(control)) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(in, "in");
    spec.output(out, "out");
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto received = in.receive();
    if (!received) return holoscan::make_unexpected(received.error());
    ++control_->processed;
    if (control_->swallow.load()) return {};
    const int delay = control_->delay_ms.load();
    if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    auto sent = out.emit(received->data);
    if (sent) ++control_->emitted;
    return sent;
  }

  holoscan::Input<isaac::PoseCpuT> in;
  holoscan::Output<isaac::PoseCpuT> out;

 private:
  std::shared_ptr<EchoControl> control_;
};

// Echoes JointState straight back out: the ingress -> graph -> egress chain whose callbacks a
// service call must not stall.
class JointStateEchoOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(in, "in");
    spec.output(out, "out");
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    auto received = in.receive();
    if (!received) return holoscan::make_unexpected(received.error());
    return out.emit(received->data);
  }
  holoscan::Input<isaac::JointStateCpuT> in;
  holoscan::Output<isaac::JointStateCpuT> out;
};

}  // namespace
}  // namespace isaac::os::ops

namespace isaac::os::ros2_bridge {
namespace {

using Trigger = std_srvs::srv::Trigger;
using namespace std::chrono_literals;
using ops::EchoControl;

// A graph holding one echo operator; the test supplies how the bridge connects to it.
template <typename Wire>
class ServiceGraph final : public holoscan::Graph {
 public:
  ServiceGraph(std::shared_ptr<EchoControl> control, Wire wire)
      : Graph("service_graph_test"), control_(std::move(control)), wire_(std::move(wire)) {}

 private:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));
    auto echo = op<ops::PoseEchoOp>("echo", control_);
    wire_(*this, echo);
  }

  std::shared_ptr<EchoControl> control_;
  Wire wire_;
};

// Puts the call's request number in the message it injects, so a response shows which call it
// answers; the counter is handler state, which is the point of a handler being an object.
class CaptureHandler final : public GraphServiceHandler<Trigger, isaac::PoseCpuT, isaac::PoseCpuT> {
 public:
  // `request_delay` is how long building the request takes: a call can use up its whole timeout
  // before it is converted.
  explicit CaptureHandler(std::chrono::milliseconds request_delay = 0ms)
      : request_delay_(request_delay) {}

  holoscan::expected<RequestHsdk, holoscan::Error> to_request(const Request&) override {
    std::this_thread::sleep_for(request_delay_);
    isaac::PoseCpuT pose;
    pose.position = holoscan::schema::Vector3d(static_cast<double>(next_++), 0.0, 0.0);
    pose.orientation = holoscan::schema::Quaterniond(0.0, 0.0, 0.0, 1.0);
    return pose;
  }
  Response to_response(const holoscan::expected<ResponseHsdk, holoscan::Error>& reply) override {
    Response response;
    if (!reply) {
      response.success = false;
      response.message = "failed";
      return response;
    }
    response.success = true;
    response.message = fmt::format("x={}", static_cast<int>(reply->position.x()));
    return response;
  }

 private:
  std::chrono::milliseconds request_delay_;
  int next_ = 0;
};

// An external ROS2 client that stays up across calls, so a test controls exactly when each call
// is sent.
class TriggerClient {
 public:
  using Future = decltype(std::declval<rclcpp::Client<Trigger>&>().async_send_request(
      std::shared_ptr<Trigger::Request>{}));

  explicit TriggerClient(const std::string& service_name) {
    static std::atomic counter{0};
    node_ = std::make_shared<rclcpp::Node>("service_graph_test_client_" +
                                           std::to_string(counter.fetch_add(1)));
    client_ = node_->create_client<Trigger>(service_name);
  }

  bool WaitForService(std::chrono::seconds limit = 10s) { return client_->wait_for_service(limit); }

  Future Send() { return client_->async_send_request(std::make_shared<Trigger::Request>()); }

  // Waits for the answer to `future`; nullptr if none came within `limit`.
  std::shared_ptr<Trigger::Response> Wait(Future& future, std::chrono::seconds limit = 10s) {
    if (rclcpp::spin_until_future_complete(node_, future, limit) !=
        rclcpp::FutureReturnCode::SUCCESS) {
      return nullptr;
    }
    return future.get();
  }

 private:
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Client<Trigger>::SharedPtr client_;
};

// Stops a graph run when the test ends, so a failed assertion cannot leave it running.
template <typename Session>
class RunGuard {
 public:
  explicit RunGuard(Session session) : session_(std::move(session)) {}
  ~RunGuard() { Stop(); }

  // Stops the run and waits for it; harmless to call again.
  void Stop() {
    if (stopped_) return;
    stopped_ = true;
    session_.request_stop();
    session_.wait();
  }

 private:
  Session session_;
  bool stopped_ = false;
};

TEST(Ros2BridgeServiceGraph, ARequestRoundTripsThroughTheGraphAndBack) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  Ros2Bridge bridge("service_graph_roundtrip_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/capture", .timeout = 3000ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/capture");
  ASSERT_TRUE(client.WaitForService());
  auto first_future = client.Send();
  const auto first = client.Wait(first_future);
  auto second_future = client.Send();
  const auto second = client.Wait(second_future);

  run_guard.Stop();

  ASSERT_NE(first, nullptr);
  EXPECT_TRUE(first->success);
  EXPECT_EQ(first->message, "x=0");
  ASSERT_NE(second, nullptr);
  EXPECT_TRUE(second->success);
  EXPECT_EQ(second->message, "x=1");  // The handler's own counter moved on between calls.
  EXPECT_EQ(control->processed.load(), 2);
}

// Cannot build a request, and reports that through its response like any other failure.
class NoRequestHandler final
    : public GraphServiceHandler<Trigger, isaac::PoseCpuT, isaac::PoseCpuT> {
 public:
  holoscan::expected<RequestHsdk, holoscan::Error> to_request(const Request&) override {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "no state to build a request from"});
  }
  Response to_response(const holoscan::expected<ResponseHsdk, holoscan::Error>& reply) override {
    Response response;
    response.success = reply.has_value();
    if (!reply) response.message = reply.error().message;
    return response;
  }
};

TEST(Ros2BridgeServiceGraph, AFailedRequestConversionIsAnsweredByTheHandler) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  Ros2Bridge bridge("service_graph_no_request_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/no_request", .timeout = 400ms}, NoRequestHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  TriggerClient client("/service_graph_test/no_request");
  ASSERT_TRUE(client.WaitForService());
  auto future = client.Send();
  const auto response = client.Wait(future);

  ASSERT_NE(response, nullptr);
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "no state to build a request from");
  EXPECT_EQ(control->processed.load(), 0);
}

TEST(Ros2BridgeServiceGraph, ACallBeforeTheGraphRunsFailsAtTheDeadline) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  Ros2Bridge bridge("service_graph_not_running_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/not_running", .timeout = 400ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());

  TriggerClient client("/service_graph_test/not_running");
  ASSERT_TRUE(client.WaitForService());
  const auto began = std::chrono::steady_clock::now();
  auto future = client.Send();
  const auto response = client.Wait(future);
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - began);
  GTEST_LOG_(INFO) << "The call failed after " << elapsed.count() << " ms.";

  ASSERT_NE(response, nullptr);
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "failed");
  EXPECT_GE(elapsed, 300ms);
  EXPECT_LT(elapsed, 3s);
  EXPECT_EQ(control->processed.load(), 0);

  // Only now does the graph start; the guard stops it however the test ends.
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));
}

TEST(Ros2BridgeServiceGraph, AnExpiredCallIsNotSentToTheGraph) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  Ros2Bridge bridge("service_graph_expired_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    // Building the request takes longer than the call's whole timeout.
    bridge.serve({.name = "/service_graph_test/expired", .timeout = 150ms}, CaptureHandler{400ms},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/expired");
  ASSERT_TRUE(client.WaitForService());
  auto future = client.Send();
  const auto response = client.Wait(future);
  ASSERT_NE(response, nullptr);
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "failed");

  // The graph is running, so a request that was sent would reach the operator at once.
  std::this_thread::sleep_for(300ms);
  EXPECT_EQ(control->processed.load(), 0);
}

// Waits until `counter` (one of the echo operator's) reaches `count`, or gives up.
bool WaitForCount(const std::atomic<int>& counter, int count,
                  std::chrono::milliseconds limit = 5000ms) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (counter.load() < count) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(5ms);
  }
  return true;
}

TEST(Ros2BridgeServiceGraph, ALateResponseIsNotTheNextCallsAnswer) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  control->delay_ms = 800;  // The graph answers the first call long after its 300 ms timeout.
  Ros2Bridge bridge("service_graph_late_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/late", .timeout = 300ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/late");
  ASSERT_TRUE(client.WaitForService());

  // Call A: the graph is slower than the timeout, so A fails at about 300 ms: one deadline covers
  // the whole call.
  const auto start = std::chrono::steady_clock::now();
  auto a_future = client.Send();
  ASSERT_TRUE(WaitForCount(control->processed, 1));
  const auto a = client.Wait(a_future);
  const auto a_elapsed = std::chrono::steady_clock::now() - start;
  ASSERT_NE(a, nullptr);
  EXPECT_FALSE(a->success);
  EXPECT_EQ(a->message, "failed");
  EXPECT_LT(a_elapsed, 1500ms);

  // Let A's late response arrive: wait until the graph has sent it, and a moment for it to cross
  // the channel. Then call again with a fast graph: the late response must be discarded, not taken
  // for this call's answer.
  ASSERT_TRUE(WaitForCount(control->emitted, 1));
  std::this_thread::sleep_for(100ms);
  control->delay_ms = 0;
  auto b_future = client.Send();
  const auto b = client.Wait(b_future);

  ASSERT_NE(b, nullptr);
  EXPECT_TRUE(b->success);
  EXPECT_EQ(b->message, "x=1");             // A used x=0; B carries its own number.
  EXPECT_EQ(control->processed.load(), 2);  // A and B both reached the graph.
}

TEST(Ros2BridgeServiceGraph, StoppingTheGraphAnswersAPendingCall) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  control->swallow = true;  // The graph takes the request and never answers.
  Ros2Bridge bridge("service_graph_graph_stop_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/graph_stop", .timeout = 1500ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/graph_stop");
  ASSERT_TRUE(client.WaitForService());
  const auto sent = std::chrono::steady_clock::now();
  auto future = client.Send();
  ASSERT_TRUE(WaitForCount(control->processed, 1));

  run_guard.Stop();
  const auto response = client.Wait(future, 10s);
  const auto answered_after = std::chrono::steady_clock::now() - sent;
  GTEST_LOG_(INFO) << "the pending call was answered "
                   << std::chrono::duration_cast<std::chrono::milliseconds>(answered_after).count()
                   << " ms after it was sent (its timeout is 1500 ms)";
  ASSERT_NE(response, nullptr) << "the pending call was left hanging when the graph stopped";
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "failed");
  EXPECT_GE(answered_after, 1000ms);  // Bounded by the call's own timeout, not answered early.
  EXPECT_LT(answered_after, 4s);
}

TEST(Ros2BridgeServiceGraph, ACallAfterTheGraphStoppedFailsAtOnce) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  Ros2Bridge bridge("service_graph_after_stop_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/after_stop", .timeout = 30000ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/after_stop");
  ASSERT_TRUE(client.WaitForService());

  // One normal call first: this is when the graph is seen to be live.
  auto first_future = client.Send();
  const auto first = client.Wait(first_future);
  ASSERT_NE(first, nullptr);
  ASSERT_TRUE(first->success);

  // No call is pending, so only the check at the start of a call can make the next one fail fast;
  // without it the call would wait toward its 30 second timeout.
  run_guard.Stop();
  const auto sent = std::chrono::steady_clock::now();
  auto later_future = client.Send();
  const auto later = client.Wait(later_future, 3s);
  const auto later_elapsed = std::chrono::steady_clock::now() - sent;
  GTEST_LOG_(INFO) << "a call after the graph stopped was answered "
                   << std::chrono::duration_cast<std::chrono::milliseconds>(later_elapsed).count()
                   << " ms after it was sent";
  ASSERT_NE(later, nullptr);
  EXPECT_FALSE(later->success);
  EXPECT_EQ(later->message, "failed");
  EXPECT_LT(later_elapsed, 500ms);
}

TEST(Ros2BridgeServiceGraph, StoppingTheBridgeAnswersAPendingCallWhileTheGraphRuns) {
  EnsureRclcppInit();
  auto control = std::make_shared<EchoControl>();
  control->swallow = true;
  Ros2Bridge bridge("service_graph_bridge_stop_bridge");
  ServiceGraph graph(control, [&bridge](holoscan::Graph& g, auto& echo) {
    bridge.serve({.name = "/service_graph_test/bridge_stop", .timeout = 30000ms}, CaptureHandler{},
                 GraphRoute{g, echo->in, echo->out});
  });
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  TriggerClient client("/service_graph_test/bridge_stop");
  ASSERT_TRUE(client.WaitForService());
  auto future = client.Send();
  ASSERT_TRUE(WaitForCount(control->processed, 1));

  // The bridge is stopped while the graph still runs, the opposite of the usual order (stop the
  // graph first, then the bridge). That is deliberate: this test checks that stopping the bridge
  // answers a call that is still pending. Do not copy this order elsewhere.
  // Already waiting when the bridge stops: the answer is sent while the bridge's node is still
  // alive, and the client must see it.
  auto answer = std::async(std::launch::async, [&] { return client.Wait(future, 10s); });
  bridge.stop();
  const auto response = answer.get();

  ASSERT_NE(response, nullptr) << "the pending call was left hanging when the bridge stopped";
  EXPECT_FALSE(response->success);
  EXPECT_EQ(response->message, "failed");
}

// A graph with two echo operators, for the tests of what `serve` rejects. The body decides how
// the services and ports are wired.
template <typename Body>
class TwoEchoGraph final : public holoscan::Graph {
 public:
  explicit TwoEchoGraph(Body body) : Graph("service_validation_test"), body_(std::move(body)) {}

 private:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));
    auto first = op<ops::PoseEchoOp>("first_echo", control_);
    auto second = op<ops::PoseEchoOp>("second_echo", control_);
    body_(*this, first, second);
  }

  std::shared_ptr<EchoControl> control_ = std::make_shared<EchoControl>();
  Body body_;
};

// An exception thrown by a compose() body surfaces from compile() as a RuntimeError of code
// kFailure whose text carries GRAPH_COMPOSE_EXCEPTION and the exception's own message. Each
// failing case is paired with a control that compiles the same wiring without the violation, so
// the failure is the violation and nothing else.
template <typename Body>
void ExpectComposeFails(Body body, const std::string& cause) {
  TwoEchoGraph graph(std::move(body));
  try {
    (void)holoscan::compile(graph);
    FAIL() << "Expected holoscan::RuntimeError to be thrown.";
  } catch (const holoscan::RuntimeError& error) {
    EXPECT_EQ(error.code(), holoscan::ErrorCode::kFailure);
    EXPECT_NE(std::string(error.what()).find("GRAPH_COMPOSE_EXCEPTION"), std::string::npos)
        << "error.what() was: " << error.what();
    EXPECT_NE(std::string(error.what()).find(cause), std::string::npos)
        << "error.what() was: " << error.what();
  }
}

template <typename Body>
void ExpectComposeSucceeds(Body body) {
  TwoEchoGraph graph(std::move(body));
  EXPECT_TRUE(holoscan::compile(graph).ok());
}

TEST(Ros2BridgeServiceGraph, TwoServicesWithTheSameTopicNamesAreRejected) {
  // "/a/b" and "/a_b" both become svc_service_graph_test_a_b_request and _response.
  const auto serve_two = [](const char* second_name) {
    return [second_name](holoscan::Graph& g, auto& first, auto& second) {
      Ros2Bridge bridge("service_validation_names_bridge");
      bridge.serve({.name = "/service_graph_test/a/b"}, CaptureHandler{},
                   GraphRoute{g, first->in, first->out});
      bridge.serve({.name = second_name}, CaptureHandler{}, GraphRoute{g, second->in, second->out});
    };
  };
  ExpectComposeSucceeds(serve_two("/service_graph_test/a/c"));
  ExpectComposeFails(serve_two("/service_graph_test/a_b"),
                     "'/service_graph_test/a_b' needs the internal topic name "
                     "'svc_service_graph_test_a_b_request'");
}

TEST(Ros2BridgeServiceGraph, AServiceWhoseTopicNameIsAWiredPortIsRejected) {
  // The imported port below is named exactly what serving "/service_graph_test/clash" needs for
  // its request topic.
  const auto wire = [](const char* port_name) {
    return [port_name](holoscan::Graph& g, auto& first, auto& second) {
      Ros2Bridge bridge("service_validation_clash_bridge");
      bridge.from_ros2<PoseStampedConverter>(
          g, first->in, {.port_name = port_name, .ros2_topic = "/service_graph_test/clash_in"});
      bridge.serve({.name = "/service_graph_test/clash"}, CaptureHandler{},
                   GraphRoute{g, second->in, second->out});
    };
  };
  ExpectComposeSucceeds(wire("service_graph_test_other_port"));
  ExpectComposeFails(wire("svc_service_graph_test_clash_request"),
                     "'/service_graph_test/clash' needs the internal topic name "
                     "'svc_service_graph_test_clash_request'");
}

TEST(Ros2BridgeServiceGraph, APortNamedLikeAServiceTopicIsRejectedWhenWiredAfterTheService) {
  const auto wire = [](const char* port_name) {
    return [port_name](holoscan::Graph& g, auto& first, auto& second) {
      Ros2Bridge bridge("service_validation_late_bridge");
      bridge.serve({.name = "/service_graph_test/late"}, CaptureHandler{},
                   GraphRoute{g, second->in, second->out});
      bridge.from_ros2<PoseStampedConverter>(
          g, first->in, {.port_name = port_name, .ros2_topic = "/service_graph_test/late_in"});
    };
  };
  ExpectComposeSucceeds(wire("service_graph_test_other_port"));
  ExpectComposeFails(
      wire("svc_service_graph_test_late_response"),
      "The port 'svc_service_graph_test_late_response' is already the internal topic of a "
      "ROS2 service");
}

TEST(Ros2BridgeServiceGraph, AServiceThatCouldNotBeAddedDoesNotKeepItsPorts) {
  ExpectComposeSucceeds([](holoscan::Graph& g, auto& first, auto& second) {
    Ros2Bridge bridge("service_validation_rollback_bridge");
    // Takes the service's response port, so adding the service fails after its request port was
    // checked.
    bridge.from_ros2<PoseStampedConverter>(g, first->in,
                                           {.port_name = "svc_service_graph_test_rollback_response",
                                            .ros2_topic = "/service_graph_test/rollback_in"});
    EXPECT_THROW(bridge.serve({.name = "/service_graph_test/rollback"}, CaptureHandler{},
                              GraphRoute{g, second->in, second->out}),
                 std::runtime_error);
    // The request port must be free again.
    bridge.from_ros2<PoseStampedConverter>(g, second->in,
                                           {.port_name = "svc_service_graph_test_rollback_request",
                                            .ros2_topic = "/service_graph_test/rollback_other_in"});
  });
}

// The ROS2 ingress -> graph -> egress chain that a blocked service must not stall.
class IngressGraph final : public holoscan::Graph {
 public:
  explicit IngressGraph(Ros2Bridge& bridge) : Graph("service_ingress_test"), bridge_(bridge) {}

 private:
  void compose() override {
    set_default_clock(add_clock<holoscan::RealtimeClock>("clock"));
    auto echo = op<ops::JointStateEchoOp>("echo");
    bridge_.from_ros2<JointStateConverter>(
        *this, echo->in, {.port_name = "service_stall_in", .ros2_topic = "/service_stall_test/in"});
    bridge_.to_ros2<JointStateConverter>(
        *this, echo->out,
        {.port_name = "service_stall_out", .ros2_topic = "/service_stall_test/out"});
  }

  Ros2Bridge& bridge_;
};

TEST(Ros2BridgeServiceGraph, ABlockedServiceCallDoesNotStallRos2Ingress) {
  EnsureRclcppInit();
  Ros2Bridge bridge("service_stall_bridge_node");
  IngressGraph graph(bridge);
  auto gate = std::make_shared<CallGate>();
  ScopedRelease release_on_exit(*gate);
  bridge.serve("/service_graph_test/blocked", BlockedHandler{gate});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph);
  ASSERT_TRUE(plan.ok());
  bridge.start(plan.endpoint_catalog());
  auto run_session = holoscan::run_async(plan);
  RunGuard run_guard(std::move(run_session));

  auto node = std::make_shared<rclcpp::Node>("service_stall_external_node");
  auto publisher = node->create_publisher<sensor_msgs::msg::JointState>("/service_stall_test/in",
                                                                        rclcpp::QoS(10));
  std::atomic echoes{0};
  auto subscription = node->create_subscription<sensor_msgs::msg::JointState>(
      "/service_stall_test/out", rclcpp::QoS(10),
      [&echoes](const std::shared_ptr<sensor_msgs::msg::JointState>) { ++echoes; });
  auto client = node->create_client<Trigger>("/service_graph_test/blocked");
  rclcpp::executors::SingleThreadedExecutor external_executor;
  external_executor.add_node(node);
  // Declared last, so it is stopped and joined before the node and executor it uses go away.
  std::jthread external_spin([&](std::stop_token stop) {
    while (!stop.stop_requested()) {
      external_executor.spin_some();
      std::this_thread::sleep_for(2ms);
    }
  });

  sensor_msgs::msg::JointState message;
  message.name = {"joint"};
  message.position = {0.1};

  // Warm up: wait until the ingress -> graph -> egress chain delivers once (DDS discovery).
  const auto warm_deadline = std::chrono::steady_clock::now() + 10s;
  while (echoes.load() == 0 && std::chrono::steady_clock::now() < warm_deadline) {
    publisher->publish(message);
    std::this_thread::sleep_for(20ms);
  }
  ASSERT_GT(echoes.load(), 0) << "the ROS2 ingress chain never delivered";
  std::this_thread::sleep_for(300ms);  // Let echoes still in flight arrive.
  ASSERT_TRUE(client->wait_for_service(5s));

  auto future = client->async_send_request(std::make_shared<Trigger::Request>());
  ASSERT_TRUE(gate->wait_until_entered(5s)) << "the call never reached its handler";
  // The call stays in its handler until released, so this window is entirely inside it. The
  // baseline is taken here, so an echo still in flight from before the call cannot count.
  const int baseline = echoes.load();
  const auto window_end = std::chrono::steady_clock::now() + 5s;
  while (echoes.load() == baseline && std::chrono::steady_clock::now() < window_end) {
    publisher->publish(message);
    std::this_thread::sleep_for(20ms);
  }
  EXPECT_GT(echoes.load(), baseline) << "ROS2 ingress was stalled while a service call ran";

  gate->release();
  ASSERT_EQ(future.wait_for(5s), std::future_status::ready);
  EXPECT_TRUE(future.get()->success);
}

}  // namespace
}  // namespace isaac::os::ros2_bridge
