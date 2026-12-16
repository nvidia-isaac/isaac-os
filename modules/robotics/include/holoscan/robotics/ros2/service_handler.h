/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <string>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/graph.hpp>

namespace isaac::os::ros2_bridge {

// What a service is called and how long one call may take. A bare name passed to
// Ros2Bridge::serve uses the defaults.
struct ServiceSpec {
  std::string name;
  // Time one graph-routed call has, from when its callback starts, to publish its request and
  // receive the graph's reply. A plain handler runs inline and is not preempted, so it does not
  // apply to one: keep a plain handler short.
  std::chrono::milliseconds timeout{1000};
};

// A service whose handler answers directly, in plain C++. Derive from this and implement handle();
// it also serves as a mock of a graph-routed service. handle() runs inline in the service
// callback, on a thread that answers only this service, one call at a time, so it must be fast: a
// slow handler delays the next call. Handlers of different services run concurrently, so one that
// shares state with another needs its own locking. For work that takes longer, use an action.
//
// handle() returns the response itself, so the handler decides what a failure looks like: a
// response type without a status field cannot say "failed", and the bridge cannot invent one. If
// handle() throws, the bridge logs it and answers with a value-initialized response.
template <typename Srv>
class ServiceHandler {
 public:
  using ServiceType = Srv;
  using Request = typename Srv::Request;
  using Response = typename Srv::Response;

  virtual ~ServiceHandler() = default;

  // Answers one call.
  // @param request The ROS2 request.
  // @return The response the caller gets.
  virtual Response handle(const Request& request) = 0;
};

// A service answered by the Holoscan graph. Derive from this and implement the two conversions:
// to_request() turns the call into the message injected into the graph (it may build it from
// external state if the call carries no data), and to_response() turns the graph's reply back into
// the service response. The reply is an expected: to_request() may have failed, or the graph may
// not have answered in time or may have stopped, and to_response() says what the caller then sees.
// The bridge does the publishing, the waiting and the deadline in between. The service type and the
// two graph message types are stated once, here, and Ros2Bridge::serve takes them from this base.
template <typename Srv, typename ReqHsdk, typename RespHsdk>
class GraphServiceHandler {
 public:
  using ServiceType = Srv;
  using Request = typename Srv::Request;
  using Response = typename Srv::Response;
  using RequestHsdk = ReqHsdk;
  using ResponseHsdk = RespHsdk;

  virtual ~GraphServiceHandler() = default;

  // Builds the message injected into the graph.
  // @param request The ROS2 request.
  // @return The message, or the reason it cannot be built; the error then reaches to_response().
  virtual holoscan::expected<ReqHsdk, holoscan::Error> to_request(const Request& request) = 0;

  // Builds the response the caller gets.
  // @param reply The graph's reply, or why there is none: the call timed out, the graph stopped,
  // or to_request() failed.
  virtual Response to_response(const holoscan::expected<RespHsdk, holoscan::Error>& reply) = 0;
};

// Where a graph-routed service connects to the graph: the input that receives the request message
// and the output that produces the response message. Both edges hold one message and are
// drop-oldest, so a slow graph overwrites an unread request (that call then times out) and a stale
// response never blocks the graph.
template <typename ReqHsdk, typename RespHsdk>
struct GraphRoute {
  holoscan::Graph& graph;
  const holoscan::Input<ReqHsdk>& request_in;
  const holoscan::Output<RespHsdk>& response_out;
};

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::GraphRoute;
using ::isaac::os::ros2_bridge::GraphServiceHandler;
using ::isaac::os::ros2_bridge::ServiceHandler;
using ::isaac::os::ros2_bridge::ServiceSpec;
}  // namespace holoscan::robotics::ros2
