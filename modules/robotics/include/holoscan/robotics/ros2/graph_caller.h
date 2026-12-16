/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <holoscan/channel/endpoint_catalog.hpp>
#include <holoscan/channel/runtime.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/robotics/ros2/subscriber_wait.h>

namespace isaac::os::ros2_bridge {

/// Thrown when a service cannot be set up: its name is already served, or an endpoint it needs
/// cannot be attached to the graph.
class ServiceError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// One graph-routed service's connection to the graph: the publisher on the request topic and the
// subscriber on the response topic. call() sends one request and waits for the graph's reply, all
// before the given deadline. Calls on one caller must not overlap; the service's thread runs them
// one at a time.
//
// The channel layer sends no end-of-stream when a graph merely stops, so a stopped graph is noticed
// only by the request publisher having no subscriber left. Once the graph has accepted a request, a
// new call fails at once when the graph is gone. Before the first accepted request a call waits for
// the graph to start, up to its deadline.
//
// The endpoints must be destroyed before the channel runtime that created them.
template <typename ReqHsdk, typename RespHsdk>
class GraphCaller {
 public:
  // @throws ServiceError If an endpoint cannot be attached.
  GraphCaller(holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
              std::string service_name, const std::string& request_port,
              const std::string& response_port)
      : service_name_(std::move(service_name)),
        publisher_(attach_publisher(runtime, catalog, request_port, service_name_)),
        subscriber_(attach_subscriber(runtime, catalog, response_port, service_name_)) {}

  // Sends one request and waits for the graph's reply.
  // @param message The request message.
  // @param deadline When the whole call, sending and waiting, must be over.
  // @param stop_token Fires when the bridge stops; ends the call early.
  // @return The reply, or kClosed (the graph has stopped), kTimeout or kInterrupted.
  [[nodiscard]] holoscan::expected<RespHsdk, holoscan::Error> call(
      const ReqHsdk& message, std::chrono::steady_clock::time_point deadline,
      std::stop_token stop_token) {
    if (graph_gone()) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kClosed,
          fmt::format("the graph behind the service '{}' has stopped", service_name_)});
    }
    drain_responses();
    auto published = publish(message, deadline, stop_token);
    if (!published) return holoscan::make_unexpected(std::move(published).error());
    return await_response(deadline, stop_token);
  }

 private:
  // How long publish() waits between tries while the graph is not accepting requests.
  static constexpr std::chrono::milliseconds kPublishRetryInterval{5};

  static holoscan::ChannelPublisher<ReqHsdk> attach_publisher(
      holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
      const std::string& port, const std::string& service_name) {
    auto publisher = runtime.template create_publisher<ReqHsdk>(catalog, port);
    if (!publisher) {
      throw ServiceError(
          fmt::format("Unable to connect the service '{}' to the graph's request topic '{}': {}",
                      service_name, port, holoscan::runtime_error_message(publisher.error())));
    }
    return std::move(*publisher);
  }

  static holoscan::ChannelSubscriber<RespHsdk> attach_subscriber(
      holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
      const std::string& port, const std::string& service_name) {
    auto subscriber = runtime.template create_subscriber<RespHsdk>(catalog, port);
    if (!subscriber) {
      throw ServiceError(
          fmt::format("Unable to connect the service '{}' to the graph's response topic '{}': {}",
                      service_name, port, holoscan::runtime_error_message(subscriber.error())));
    }
    return std::move(*subscriber);
  }

  // True once the graph has accepted a request and no longer has a subscriber on the request topic.
  bool graph_gone() {
    static_cast<void>(publisher_.update_connections());
    return graph_was_live_ && !publisher_.has_subscribers();
  }

  // Discards the response already queued, if any: the response edge holds one sample. A response
  // left from an earlier call that timed out would otherwise be taken for this call's answer, and
  // every later call would then receive the answer to the one before it. It cannot catch a late
  // response that arrives after this call has sent its request, which is why timed_out() says so.
  void drain_responses() {
    if (subscriber_.receive_sample()) {
      HOLOSCAN_LOG_WARN(
          "A late answer from the graph for the service '{}' was discarded. It arrived after its "
          "call timed out.",
          service_name_);
    }
  }

  // Publishes the request, retrying until a recipient accepts it: the bound is the call's own
  // deadline, so a graph that is still starting up is waited for. A publication that reports zero
  // recipients reached no one, so it is retried too. The deadline and the stop token are checked
  // before every send, including the first: converting the call into a request can already have
  // used the whole timeout, and the graph must not get work whose caller has been answered.
  holoscan::expected<void, holoscan::Error> publish(const ReqHsdk& message,
                                                    std::chrono::steady_clock::time_point deadline,
                                                    std::stop_token stop_token) {
    while (true) {
      if (stop_token.stop_requested()) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kInterrupted,
            fmt::format("the service '{}' stopped before its request reached the graph",
                        service_name_)});
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kTimeout,
            fmt::format("the graph did not accept a request for the service '{}' in time",
                        service_name_)});
      }
      auto updated = publisher_.update_connections();
      if (!updated) return holoscan::make_unexpected(std::move(updated).error());
      auto emitted = publisher_.emit(message);
      if (emitted && *emitted > 0) {
        graph_was_live_ = true;
        return {};
      }
      // A success with no recipients is retried; of the errors only the transient ones are.
      if (!emitted) {
        const holoscan::ErrorCode code = emitted.error().code;
        if (code != holoscan::ErrorCode::kNotReady && code != holoscan::ErrorCode::kBackpressured) {
          return holoscan::make_unexpected(std::move(emitted).error());
        }
      }
      std::this_thread::sleep_for(kPublishRetryInterval);
    }
  }

  holoscan::expected<RespHsdk, holoscan::Error> await_response(
      std::chrono::steady_clock::time_point deadline, std::stop_token stop_token) {
    while (true) {
      auto waited = detail::WaitForSampleConnecting(subscriber_, deadline, stop_token);
      if (!waited) {
        if (waited.error().code != holoscan::ErrorCode::kTimeout) {
          // kInterrupted is the bridge stopping.
          return holoscan::make_unexpected(std::move(waited).error());
        }
        if (std::chrono::steady_clock::now() < deadline) continue;
        return timed_out();
      }
      // wait_for_sample() is only a hint: the receive can still lose its race.
      auto sample = subscriber_.receive_sample();
      if (sample) return std::move(sample->data);
      if (sample.error().code != holoscan::ErrorCode::kNotReady) {
        return holoscan::make_unexpected(std::move(sample).error());
      }
      if (std::chrono::steady_clock::now() >= deadline) return timed_out();
    }
  }

  holoscan::expected<RespHsdk, holoscan::Error> timed_out() const {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kTimeout,
        fmt::format("the graph did not answer the service '{}' in time. An answer that arrives "
                    "later may be returned for the next call to this service. Raise the "
                    "service's timeout or speed up the graph",
                    service_name_)});
  }

  std::string service_name_;
  holoscan::ChannelPublisher<ReqHsdk> publisher_;
  holoscan::ChannelSubscriber<RespHsdk> subscriber_;
  bool graph_was_live_ = false;
};

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::GraphCaller;
using ::isaac::os::ros2_bridge::ServiceError;
}  // namespace holoscan::robotics::ros2
