/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <any>
#include <atomic>
#include <cctype>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <holoscan/channel/endpoint_catalog.hpp>
#include <holoscan/channel/runtime.hpp>
#include <holoscan/core/external_topic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/robotics/ros2/converter_concepts.h>
#include <holoscan/robotics/ros2/cuda_buffer_config.h>
#include <holoscan/robotics/ros2/cuda_device_utils.h>
#include <holoscan/robotics/ros2/graph_caller.h>
#include <holoscan/robotics/ros2/memory_transfer.h>
#include <holoscan/robotics/ros2/ros2_timestamp.h>
#include <holoscan/robotics/ros2/ros2_topic_spec.h>
#include <holoscan/robotics/ros2/service_handler.h>
#include <holoscan/robotics/ros2/subscriber_wait.h>
#include <holoscan/robotics/ros2/tensor_converter.h>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>

namespace isaac::os::ros2_bridge {

/// Ensures rclcpp::init() has been called exactly once for this process. Idempotent and
/// thread-safe (mutex-guarded, not std::call_once, so it stays correct if rclcpp::shutdown()
/// is ever called); multiple rclcpp::Node instances can share one init. The Ros2Bridge shuts ROS
/// down again when it is destroyed.
///
/// rclcpp's own SIGINT/SIGTERM handler is not installed: it shuts ROS down from the signal while
/// the graph is still running, which unloads the CUDA buffer backend under it and crashes the
/// process. The application owns signal handling and stops the graph, then the bridge, in order.
inline void EnsureRclcppInit() {
  static std::mutex init_mutex;
  const std::lock_guard<std::mutex> guard(init_mutex);
  if (!rclcpp::ok()) {
    rclcpp::InitOptions init_options;
    init_options.auto_initialize_logging(false);
    rclcpp::init(0, nullptr, init_options, rclcpp::SignalHandlerOptions::None);
  }
}

// Hashes a std::string or a std::string_view alike, so a map keyed by std::string can be searched
// with a std::string_view without building a temporary string. Used with std::equal_to<>, which is
// transparent already. Only lookup is heterogeneous: inserting still needs a std::string key.
struct TransparentStringHash {
  using is_transparent = void;

  [[nodiscard]] std::size_t operator()(std::string_view key) const noexcept {
    return std::hash<std::string_view>{}(key);
  }
};

// Which converter each port was wired with, keyed by port name.
using ConverterMap =
    std::unordered_map<std::string, std::type_index, TransparentStringHash, std::equal_to<>>;

/// Thrown when a port is wired again in a way that does not match its first wiring: with another
/// HsdkType, another converter or another ROS2 topic.
class PortWiringError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The callback group, executor and thread that answer one service. The thread spins the executor
// until it is asked to stop.
struct ServiceRunner {
  rclcpp::CallbackGroup::SharedPtr group;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  std::jthread thread;
};

// The bridge's ROS2-facing runtime: a plain field bundle, not a class with its own methods.
// Held via std::optional<RuntimeState> inside Ros2Bridge, engaged by start() and disengaged
// by stop() -- Ros2Bridge's own start()/stop() do all the actual work on these fields
// directly. Grouping them into one struct behind one optional makes "started or not" a
// single invariant enforced by the type system, rather than several independently-nullable
// members that would have to be trusted to stay in sync by convention.
struct RuntimeState {
  rclcpp::Node::SharedPtr node;
  holoscan::ChannelRuntime runtime;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  std::thread spin_thread;
  // Set by the spin thread just after executor->spin() returns. Ros2Bridge::stop() polls
  // this (retrying cancel() in between) instead of trusting a single cancel() call -- see
  // stop()'s comment.
  std::shared_ptr<std::atomic<bool>> spin_finished;
  std::vector<std::stop_source> poll_stop_sources;
  std::vector<std::thread> poll_threads;
  std::vector<std::shared_ptr<void>> subscriptions;
  // One per service, created by start(): a call that waits for the graph then stalls neither the
  // bridge's other callbacks nor the other services.
  std::vector<ServiceRunner> service_runners;
  // Each service's rclcpp::Service (and, for a graph route, its caller), kept alive here. Declared
  // last so it is destroyed first, before the channel runtime the callers' endpoints belong to.
  std::vector<std::shared_ptr<void>> services;
};

class Ros2Bridge {
 public:
  /// Constructs a bridge that will run its ROS2 node under node_name. Does not wire or start
  /// anything -- call from_ros2()/to_ros2() for each port during Graph::compose(), then start()
  /// after compile().
  /// @param node_name Name of the rclcpp::Node this bridge creates in start().
  /// @param pool_device The one CUDA device every kCudaDevice topic uses: the ROS CUDA buffer pool
  /// is a process-wide singleton bound to a single device, so everything the bridge allocates from
  /// it, and every CUDA buffer it can import, lives there. Ignored unless a tensor topic has
  /// memory_kind kCudaDevice.
  /// @param node_options Options for the rclcpp::Node. Set use_intra_process_comms(true) when other
  /// nodes in this process, such as a test's or a demo's, publish to or subscribe from the bridge's
  /// topics, and give those nodes the same option: their messages then skip DDS, and a CUDA buffer
  /// is handed over in place. Without it, a CUDA buffer between two nodes of one process takes the
  /// ROS CUDA buffer backend's same-process IPC path, which blocks every publish on the GPU and
  /// logs a warning. Peers in other processes are unaffected by this option.
  explicit Ros2Bridge(std::string node_name = "isaac_os_bridge", int pool_device = 0,
                      rclcpp::NodeOptions node_options = rclcpp::NodeOptions())
      : node_name_(std::move(node_name)),
        pool_device_(pool_device),
        node_options_(std::move(node_options)) {}

  /// Calls stop() to ensure a started bridge's runtime is torn down before destruction, then
  /// shuts rclcpp down. rclcpp's static default context would otherwise shut ROS down during
  /// process exit, which unloads the rosidl::Buffer backend plugins after class_loader's own
  /// static state is already gone and segfaults. Assumes one bridge per process, which owns ROS.
  ~Ros2Bridge() {
    stop();

    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }

  // Cannot be copied or moved: once wired, graphs hold a reference to the bridge, and once
  // started, runtime_state_ owns joinable threads and endpoints tied to the runtime's address.
  Ros2Bridge(Ros2Bridge&&) = delete;
  Ros2Bridge& operator=(Ros2Bridge&&) = delete;
  Ros2Bridge(const Ros2Bridge&) = delete;
  Ros2Bridge& operator=(const Ros2Bridge&) = delete;

  /// Wires one ROS2 topic into the graph, creating its imported HoloMQ topic on first use. Call
  /// from inside your own Graph::compose(), before holoscan::compile(). The converter is named by
  /// the caller: a built-in from default_converters.h, one generated from a ROS2 message, or a
  /// hand-written one. It fixes the ROS2 and Isaac OS types, and a converter that is missing a
  /// member the bridge needs is a static_assert failure, not a runtime throw. Memoized on
  /// spec.port_name, so a second call for
  /// an already-wired port reuses the same imported topic instead of re-importing it -- but
  /// fanning that reused topic out to two consumers still won't compile
  /// (EXTERNAL_CHANNEL_PLAN_INVALID; no manual-partition workaround exists for this).
  ///
  /// @param graph The graph being composed; receives the imported topic and the new edge.
  /// @param target The graph input this topic's imported output is connected to.
  /// @param spec Port name, ROS2 topic name, qos, and (for a tensor-backed HsdkT) max_tensor_bytes
  /// for this topic.
  /// @param options Holoscan connection options forwarded to Graph::add_flow.
  /// @throws PortWiringError If spec.port_name was already wired with a different HsdkT, a
  /// different converter or a different ros2_topic.
  template <typename ConverterT>
    requires ConverterTypes<ConverterT>
  void from_ros2(holoscan::Graph& graph,
                 const holoscan::Input<typename ConverterT::HsdkType>& target, Ros2TopicSpec spec,
                 holoscan::ConnectionOptions options = {}) {
    using HsdkT = typename ConverterT::HsdkType;
    note_topic<HsdkT>(spec);
    create_graph_topic<ConverterT>(graph, spec, /*is_ingress=*/true);
    auto& imported_topic =
        std::any_cast<holoscan::ImportedTopic<HsdkT>&>(imported_.at(spec.port_name));
    graph.add_flow(imported_topic.output(), target, options);

    ingress_ros2_topics_[spec.port_name] = spec.ros2_topic;
    ingress_converters_.insert_or_assign(spec.port_name, std::type_index(typeid(ConverterT)));
    ingress_starters_[spec.port_name] = [spec](holoscan::ChannelRuntime& runtime,
                                               const holoscan::ChannelEndpointCatalog& catalog,
                                               rclcpp::Node& node) -> std::shared_ptr<void> {
      auto shared_publisher =
          attach_ingress_publisher<ConverterT>(runtime, catalog, spec.port_name);
      return create_ingress_subscription<ConverterT>(node, spec, std::move(shared_publisher));
    };
  }

  /// Wires one graph output onto a ROS2 topic, creating its exported HoloMQ topic on first use.
  /// Same laziness, memoization, and explicitly named converter as from_ros2() above.
  /// Unlike ingress, a second to_ros2 for an already-wired egress port_name fails loudly
  /// (GRAPH_INPUT_FANIN_UNSUPPORTED) rather than silently rewiring: Holoscan rejects a second
  /// edge into an already-targeted Input regardless of source.
  ///
  /// @param graph The graph being composed; receives the exported topic and the new edge.
  /// @param source The graph output to connect onto this topic's exported input.
  /// @param spec Port name, ROS2 topic name, qos, and (for a tensor-backed HsdkT) max_tensor_bytes
  /// for this topic.
  /// @param options Holoscan connection options forwarded to Graph::add_flow.
  /// @throws PortWiringError If spec.port_name was already wired with a different HsdkT, a
  /// different converter or a different ros2_topic.
  template <typename ConverterT>
    requires ConverterTypes<ConverterT>
  void to_ros2(holoscan::Graph& graph,
               const holoscan::Output<typename ConverterT::HsdkType>& source, Ros2TopicSpec spec,
               holoscan::ConnectionOptions options = {}) {
    using Ros2T = typename ConverterT::Ros2Type;
    using HsdkT = typename ConverterT::HsdkType;
    note_topic<HsdkT>(spec);
    create_graph_topic<ConverterT>(graph, spec, /*is_ingress=*/false);
    auto& exported_topic =
        std::any_cast<holoscan::ExportedTopic<HsdkT>&>(exported_.at(spec.port_name));
    graph.add_flow(source, exported_topic.input(), options);

    egress_ros2_topics_[spec.port_name] = spec.ros2_topic;
    egress_converters_.insert_or_assign(spec.port_name, std::type_index(typeid(ConverterT)));
    egress_starters_[spec.port_name] =
        [spec](holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
               rclcpp::Node& node, std::stop_token stop_token) -> std::thread {
      auto channel_subscriber =
          attach_egress_subscriber<ConverterT>(runtime, catalog, spec.port_name);
      auto ros2_publisher = node.template create_publisher<Ros2T>(spec.ros2_topic, spec.qos);
      return spawn_egress_poll_thread<ConverterT>(std::move(channel_subscriber), ros2_publisher,
                                                  std::move(stop_token), spec);
    };
  }

  /// Serves a ROS2 service answered by a plain C++ handler deriving from ServiceHandler<Srv>.
  /// Call before start(). The handler runs inline on the service's own thread, one call at a time,
  /// so keep it short; see the README.
  /// @param spec Service name; its timeout applies to graph-routed services only.
  /// @param handler Moved into the bridge.
  /// @throws std::invalid_argument If the name is empty or the timeout is not positive.
  /// @throws ServiceError If a service with this name is already served.
  template <typename H>
    requires std::derived_from<H, ServiceHandler<typename H::ServiceType>>
  void serve(ServiceSpec spec, H handler) {
    using Srv = typename H::ServiceType;
    check_service_spec(spec);
    const std::string name = spec.name;
    add_service(name,
                [name, shared_handler = std::make_shared<H>(std::move(handler))](
                    holoscan::ChannelRuntime&, const holoscan::ChannelEndpointCatalog&,
                    rclcpp::Node& node, const rclcpp::CallbackGroup::SharedPtr& group,
                    std::stop_token) -> std::shared_ptr<void> {
                  return create_service<Srv>(
                      node, group, name, [shared_handler](const typename Srv::Request& request) {
                        return shared_handler->handle(request);
                      });
                });
  }

  /// Serves a ROS2 service answered by the Holoscan graph. The handler derives from
  /// GraphServiceHandler<Srv, Req, Resp> and converts the call to a Req message injected on
  /// route.request_in and the Resp message from route.response_out back to the response. Call from
  /// your Graph::compose(), like from_ros2(), before holoscan::compile(). Req and Resp must be
  /// plain flatbuffer types, not tensor types. See the README for how a call behaves.
  /// @param spec Service name and the timeout of one call.
  /// @param handler Moved into the bridge.
  /// @param route The graph ports.
  /// @throws std::invalid_argument If the name is empty or the timeout is not positive.
  /// @throws ServiceError If the service is already served.
  /// @throws PortWiringError If the topic names derived from its name are already in use, by a
  /// from_ros2 / to_ros2 port or another service. If wiring the graph fails, the bridge and the
  /// graph are unusable: abandon compose().
  template <typename H, typename Req, typename Resp>
    requires std::derived_from<H,
                               GraphServiceHandler<typename H::ServiceType, typename H::RequestHsdk,
                                                   typename H::ResponseHsdk>>
  void serve(ServiceSpec spec, H handler, GraphRoute<Req, Resp> route) {
    static_assert(std::is_same_v<typename H::RequestHsdk, Req> &&
                      std::is_same_v<typename H::ResponseHsdk, Resp>,
                  "Ros2Bridge::serve: the GraphRoute's input and output types must match the "
                  "handler's request and response message types.");
    static_assert(!holoscan::detail::HasDescriptorTensorSchemaNativeTraits<Req> &&
                      !holoscan::detail::HasDescriptorTensorSchemaNativeTraits<Resp>,
                  "A graph-routed ROS2 service supports plain flatbuffer messages, not tensor "
                  "types.");
    using Srv = typename H::ServiceType;
    check_service_spec(spec);
    const std::string stem = service_port_stem(spec.name);
    const std::string request_port = stem + "_request";
    const std::string response_port = stem + "_response";
    reserve_service_ports(spec.name, request_port, response_port);

    const holoscan::ConnectionOptions edge{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                           .queue_depth = kServiceEdgeDepth};
    auto request_topic = route.graph.template import_topic<Req>(
        "holomq://" + request_port, holoscan::TopicOptions{.endpoint_name = request_port});
    route.graph.add_flow(request_topic.output(), route.request_in, edge);
    auto response_topic = route.graph.template export_topic<Resp>(
        "holomq://" + response_port, holoscan::TopicOptions{.endpoint_name = response_port});
    route.graph.add_flow(route.response_out, response_topic.input(), edge);

    const std::string name = spec.name;
    const std::chrono::milliseconds timeout = spec.timeout;
    add_service(
        name,
        [name, timeout, request_port, response_port,
         shared_handler = std::make_shared<H>(std::move(handler))](
            holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
            rclcpp::Node& node, const rclcpp::CallbackGroup::SharedPtr& group,
            std::stop_token stop_token) -> std::shared_ptr<void> {
          // The callback owns the caller, so the endpoints go when the service does, before the
          // channel runtime.
          auto caller = std::make_shared<GraphCaller<Req, Resp>>(runtime, catalog, name,
                                                                 request_port, response_port);
          return create_service<Srv>(node, group, name,
                                     [name, timeout, stop_token, shared_handler,
                                      caller](const typename Srv::Request& request) ->
                                     typename Srv::Response {
                                       return answer_graph_call(name, timeout, stop_token,
                                                                *shared_handler, *caller, request);
                                     });
        });
  }

  /// A service with the default timeout: forwards to the overload taking a ServiceSpec.
  template <typename... Args>
  void serve(std::string name, Args&&... args) {
    serve(ServiceSpec{.name = std::move(name)}, std::forward<Args>(args)...);
  }

  /// Call once after holoscan::compile() succeeds. Creates the bridge's ChannelRuntime and
  /// ROS2 node, then replays every ingress/egress starter recorded by from_ros2()/to_ros2()
  /// during compose() to attach ROS2 subscriptions/publishers.
  ///
  /// Teardown ordering: stop the Holoscan RunSession (request_stop()/wait()) before, or
  /// concurrently with, stopping this bridge -- never after. This bridge's poll threads and ROS2
  /// callbacks keep calling into the graph's channels while started, so stopping it first tears
  /// those channels out from under a live graph. See test_ros2_bridge_roundtrip.cc for the
  /// correct ordering.
  ///
  /// @param catalog Channel endpoint catalog used to attach every wired topic's publisher(s)/
  /// subscriber(s); typically holoscan::compile()'s resulting plan's endpoint catalog.
  /// @throws std::runtime_error If the ChannelRuntime or any publisher/subscriber attachment
  /// fails, if the CUDA buffer pool cannot be bound to pool_device (a kCudaDevice topic exists),
  /// or if start() was already called on this bridge.
  void start(const holoscan::ChannelEndpointCatalog& catalog) {
    if (runtime_state_) {
      throw std::runtime_error("Ros2Bridge::start() was already called on this bridge.");
    }

    EnsureRclcppInit();

#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
    // The CUDA buffer pool is a process-wide singleton bound to one device at first use, so choose
    // that device deliberately before any buffer is allocated. Throws if it cannot be bound.
    if (uses_cuda_pool_) {
      BindPoolDevice(pool_device_);
    }
#endif

    auto runtime_result = holoscan::ChannelRuntime::create();
    if (!runtime_result) {
      throw std::runtime_error(
          fmt::format("Unable to create the ROS2 bridge's ChannelRuntime: {}",
                      holoscan::runtime_error_message(runtime_result.error())));
    }
    // Engaged for the rest of this bridge's started lifetime -- every publisher/subscriber
    // it creates below must not outlive it (confirmed in channel/runtime.hpp's own doc
    // comment), which holds here since it's a member, not a local. Only node/runtime are set
    // here; executor/spin_thread need runtime_state_ to already exist (their lambda captures
    // a pointer into it), so they're set just below instead of in this same aggregate-init.
    runtime_state_.emplace(RuntimeState{
        .node = std::make_shared<rclcpp::Node>(node_name_, node_options_),
        .runtime = std::move(*runtime_result),
    });

    // From here on, a thrown exception (a channel attach failure partway through either loop
    // below, a std::thread constructor failure, etc.) must not leave this bridge half-started:
    // runtime_state_ is already engaged, so without this guard the caller would be left holding
    // a Ros2Bridge that looks "started" (runtime_state_ engaged) with some threads/subscriptions
    // already live, but that never finished start() and was never stop()'d -- relying on this
    // object's own destructor to clean that up would only work if the bridge itself happens to
    // unwind off the stack together with the exception, which callers should not have to arrange.
    // stop() is safe to call on a RuntimeState in any partially-populated state (every field it
    // touches is null/empty/non-joinable by default), so it's a safe universal rollback here.
    try {
      runtime_state_->executor = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
      runtime_state_->executor->add_node(runtime_state_->node);
      runtime_state_->spin_finished = std::make_shared<std::atomic<bool>>(false);
      // Capture a raw pointer to the heap-allocated executor, not `this` -- defensive against a
      // future move of this bridge while started, even though move-assignment is deleted and
      // nothing today moves a started bridge. The executor object itself does not relocate when
      // the owning unique_ptr moves, so this pointer stays valid regardless; capturing `this`
      // would not.
      auto* executor = runtime_state_->executor.get();
      auto finished = runtime_state_->spin_finished;
      runtime_state_->spin_thread =
          std::thread([executor, finished, uses_pool = uses_cuda_pool_]() {
            // The ROS buffer backend checks a CUDA buffer's GPU against this thread's current GPU
            // while it deserializes a message, so a bridge with a CUDA topic must put this thread
            // on the pool device before it spins.
            if (uses_pool && !use_pool_device_or_log("ingress spin thread")) {
              finished->store(true);
              return;
            }
            executor->spin();
            finished->store(true);
          });

      // Every ingress_starters_/egress_starters_ entry was recorded by a from_ros2()/to_ros2()
      // call during compose(); there is no "configured but unwired" case to skip anymore -- a
      // starter only exists if the caller actually wired that port_name.
      for (auto& [port_name, starter] : ingress_starters_) {
        // rclcpp does not retain subscriptions on the caller's behalf -- a node/executor only
        // stores a weak reference -- so this shared_ptr must be kept somewhere or it (and
        // everything its callback captures) is destroyed immediately. Type-erased to
        // shared_ptr<void> because the subscription's message type varies per topic.
        auto subscription = starter(runtime_state_->runtime, catalog, *runtime_state_->node);
        runtime_state_->subscriptions.push_back(std::move(subscription));
      }

      for (auto& [port_name, starter] : egress_starters_) {
        std::stop_source stop_source;
        auto poll_thread = starter(runtime_state_->runtime, catalog, *runtime_state_->node,
                                   stop_source.get_token());
        runtime_state_->poll_stop_sources.push_back(std::move(stop_source));
        runtime_state_->poll_threads.push_back(std::move(poll_thread));
      }

      // Each service gets its own callback group and executor thread: a call that waits for the
      // graph would otherwise stall every ROS2 ingress callback on the bridge's own executor, and
      // every other service.
      for (auto& [name, starter] : service_starters_) {
        auto& runner = runtime_state_->service_runners.emplace_back(
            make_service_runner(*runtime_state_->node, name));
        runtime_state_->services.push_back(starter(runtime_state_->runtime, catalog,
                                                   *runtime_state_->node, runner.group,
                                                   runner.thread.get_stop_token()));
      }
    } catch (...) {
      stop();
      throw;
    }
  }

  /// Stops the bridge's ROS2-facing runtime at an explicit point, rather than only implicitly
  /// via the destructor. See start()'s ordering requirement. Safe to call unconditionally
  /// (no-op if never started, or already stopped); a fresh start() afterward is valid.
  void stop() {
    if (!runtime_state_) return;

    // Stop the services first, while the node is still alive: the stop request wakes a call that is
    // waiting for the graph, so it answers, and the thread then leaves its loop. All are asked
    // before any is joined, so they stop together.
    for (auto& runner : runtime_state_->service_runners) runner.thread.request_stop();
    for (auto& runner : runtime_state_->service_runners) {
      if (runner.thread.joinable()) runner.thread.join();
    }

    for (auto& source : runtime_state_->poll_stop_sources) {
      source.request_stop();
    }
    for (auto& thread : runtime_state_->poll_threads) {
      if (thread.joinable()) thread.join();
    }

    if (runtime_state_->executor) {
      // A single executor->cancel() call races with the spin thread: if cancel()'s
      // interrupt-guard-condition trigger fires before that thread has actually entered its
      // blocking DDS wait (very likely here, since start() returns almost immediately and
      // stop() typically runs shortly after), the trigger is not observed and spin() blocks
      // forever, hanging the join below. Retry cancel() until the spin thread itself reports
      // (via spin_finished) that executor->spin() has returned, which is unaffected by that
      // race and guarantees termination.
      int attempts = 0;
      while (runtime_state_->spin_thread.joinable() && runtime_state_->spin_finished &&
             !runtime_state_->spin_finished->load()) {
        runtime_state_->executor->cancel();
        if (++attempts >= kMaxCancelAttempts) {
          HOLOSCAN_LOG_ERROR(
              "The ROS2 bridge's executor did not stop after {} attempts; shutdown may hang.",
              attempts);
          break;
        }
        std::this_thread::sleep_for(kCancelRetryInterval);
      }
    }
    if (runtime_state_->spin_thread.joinable()) {
      runtime_state_->spin_thread.join();
    }

    // Members are destroyed in reverse declaration order, so this destroys the services and the
    // subscriptions before runtime (declared second) -- which matters: each callback captures
    // a ChannelPublisher or caller, which must not outlive the ChannelRuntime that created it.
    runtime_state_.reset();
  }

  /// The one CUDA device every kCudaDevice topic uses (the constructor's pool_device). Use it as
  /// the device in the bind_imported_topic_device binding for each device ingress topic.
  [[nodiscard]] int pool_device() const noexcept { return pool_device_; }

 private:
  // Which way a topic flows -- ROS2 into Holoscan (from_ros2, imported_) or
  // Holoscan into ROS2 (to_ros2, exported_) -- used as a plain runtime argument by
  // warn_relay_dropped for its log wording.
  enum class RelayDirection { kRos2ToHolo, kHoloToRos2 };

  /// Creates the HoloMQ topic for spec.port_name (imported_ if is_ingress, exported_ otherwise)
  /// via Graph::import_topic/export_topic, or reuses it if already created. Shared skeleton
  /// behind from_ros2/to_ros2. Rejects a port_name re-wired with a different HsdkT or a different
  /// ros2_topic; otherwise leaves fan-out/fan-in validation to Holoscan's own compile() checks.
  /// @param graph The graph being composed; receives the imported/exported topic on first use.
  /// @param spec Port/topic spec for the port being wired; spec.port_name selects (or creates)
  /// the topic, spec.max_tensor_bytes is forwarded to Traits::contract() for a tensor-backed
  /// HsdkT.
  /// @param is_ingress True to create/reuse an imported (ROS2 -> Holoscan) topic, false for an
  /// exported (Holoscan -> ROS2) topic.
  /// @throws PortWiringError If spec.port_name was already wired with a different HsdkT, a
  /// different converter or a different ros2_topic, or is the internal topic of a service.
  template <typename ConverterT>
  void create_graph_topic(holoscan::Graph& graph, const Ros2TopicSpec& spec, bool is_ingress) {
    using HsdkT = typename ConverterT::HsdkType;
    // Checked before the existing-port lookups so a converter of the wrong shape fails here, not
    // as a misleading "different HsdkT" error or a silent no-op below.
    static_assert_converter_kind<ConverterT, HsdkT>();

    if (service_ports_.contains(spec.port_name)) {
      throw PortWiringError(fmt::format(
          "The port '{}' is already the internal topic of a ROS2 service.", spec.port_name));
    }

    const std::type_index converter(typeid(ConverterT));
    const bool already_wired =
        is_ingress
            ? port_already_wired<holoscan::ImportedTopic<HsdkT>>(
                  imported_, ingress_ros2_topics_, ingress_converters_, converter, spec, "ingress")
            : port_already_wired<holoscan::ExportedTopic<HsdkT>>(
                  exported_, egress_ros2_topics_, egress_converters_, converter, spec, "egress");
    if (already_wired) {
      return;
    }

    if (is_ingress) {
      add_imported_topic<ConverterT, HsdkT>(graph, spec);
    } else {
      add_exported_topic<ConverterT, HsdkT>(graph, spec);
    }
  }

  /// Whether spec.port_name is already wired in `topics` for this direction.
  /// @tparam TopicT The topic type a wiring of this port with the same HsdkT would have created.
  /// @param topics The bridge's imported_ or exported_ topics.
  /// @param ros2_topics The ROS2 topic each port was wired to, for the same direction.
  /// @param converters The converter each port was wired with, for the same direction.
  /// @param converter The converter of this wiring.
  /// @param direction "ingress" or "egress", for the error text.
  /// @return True if the port is already wired the same way, so there is nothing to create.
  /// @throws PortWiringError If the port was already wired with a different HsdkT, with a
  /// different converter or to a different ros2_topic.
  template <typename TopicT, typename TopicsT>
  static bool port_already_wired(const TopicsT& topics,
                                 const std::unordered_map<std::string, std::string>& ros2_topics,
                                 const ConverterMap& converters, const std::type_index& converter,
                                 const Ros2TopicSpec& spec, const char* direction) {
    const auto existing = topics.find(spec.port_name);
    if (existing == topics.end()) {
      return false;
    }
    if (existing->second.type() != typeid(TopicT)) {
      throw PortWiringError(
          fmt::format("The ROS2 bridge port '{}' was already wired as {} with a different HsdkT.",
                      spec.port_name, direction));
    }
    if (converters.at(spec.port_name) != converter) {
      throw PortWiringError(
          fmt::format("The ROS2 bridge port '{}' was already wired as {} with a different "
                      "converter. Name the same converter in every call that wires a port.",
                      spec.port_name, direction));
    }
    if (spec.ros2_topic != ros2_topics.at(spec.port_name)) {
      throw PortWiringError(
          fmt::format("The ROS2 bridge port '{}' was already wired to ROS2 topic '{}'; "
                      "cannot re-wire it to '{}'.",
                      spec.port_name, ros2_topics.at(spec.port_name), spec.ros2_topic));
    }
    return true;
  }

  /// Fails to compile, with a message naming the right converter kind, if the converter for this
  /// pair does not match whether HsdkT is a tensor-schema type.
  template <typename Traits, typename HsdkT>
  static constexpr void static_assert_converter_kind() {
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      static_assert(
          TensorConverterFor<Traits>,
          "ROS2 bridge: this (Ros2Type, HsdkType) pair is a tensor-schema type, so its "
          "converter must be a tensor converter providing a Payload alias, "
          "contract(const Ros2TopicSpec&), to_tensors(const std::shared_ptr<Ros2Type>&, "
          "const Ros2TopicSpec&) and from_tensors(const ChannelResolvedTensorBundle<Payload>&, "
          "const Ros2TopicSpec&). Specialize TensorConverter, not Converter.");
    } else {
      static_assert(
          PlainConverter<Traits>,
          "ROS2 bridge: this (Ros2Type, HsdkType) pair is a plain type, so its converter must "
          "provide Ros2Type and HsdkType aliases, to_hsdk(const Ros2Type&) and "
          "to_ros2(const HsdkType&) (returning Ros2Type, or holoscan::expected<Ros2Type, "
          "holoscan::Error> for a conversion that can fail). If HsdkType carries tensors, "
          "specialize TensorConverter instead.");
    }
  }

  /// Imports spec.port_name into the graph as a HoloMQ topic (ROS2 -> Holoscan). A tensor-schema
  /// topic also gets the converter's tensor contract for this spec.
  template <typename Traits, typename HsdkT>
  void add_imported_topic(holoscan::Graph& graph, const Ros2TopicSpec& spec) {
    const std::string uri = "holomq://" + spec.port_name;
    holoscan::TopicOptions options{.endpoint_name = spec.port_name};
    if (spec.capture_time_clock) {
      if constexpr (!kHasHeaderStamp<typename Traits::Ros2Type>) {
        HOLOSCAN_LOG_WARN(
            "ROS2 topic '{}' has no header.stamp to take a capture time from, so each message is "
            "stamped with the time the bridge received it.",
            spec.ros2_topic);
      }
      options.capture_time = holoscan::RequireCaptureTime{.clock = *spec.capture_time_clock};
    }
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      imported_.insert_or_assign(spec.port_name, std::any(graph.template import_topic<HsdkT>(
                                                     uri, options, Traits::contract(spec))));
    } else {
      imported_.insert_or_assign(spec.port_name,
                                 std::any(graph.template import_topic<HsdkT>(uri, options)));
    }
  }

  /// Exports spec.port_name from the graph as a HoloMQ topic (Holoscan -> ROS2). A tensor-schema
  /// topic also gets the converter's tensor contract for this spec.
  template <typename Traits, typename HsdkT>
  void add_exported_topic(holoscan::Graph& graph, const Ros2TopicSpec& spec) {
    const std::string uri = "holomq://" + spec.port_name;
    const holoscan::TopicOptions options{.endpoint_name = spec.port_name};
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      exported_.insert_or_assign(spec.port_name, std::any(graph.template export_topic<HsdkT>(
                                                     uri, options, Traits::contract(spec))));
    } else {
      exported_.insert_or_assign(spec.port_name,
                                 std::any(graph.template export_topic<HsdkT>(uri, options)));
    }
  }

  // Wiring-time checks for a topic. A kCudaDevice tensor topic needs the CUDA buffer backend and is
  // recorded so start() binds the pool.
  template <typename HsdkT>
  void note_topic(const Ros2TopicSpec& spec) {
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      RequireCudaBufferBackend(spec);
      if (spec.memory_kind == Ros2MemoryKind::kCudaDevice) {
        uses_cuda_pool_ = true;
      }
    }
  }

  // Bounds stop()'s cancel()-retry loop so a spin thread that never returns for a reason
  // unrelated to the trigger-loss race that loop exists to work around fails legibly (a
  // logged error, still followed by a join that may then block) instead of hanging silently
  // forever.
  static constexpr int kMaxCancelAttempts = 400;  // 400 * 5ms = 2s.
  static constexpr auto kCancelRetryInterval = std::chrono::milliseconds(5);

  // Rate-limits a relay-path warning to at most this many occurrences per topic, matching the
  // "limit log counts to avoid spamming" convention used elsewhere in this repo (see e.g.
  // operators/ucxx/ucxx_receiver_op.cc).
  static constexpr int kMaxRelayErrorLogs = 3;

  /// Logs a rate-limited warning for one dropped relay message, in the direction given by
  /// `direction`.
  /// @param direction Which way the message was being relayed, selecting the log wording.
  /// @param ros2_topic The ROS2 topic involved.
  /// @param port_name The Holoscan port/HoloMQ topic involved.
  /// @param error_count Running count for this topic; incremented here, compared against
  /// kMaxRelayErrorLogs to decide whether to log.
  /// @param error The failure being reported.
  static void warn_relay_dropped(RelayDirection direction, const std::string& ros2_topic,
                                 const std::string& port_name, int& error_count,
                                 const holoscan::Error& error) {
    if (error_count >= kMaxRelayErrorLogs) return;
    ++error_count;
    const char* suppressed_suffix =
        error_count == kMaxRelayErrorLogs
            ? " Further such messages for this topic will be suppressed."
            : "";
    if (direction == RelayDirection::kRos2ToHolo) {
      HOLOSCAN_LOG_WARN(
          "Dropped a message relayed from ROS2 topic '{}' to Holoscan port '{}': {}.{}", ros2_topic,
          port_name, holoscan::runtime_error_message(error), suppressed_suffix);
    } else {
      HOLOSCAN_LOG_WARN(
          "Dropped a message relayed from Holoscan port '{}' to ROS2 topic '{}': {}.{}", port_name,
          ros2_topic, holoscan::runtime_error_message(error), suppressed_suffix);
    }
  }

  /// Whether MsgT carries a std_msgs/Header-style stamp to take a capture time from.
  template <typename MsgT>
  static constexpr bool kHasHeaderStamp = requires(const MsgT& msg) {
    msg.header.stamp.sec;
    msg.header.stamp.nanosec;
  };

  /// The capture time to emit for `msg`: empty (no capture time) when the spec declared no capture
  /// clock; otherwise its header.stamp in nanoseconds, or the ROS2 time it was received at when
  /// the type has no header. An error for a stamp that is not a valid time, so the caller drops the
  /// message instead of emitting a wrong capture time.
  template <typename MsgT>
  [[nodiscard]] static holoscan::expected<std::optional<std::int64_t>, holoscan::Error>
  capture_ns_for(const Ros2TopicSpec& spec, const MsgT& msg, const rclcpp::Node& node) {
    if (!spec.capture_time_clock) return std::optional<std::int64_t>{};
    if constexpr (kHasHeaderStamp<MsgT>) {
      auto capture_ns = from_ros2_timestamp(msg.header.stamp.sec, msg.header.stamp.nanosec);
      if (!capture_ns) return holoscan::make_unexpected(std::move(capture_ns).error());
      return std::optional<std::int64_t>{*capture_ns};
    } else {
      return std::optional<std::int64_t>{node.now().nanoseconds()};
    }
  }

  /// Retries emitting one already-converted value onto the bridge's HoloMQ publisher briefly,
  /// while the channel is not ready or backpressured. Logs (rate-limited) and gives up on any
  /// other failure, or after kMaxAttempts retries. Only owns the retry/drop/log loop -- the
  /// caller has already done any conversion (Traits::to_hsdk/to_tensors).
  /// @param shared_publisher The HoloMQ publisher to emit onto.
  /// @param ros2_topic The originating ROS2 topic, used only for logging.
  /// @param port_name The destination Holoscan port, used only for logging.
  /// @param error_count Running drop-log count for this topic; forwarded to warn_relay_dropped.
  /// @param emit_args Forwarded verbatim to shared_publisher->emit(...) on each attempt.
  /// @param capture_ns When set, emitted as the sample's capture time in the topic's declared
  /// capture clock (emit_captured); when empty, the sample carries no capture time.
  template <typename PublisherT, typename... EmitArgs>
  static void relay_ros2_to_holoscan(const std::shared_ptr<PublisherT>& shared_publisher,
                                     const std::string& ros2_topic, const std::string& port_name,
                                     const std::shared_ptr<int>& error_count,
                                     std::optional<std::int64_t> capture_ns,
                                     const EmitArgs&... emit_args) {
    constexpr int kMaxAttempts = 5;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
      auto updated = shared_publisher->update_connections();
      if (!updated) {
        warn_relay_dropped(RelayDirection::kRos2ToHolo, ros2_topic, port_name, *error_count,
                           updated.error());
        return;
      }
      auto emitted = capture_ns ? shared_publisher->emit_captured(emit_args..., *capture_ns)
                                : shared_publisher->emit(emit_args...);
      if (emitted) return;
      if (emitted.error().code != holoscan::ErrorCode::kNotReady &&
          emitted.error().code != holoscan::ErrorCode::kBackpressured) {
        warn_relay_dropped(RelayDirection::kRos2ToHolo, ros2_topic, port_name, *error_count,
                           emitted.error());
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    warn_relay_dropped(RelayDirection::kRos2ToHolo, ros2_topic, port_name, *error_count,
                       holoscan::Error{holoscan::ErrorCode::kTimeout,
                                       fmt::format("gave up after {} attempts", kMaxAttempts)});
  }

  /// Attempts one receive-and-convert from the bridge's HoloMQ subscriber: tensor-schema uses
  /// receive_tensors()+from_tensors(), plain uses receive_sample()+to_ros2().
  /// @param channel_subscriber The HoloMQ subscriber to receive from.
  /// @param spec The topic being relayed; its names are used for logging and the converter reads
  /// its memory settings.
  /// @param error_count Running drop-log count for this topic; forwarded to warn_relay_dropped.
  /// @return The converted message, or nullopt on "not ready" (expected, not logged) or on any
  /// other receive/convert failure (logged via warn_relay_dropped).
  template <typename Traits, typename SubscriberT>
  static std::optional<typename Traits::Ros2Type> try_receive_ros2_message(
      SubscriberT& channel_subscriber, const Ros2TopicSpec& spec, int& error_count) {
    using HsdkT = typename Traits::HsdkType;
    using Ros2T = typename Traits::Ros2Type;
    holoscan::expected<Ros2T, holoscan::Error> ros2_msg =
        [&]() -> holoscan::expected<Ros2T, holoscan::Error> {
      // A converter can throw (a ROS 2 bounded vector throws past its bound); this runs on a
      // thread of its own, so an exception would end the process instead of dropping a message.
      try {
        if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
          auto bundle = channel_subscriber.receive_tensors();
          if (!bundle) return holoscan::make_unexpected(bundle.error());
          return Traits::from_tensors(*bundle, spec);
        } else {
          auto sample = channel_subscriber.receive_sample();
          if (!sample) return holoscan::make_unexpected(sample.error());
          return Traits::to_ros2(sample->data);
        }
      } catch (const std::exception& error) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kFailure,
            fmt::format("Unable to convert the message to ROS2: {}.", error.what())});
      }
    }();
    if (!ros2_msg) {
      if (ros2_msg.error().code != holoscan::ErrorCode::kNotReady) {
        warn_relay_dropped(RelayDirection::kHoloToRos2, spec.ros2_topic, spec.port_name,
                           error_count, ros2_msg.error());
      }
      return std::nullopt;
    }
    return std::move(*ros2_msg);
  }

  /// Poll-loop body for the Holoscan-to-ROS2 direction: blocks on the bridge's HoloMQ
  /// subscriber's readiness and republishes each sample onto ROS2, until `stop_token` requests
  /// a stop. Runs on its own thread, started from start() and joined in stop().
  /// @param channel_subscriber The HoloMQ subscriber to wait on and receive from.
  /// @param ros2_publisher The ROS2 publisher each received message is republished onto.
  /// @param stop_token Observed each loop iteration; a requested stop ends this thread.
  /// @param spec The topic being relayed; its names are used for logging and the converter reads
  /// its memory settings.
  template <typename Traits, typename SubscriberT>
  static void poll_and_relay_holoscan_to_ros2(
      std::shared_ptr<SubscriberT> channel_subscriber,
      typename rclcpp::Publisher<typename Traits::Ros2Type>::SharedPtr ros2_publisher,
      std::stop_token stop_token, Ros2TopicSpec spec) {
    // A device topic copies into pooled buffers, which live on the pool device. Only a
    // tensor-schema topic can be a device topic; a plain pair ignores memory_kind.
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<
                      typename Traits::HsdkType>) {
      if (spec.memory_kind == Ros2MemoryKind::kCudaDevice &&
          !use_pool_device_or_log(spec.port_name)) {
        return;
      }
    }
    int error_count = 0;
    while (true) {
      // This thread has nothing else to do but wait for the next sample, so the wait has no
      // deadline once a publisher is connected.
      auto wait_result = detail::WaitForSampleConnecting(
          *channel_subscriber, std::chrono::steady_clock::time_point::max(), stop_token);
      if (!wait_result && wait_result.error().code == holoscan::ErrorCode::kTimeout) {
        continue;  // No publisher connected yet.
      }
      if (!wait_result) {
        // kInterrupted is stop(); kClosed is the producer ending, which is how an orderly graph
        // shutdown arrives (see start()). Neither is a relay failure.
        const auto code = wait_result.error().code;
        if (code != holoscan::ErrorCode::kInterrupted && code != holoscan::ErrorCode::kClosed) {
          // Not rate-limited: this happens once, and the relay does not come back.
          HOLOSCAN_LOG_ERROR(
              "The relay from Holoscan port '{}' to ROS2 topic '{}' has stopped and will forward "
              "no further messages: {}.",
              spec.port_name, spec.ros2_topic,
              holoscan::runtime_error_message(wait_result.error()));
        }
        break;
      }
      // wait_for_sample() is only a hint: the receive can still lose its race (kNotReady) or fail
      // with a logged error. Either way, go back to waiting.
      auto ros2_msg = try_receive_ros2_message<Traits>(*channel_subscriber, spec, error_count);
      if (!ros2_msg) {
        continue;
      }
      // Moved, not copied: a copy of a message holding a CUDA buffer clones the GPU memory, which
      // intra-process delivery would do on every frame.
      try {
        ros2_publisher->publish(std::move(*ros2_msg));
      } catch (const std::exception& error) {
        // Serializing a message that breaks a bound of its type throws.
        warn_relay_dropped(
            RelayDirection::kHoloToRos2, spec.ros2_topic, spec.port_name, error_count,
            holoscan::Error{holoscan::ErrorCode::kFailure,
                            fmt::format("Unable to publish the ROS2 message: {}.", error.what())});
      }
    }
  }

  /// Attaches the HoloMQ publisher appropriate for Traits::HsdkType (tensor-schema or plain)
  /// and wraps it in the shared_ptr the ROS2 subscription callback needs.
  /// @param runtime The bridge's ChannelRuntime, used to attach the publisher.
  /// @param catalog Channel endpoint catalog identifying this topic's endpoint.
  /// @param port_name Port name to attach the publisher for.
  /// @return A shared_ptr to the attached ChannelTensorSchemaPublisher<Payload> or
  /// ChannelPublisher<HsdkT>, depending on Traits::HsdkType.
  /// @throws std::runtime_error If the attach call fails.
  template <typename Traits>
  [[nodiscard]] static auto attach_ingress_publisher(
      holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
      const std::string& port_name) {
    using HsdkT = typename Traits::HsdkType;
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      auto publisher = runtime.template create_tensor_schema_publisher<typename Traits::Payload>(
          catalog, port_name);
      if (!publisher) {
        throw std::runtime_error(
            fmt::format("Unable to attach the '{}' HoloMQ tensor-schema publisher: {}", port_name,
                        holoscan::runtime_error_message(publisher.error())));
      }
      return std::make_shared<holoscan::ChannelTensorSchemaPublisher<typename Traits::Payload>>(
          std::move(*publisher));
    } else {
      auto publisher = runtime.template create_publisher<HsdkT>(catalog, port_name);
      if (!publisher) {
        throw std::runtime_error(fmt::format("Unable to attach the '{}' HoloMQ publisher: {}",
                                             port_name,
                                             holoscan::runtime_error_message(publisher.error())));
      }
      return std::make_shared<holoscan::ChannelPublisher<HsdkT>>(std::move(*publisher));
    }
  }

  /// Makes the pool device current on the calling thread. A thread entry must not let an exception
  /// escape (that would terminate the process), so a failure is logged and reported to the caller,
  /// which stops its thread.
  /// @param what The thread or topic, for the log.
  [[nodiscard]] static bool use_pool_device_or_log(const std::string& what) {
    try {
      UsePoolDeviceOnThisThread();
      return true;
    } catch (const std::exception& error) {
      HOLOSCAN_LOG_ERROR("ROS2 bridge {} could not use the CUDA pool device and is stopping: {}",
                         what, error.what());
      return false;
    }
  }

  /// Warns once per topic when a topic declared with a GPU publisher (the default) receives a host
  /// buffer: that publisher sends host memory, and every frame is slower than it needs to be until
  /// the spec says so. The reverse mistake, a GPU publisher declared as host, cannot be seen from
  /// here because the subscription then asks ROS for host buffers.
  template <typename MsgT>
  static void warn_if_host_buffer_on_cuda_publisher_topic(const Ros2TopicSpec& spec,
                                                          [[maybe_unused]] const MsgT& msg,
                                                          std::atomic<bool>& warned) {
#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
    if constexpr (requires { msg.data.get_backend_type(); }) {
      if (AcceptableBufferBackends(spec) == std::string_view("cuda") &&
          msg.data.get_backend_type() == "cpu" && !warned.exchange(true)) {
        HOLOSCAN_LOG_WARN(
            "ROS2 topic '{}' feeds the device port '{}' and expects CUDA buffers from its "
            "publisher, but a host buffer arrived. Every frame is slower than it needs to be. If "
            "the publisher sends host memory, set publisher_memory = Ros2MemoryKind::kHost in the "
            "topic spec. If it should send GPU memory, check that the CUDA buffer backend is "
            "installed in the publisher's process.",
            spec.ros2_topic, spec.port_name);
      }
    }
#else
    (void)spec;
    (void)warned;
#endif
  }

  /// Creates the ROS2 subscription appropriate for Traits::HsdkType, whose callback converts
  /// each received message (Traits::to_hsdk/to_tensors) and relays it via relay_ros2_to_holoscan.
  /// error_count is a shared_ptr<int>, not a plain int, so the callback lambda can stay
  /// non-mutable (rclcpp can't deduce a mutable lambda's callback signature) while still letting
  /// warn_relay_dropped increment it across calls.
  /// @param node The ROS2 node the subscription is created on.
  /// @param spec The topic being relayed.
  /// @param shared_publisher The HoloMQ publisher each received message is relayed onto.
  /// @return A type-erased shared_ptr owning the subscription, to be kept alive by the caller.
  template <typename Traits, typename SharedPublisherPtr>
  [[nodiscard]] static std::shared_ptr<void> create_ingress_subscription(
      rclcpp::Node& node, const Ros2TopicSpec& spec, SharedPublisherPtr shared_publisher) {
    using Ros2T = typename Traits::Ros2Type;
    using HsdkT = typename Traits::HsdkType;
    auto error_count = std::make_shared<int>(0);
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      rclcpp::SubscriptionOptions subscription_options;
#ifdef ISAAC_ROS2_BRIDGE_CUDA_BUFFER
      // The default ("cpu") makes the transport convert a CUDA message to host memory before the
      // callback runs, so a device topic whose publisher sends GPU memory must opt in. Asking for
      // CUDA buffers also slows the receive of a host publisher's frames, so a publisher declared
      // as host memory keeps the default.
      subscription_options.acceptable_buffer_backends = AcceptableBufferBackends(spec);
#endif
      auto warned_about_host_buffer = std::make_shared<std::atomic<bool>>(false);
      return node.template create_subscription<Ros2T>(
          spec.ros2_topic, spec.qos,
          [shared_publisher, spec, error_count, warned_about_host_buffer,
           node_ptr = &node](const std::shared_ptr<Ros2T> msg) {
            warn_if_host_buffer_on_cuda_publisher_topic(spec, *msg, *warned_about_host_buffer);
            auto built = Traits::to_tensors(msg, spec);
            if (!built) {
              warn_relay_dropped(RelayDirection::kRos2ToHolo, spec.ros2_topic, spec.port_name,
                                 *error_count, built.error());
              return;
            }
            const auto capture_ns = capture_ns_for(spec, *msg, *node_ptr);
            if (!capture_ns) {
              warn_relay_dropped(RelayDirection::kRos2ToHolo, spec.ros2_topic, spec.port_name,
                                 *error_count, capture_ns.error());
              return;
            }
            auto& [metadata_bytes, tensors] = *built;
            relay_ros2_to_holoscan(shared_publisher, spec.ros2_topic, spec.port_name, error_count,
                                   *capture_ns, metadata_bytes, tensors);
          },
          subscription_options);
    } else {
      return node.template create_subscription<Ros2T>(
          spec.ros2_topic, spec.qos,
          [shared_publisher, spec, error_count,
           node_ptr = &node](const std::shared_ptr<Ros2T> msg) {
            const auto capture_ns = capture_ns_for(spec, *msg, *node_ptr);
            if (!capture_ns) {
              warn_relay_dropped(RelayDirection::kRos2ToHolo, spec.ros2_topic, spec.port_name,
                                 *error_count, capture_ns.error());
              return;
            }
            relay_ros2_to_holoscan(shared_publisher, spec.ros2_topic, spec.port_name, error_count,
                                   *capture_ns, Traits::to_hsdk(*msg));
          });
    }
  }

  /// Attaches the HoloMQ subscriber appropriate for Traits::HsdkType (tensor-schema or plain)
  /// and wraps it in the shared_ptr the poll thread needs.
  /// @param runtime The bridge's ChannelRuntime, used to attach the subscriber.
  /// @param catalog Channel endpoint catalog identifying this topic's endpoint.
  /// @param port_name Port name to attach the subscriber for.
  /// @return A shared_ptr to the attached ChannelTensorSchemaSubscriber<Payload> or
  /// ChannelSubscriber<HsdkT>, depending on Traits::HsdkType.
  /// @throws std::runtime_error If the attach call fails.
  template <typename Traits>
  [[nodiscard]] static auto attach_egress_subscriber(
      holoscan::ChannelRuntime& runtime, const holoscan::ChannelEndpointCatalog& catalog,
      const std::string& port_name) {
    using HsdkT = typename Traits::HsdkType;
    if constexpr (holoscan::detail::HasDescriptorTensorSchemaNativeTraits<HsdkT>) {
      auto subscriber = runtime.template create_tensor_schema_subscriber<typename Traits::Payload>(
          catalog, port_name);
      if (!subscriber) {
        throw std::runtime_error(
            fmt::format("Unable to attach the '{}' HoloMQ tensor-schema subscriber: {}", port_name,
                        holoscan::runtime_error_message(subscriber.error())));
      }
      return std::make_shared<holoscan::ChannelTensorSchemaSubscriber<typename Traits::Payload>>(
          std::move(*subscriber));
    } else {
      auto subscriber = runtime.template create_subscriber<HsdkT>(catalog, port_name);
      if (!subscriber) {
        throw std::runtime_error(fmt::format("Unable to attach the '{}' HoloMQ subscriber: {}",
                                             port_name,
                                             holoscan::runtime_error_message(subscriber.error())));
      }
      return std::make_shared<holoscan::ChannelSubscriber<HsdkT>>(std::move(*subscriber));
    }
  }

  /// Spawns the poll thread that runs poll_and_relay_holoscan_to_ros2 on a dedicated thread.
  /// @param channel_subscriber The HoloMQ subscriber the spawned thread will wait on and receive
  /// from.
  /// @param ros2_publisher The ROS2 publisher the spawned thread republishes onto.
  /// @param stop_token Passed through to poll_and_relay_holoscan_to_ros2 to stop the thread.
  /// @param spec The topic being relayed; its names are used for logging and the converter reads
  /// its memory settings.
  /// @return The spawned, joinable std::thread.
  template <typename Traits, typename ChannelSubscriberPtr>
  [[nodiscard]] static std::thread spawn_egress_poll_thread(
      ChannelSubscriberPtr channel_subscriber,
      typename rclcpp::Publisher<typename Traits::Ros2Type>::SharedPtr ros2_publisher,
      std::stop_token stop_token, Ros2TopicSpec spec) {
    using SubscriberT = typename ChannelSubscriberPtr::element_type;
    return std::thread(&poll_and_relay_holoscan_to_ros2<Traits, SubscriberT>,
                       std::move(channel_subscriber), std::move(ros2_publisher),
                       std::move(stop_token), std::move(spec));
  }

  // Starts one service on the bridge's node, in its own callback group. The runtime and catalog are
  // this start's; the stop token fires when the bridge stops. Returns what must be kept alive: the
  // rclcpp::Service, whose callback holds the handler and, for a graph route, the caller.
  using ServiceStarter = std::function<std::shared_ptr<void>(
      holoscan::ChannelRuntime&, const holoscan::ChannelEndpointCatalog&, rclcpp::Node&,
      const rclcpp::CallbackGroup::SharedPtr&, std::stop_token)>;

  // How long a service thread waits for work before it checks whether it should stop.
  static constexpr std::chrono::milliseconds kServicesSpinSlice{100};
  // Each graph edge of a service holds one message, so a late response or an unread request left
  // by a timed-out call is replaced by the next one instead of being queued behind it.
  static constexpr std::uint32_t kServiceEdgeDepth = 1;

  /// Gives a service its own mutually exclusive callback group and a thread that spins it, so its
  /// calls run one at a time and independently of every other service. Spun in short slices until a
  /// stop is requested. Cancelling the executor instead can be lost when it lands before spin() has
  /// started waiting, which is why the bridge's own executor needs a retry loop to stop; a stop
  /// request is always seen.
  static ServiceRunner make_service_runner(rclcpp::Node& node, const std::string& name) {
    ServiceRunner runner;
    runner.group = node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive,
                                              /*automatically_add_to_executor_with_node=*/false);
    runner.executor = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
    runner.executor->add_callback_group(runner.group, node.get_node_base_interface());
    runner.thread = std::jthread([executor = runner.executor.get(), name](std::stop_token stop) {
      // Sending a response throws on an error other than a timeout, for example once ROS has been
      // shut down, and an exception leaving a thread would terminate the process. Like the bridge's
      // own spin thread, stop when ROS is no longer ok.
      try {
        while (!stop.stop_requested() && rclcpp::ok()) {
          executor->spin_once(kServicesSpinSlice);
        }
      } catch (const std::exception& error) {
        HOLOSCAN_LOG_ERROR("The ROS2 service '{}' stopped answering calls: {}", name, error.what());
      } catch (...) {
        HOLOSCAN_LOG_ERROR("The ROS2 service '{}' stopped answering calls after an error.", name);
      }
    });
    return runner;
  }

  /// Answers one graph-routed call: to_request, publish the request, wait for the reply,
  /// to_response. One deadline, taken when the call starts, covers all of it. A failure at any step
  /// reaches to_response as an error, so the handler decides what the caller sees.
  /// @param name The service name, for the log.
  /// @param timeout How long the whole call may take.
  /// @param stop_token Fires when the bridge stops; ends a wait for the graph.
  /// @param handler Converts the call and the reply.
  /// @param caller The service's connection to the graph.
  /// @param request The ROS2 request.
  /// @return The ROS2 response.
  template <typename H, typename Req, typename Resp>
  static typename H::Response answer_graph_call(const std::string& name,
                                                std::chrono::milliseconds timeout,
                                                std::stop_token stop_token, H& handler,
                                                GraphCaller<Req, Resp>& caller,
                                                const typename H::Request& request) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    auto message = handler.to_request(request);
    if (!message) {
      HOLOSCAN_LOG_WARN("The service '{}' could not build its request: {}.", name,
                        holoscan::runtime_error_message(message.error()));
      return handler.to_response(holoscan::expected<Resp, holoscan::Error>(
          holoscan::make_unexpected(std::move(message).error())));
    }
    auto reply = caller.call(*message, deadline, stop_token);
    if (!reply) {
      HOLOSCAN_LOG_WARN("The service '{}' got no answer from the graph: {}.", name,
                        holoscan::runtime_error_message(reply.error()));
    }
    return handler.to_response(reply);
  }

  /// Creates the rclcpp service `name` on `group`, answered by `answer(request)`. An exception
  /// `answer` throws is logged and answered with a value-initialized response, so a call always
  /// ends in a response and nothing escapes into the thread that runs the service's callbacks.
  template <typename Srv, typename Answer>
  static std::shared_ptr<void> create_service(rclcpp::Node& node,
                                              const rclcpp::CallbackGroup::SharedPtr& group,
                                              const std::string& name, Answer answer) {
    return node.template create_service<Srv>(
        name,
        [name, answer = std::move(answer)](const std::shared_ptr<typename Srv::Request> request,
                                           std::shared_ptr<typename Srv::Response> response) {
          try {
            *response = answer(*request);
          } catch (const std::exception& error) {
            HOLOSCAN_LOG_WARN(
                "The handler for the service '{}' threw: {}. The caller gets an empty response.",
                name, error.what());
            *response = typename Srv::Response{};
          } catch (...) {
            HOLOSCAN_LOG_WARN(
                "The handler for the service '{}' threw an unknown exception. The caller gets an "
                "empty response.",
                name);
            *response = typename Srv::Response{};
          }
        },
        rclcpp::ServicesQoS(), group);
  }

  /// Throws if a service with this spec cannot be added: no name, a timeout that is not positive,
  /// or a name that is already served.
  void check_service_spec(const ServiceSpec& spec) const {
    if (spec.name.empty()) {
      throw std::invalid_argument("A ROS2 service needs a name.");
    }
    if (spec.timeout <= std::chrono::milliseconds::zero()) {
      throw std::invalid_argument(
          fmt::format("The timeout for the ROS2 service '{}' must be positive.", spec.name));
    }
    if (service_starters_.contains(spec.name)) {
      throw ServiceError(
          fmt::format("The ROS2 bridge already serves a service named '{}'.", spec.name));
    }
  }

  /// The part of a service's internal topic names that comes from its name: "svc_" plus the name
  /// without leading slashes, every other non-alphanumeric character replaced by '_'.
  static std::string service_port_stem(std::string_view name) {
    std::string stem = "svc_";
    const std::size_t first = name.find_first_not_of('/');
    if (first == std::string_view::npos) return stem;
    for (const char character : name.substr(first)) {
      stem += std::isalnum(static_cast<unsigned char>(character)) ? character : '_';
    }
    return stem;
  }

  /// Claims the two internal topic names of a service. Throws if a from_ros2 / to_ros2 port or
  /// another service already uses either one (two service names can map to the same ones, such as
  /// "/a/b" and "/a_b"). Both names are checked before either is claimed, so a failure leaves
  /// nothing reserved.
  void reserve_service_ports(const std::string& service_name, const std::string& request_port,
                             const std::string& response_port) {
    for (const std::string* port : {&request_port, &response_port}) {
      if (imported_.contains(*port) || exported_.contains(*port) ||
          service_ports_.contains(*port)) {
        throw PortWiringError(fmt::format(
            "The ROS2 service '{}' needs the internal topic name '{}', which is already in use.",
            service_name, *port));
      }
    }
    service_ports_.insert(request_port);
    service_ports_.insert(response_port);
  }

  /// Records how to start one service. start() replays it on the bridge's node.
  void add_service(const std::string& name, ServiceStarter starter) {
    service_starters_.emplace(name, std::move(starter));
  }

  std::string node_name_;
  // The one GPU every kCudaDevice topic uses (see the constructor).
  int pool_device_ = 0;
  rclcpp::NodeOptions node_options_;
  // True once any tensor topic asks for kCudaDevice: start() then binds the CUDA buffer pool.
  bool uses_cuda_pool_ = false;
  // port_name -> the ImportedTopic<HsdkT> / ExportedTopic<HsdkT> of that port. Type-erased because
  // each from_ros2()/to_ros2() call names its own converter, so the set of HsdkTypes is open.
  std::unordered_map<std::string, std::any, TransparentStringHash, std::equal_to<>> imported_;
  std::unordered_map<std::string, std::any, TransparentStringHash, std::equal_to<>> exported_;

  // Records the ros2_topic each port_name was wired to, alongside imported_/exported_ -- checked
  // by create_graph_topic() so re-wiring the same port_name to a *different* ros2_topic (a caller
  // bug the old config-list design couldn't even express, since a port_name's ros2_topic was
  // fixed once in config) throws instead of silently rebinding it.
  std::unordered_map<std::string, std::string> ingress_ros2_topics_;
  std::unordered_map<std::string, std::string> egress_ros2_topics_;
  // The converter each port was wired with, so a second call cannot name another one for it.
  ConverterMap ingress_converters_;
  ConverterMap egress_converters_;

  // Built by from_ros2<ConverterT>; invoked once by start(). Returns the type-erased
  // subscription object that must be kept alive (same type create_ingress_subscription itself
  // returns).
  using IngressStarter = std::function<std::shared_ptr<void>(
      holoscan::ChannelRuntime&, const holoscan::ChannelEndpointCatalog&, rclcpp::Node&)>;
  // Built by to_ros2<ConverterT>; invoked once by start() with a stop_token from a
  // std::stop_source start() owns. Returns the spawned, joinable poll thread (same as
  // spawn_egress_poll_thread itself returns).
  using EgressStarter =
      std::function<std::thread(holoscan::ChannelRuntime&, const holoscan::ChannelEndpointCatalog&,
                                rclcpp::Node&, std::stop_token)>;
  std::unordered_map<std::string, IngressStarter> ingress_starters_;
  std::unordered_map<std::string, EgressStarter> egress_starters_;
  // Built by serve(); invoked once per start() on the bridge's node.
  std::unordered_map<std::string, ServiceStarter> service_starters_;
  // Internal topic names claimed by graph-routed services, kept so two cannot collide.
  std::unordered_set<std::string, TransparentStringHash, std::equal_to<>> service_ports_;

  // Engaged by start(), disengaged by stop() -- see RuntimeState's own comment above.
  std::optional<RuntimeState> runtime_state_;
};

}  // namespace isaac::os::ros2_bridge

namespace holoscan::robotics::ros2 {
using ::isaac::os::ros2_bridge::PortWiringError;
using ::isaac::os::ros2_bridge::Ros2Bridge;
}  // namespace holoscan::robotics::ros2
