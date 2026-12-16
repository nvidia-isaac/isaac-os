/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ISAAC_OS_COMMON_SIPL_CAMERA_STARTUP_H
#define ISAAC_OS_COMMON_SIPL_CAMERA_STARTUP_H

#include <chrono>
#include <concepts>
#include <exception>
#include <memory>
#include <utility>

#include <holoscan/core/run_session.hpp>
#include <holoscan/logger/logger.hpp>

namespace isaac::os {
namespace detail {

template <typename CameraService>
class CameraStreamingLease {
 public:
  explicit CameraStreamingLease(std::shared_ptr<CameraService> cameras)
      : cameras_(std::move(cameras)) {
    cameras_->add_operator_ref();
  }

  ~CameraStreamingLease() {
    try {
      release();
    } catch (const std::exception& error) {
      HOLOSCAN_LOG_ERROR("Unable to stop camera streaming. {}", error.what());
    } catch (...) {
      HOLOSCAN_LOG_ERROR("Unable to stop camera streaming after an unknown error.");
    }
  }

  // The SDK consumes the reference even if stopping the buffers fails.
  void release() {
    if (auto cameras = std::move(cameras_)) cameras->remove_operator_ref();
  }

  CameraStreamingLease(const CameraStreamingLease&) = delete;
  CameraStreamingLease& operator=(const CameraStreamingLease&) = delete;

 private:
  std::shared_ptr<CameraService> cameras_;
};

}  // namespace detail

// Check the trigger process while the graph runs and once more before accepting bounded completion.
template <typename Session, typename FrameSync>
holoscan::RunTermination wait_with_frame_sync(Session& session, FrameSync& frame_sync) {
  while (!session.wait_for(std::chrono::milliseconds{100})) frame_sync.check_running();
  const auto termination = session.termination();
  if (termination == holoscan::RunTermination::kRequestedCompleted) frame_sync.check_running();
  return termination;
}

// Start streaming before frame sync. Release the cameras after graph cleanup and frame-sync
// shutdown. A graph callback can take the running frame-sync process to monitor it.
template <typename CameraService, typename MakeFrameSync, typename RunGraph>
int run_with_ready_cameras(std::shared_ptr<CameraService> cameras, MakeFrameSync&& make_frame_sync,
                           RunGraph&& run_graph) {
  detail::CameraStreamingLease<CameraService> camera_startup{std::move(cameras)};
  int result;
  {
    auto frame_sync = make_frame_sync();
    frame_sync.start();
    if constexpr (std::invocable<RunGraph&>) {
      result = run_graph();
    } else {
      result = run_graph(frame_sync);
    }
  }
  camera_startup.release();
  return result;
}

}  // namespace isaac::os

#endif  // ISAAC_OS_COMMON_SIPL_CAMERA_STARTUP_H
