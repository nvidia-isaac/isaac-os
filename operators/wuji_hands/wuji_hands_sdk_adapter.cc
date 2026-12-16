/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "operators/wuji_hands/wuji_hands_sdk_adapter.h"

#include <wuji_sdk.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "operators/wuji_hands/wuji_frame_decoding.h"

namespace isaac::os::wuji_hands {
namespace {

// The SDK keeps its last error per thread, so it is read right after the failing call.
std::string sdk_error() {
  const char* detail = wuji_last_error();
  return detail != nullptr ? detail : "the Wuji SDK gave no further detail";
}

struct ScanResults {
  ScanResults() = default;
  ScanResults(const ScanResults&) = delete;
  ScanResults& operator=(const ScanResults&) = delete;
  WujiDiscovered* devices{nullptr};
  std::size_t count{};
  ~ScanResults() { wuji_discovered_free(devices, count); }
};

struct ProbeConnection {
  ProbeConnection() = default;
  ProbeConnection(const ProbeConnection&) = delete;
  ProbeConnection& operator=(const ProbeConnection&) = delete;
  WujiDevice* handle{nullptr};
  ~ProbeConnection() {
    if (handle != nullptr) {
      wuji_dev_disconnect(handle);
      wuji_dev_release(handle);
    }
  }
};

}  // namespace

class WujiHandsSdkAdapter::Impl {
 public:
  Impl() {
    if (wuji_init(nullptr) != WUJI_STATUS_OK) {
      throw std::runtime_error("Unable to start the Wuji SDK: " + sdk_error());
    }
  }

  ~Impl() {
    for (Device& device : devices_) {
      if (device.publisher != nullptr) {
        wuji_joint_command_publisher_close(device.publisher);
      }
      // Closing waits for the stream's final callback, so it runs before the device goes away.
      if (device.subscription != nullptr) {
        wuji_sub_close(device.subscription);
      }
      if (device.handle != nullptr) {
        wuji_dev_disconnect(device.handle);
        wuji_dev_release(device.handle);
      }
    }
    wuji_shutdown();
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  bool discover(std::vector<DiscoveredHand>& hands, std::string& error) {
    ScanResults scan;
    if (wuji_scan(&scan.devices, &scan.count) != WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    std::vector<DiscoveredHand> found;
    std::set<std::string, std::less<>> seen;
    for (std::size_t i = 0; i < scan.count; ++i) {
      const WujiDiscovered& device = scan.devices[i];
      if (device.device_id != WUJI_DEVICE_TYPE_WUJI_HAND_2) {
        continue;
      }
      const std::string serial{device.serial_number};
      if (serial.empty()) {
        error = "A Wuji Hand 2 did not report a serial number. Select its serial explicitly.";
        return false;
      }
      // USB and UDP discovery can report the same device. Probe each serial only once.
      if (!seen.insert(serial).second) {
        continue;
      }
      ProbeConnection probe;
      const WujiConnectTarget target{.kind = WUJI_CONNECT_TARGET_KIND_SN, .value = serial.c_str()};
      if (wuji_connect(&target, "isaac_wuji_discovery", nullptr, &probe.handle) != WUJI_STATUS_OK) {
        error = "unable to inspect Wuji hand " + serial + ": " + sdk_error();
        return false;
      }
      WujiHandedness handedness{};
      if (wuji_hand_2_get_handedness(probe.handle, &handedness) != WUJI_STATUS_OK) {
        error = "unable to read handedness for Wuji hand " + serial + ": " + sdk_error();
        return false;
      }
      if (handedness != WUJI_HANDEDNESS_LEFT && handedness != WUJI_HANDEDNESS_RIGHT) {
        error = "Wuji hand " + serial + " reported unknown handedness";
        return false;
      }
      found.push_back(
          {serial, handedness == WUJI_HANDEDNESS_LEFT ? HandSide::kLeft : HandSide::kRight});
    }
    hands = std::move(found);
    return true;
  }

  bool connect(HandSide side, const std::string& serial_number, std::string& error) {
    Device& device = devices_[static_cast<std::size_t>(side)];
    if (device.handle != nullptr) {
      error = "the hand is already connected";
      return false;
    }
    WujiConnectTarget target{};
    target.kind = WUJI_CONNECT_TARGET_KIND_SN;
    target.value = serial_number.c_str();
    const char* alias = side == HandSide::kLeft ? "isaac_left_wuji_hand" : "isaac_right_wuji_hand";
    if (wuji_connect(&target, alias, nullptr, &device.handle) != WUJI_STATUS_OK) {
      error = sdk_error();
      device.handle = nullptr;
      return false;
    }

    // The SDK reports the model as a hexadecimal device type, such as "0x0002".
    std::array<char, 32> model{};
    if (wuji_dev_model(device.handle, model.data(), model.size()) < 0) {
      error = sdk_error();
      return false;
    }
    if (std::strtol(model.data(), nullptr, 16) != WUJI_DEVICE_TYPE_WUJI_HAND_2) {
      error = "the device is not a Wuji Hand 2 (model " + std::string{model.data()} + ")";
      return false;
    }
    WujiHandedness handedness{};
    if (wuji_hand_2_get_handedness(device.handle, &handedness) != WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    const WujiHandedness expected =
        side == HandSide::kLeft ? WUJI_HANDEDNESS_LEFT : WUJI_HANDEDNESS_RIGHT;
    if (handedness != expected) {
      error = "the device is a " +
              std::string{handedness == WUJI_HANDEDNESS_LEFT ? "left" : "right"} +
              " hand; check that the serial numbers are not swapped";
      return false;
    }
    std::array<float, kJointsPerHand> effort_limits{};
    std::uint32_t online = 0U;
    if (wuji_hand_2_get_all_effort_limit(device.handle, effort_limits.data(), &online) !=
        WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    if (online != kAllJointsOnline) {
      error = "not all 20 joints are online";
      return false;
    }
    if (wuji_hand_2_subscribe_joint_states(device.handle, &Impl::on_joint_states, &device.stream,
                                           &device.subscription) != WUJI_STATUS_OK) {
      error = sdk_error();
      device.subscription = nullptr;
      return false;
    }
    if (wuji_hand_2_joint_command_publish(device.handle, &device.publisher) != WUJI_STATUS_OK) {
      error = sdk_error();
      device.publisher = nullptr;
      return false;
    }
    return true;
  }

  StateStream latest_state(HandSide side, HandJoints& state,
                           std::chrono::steady_clock::time_point& received_at) {
    using enum StateStream;
    Stream& stream = devices_[static_cast<std::size_t>(side)].stream;
    const std::lock_guard lock(stream.mutex);
    if (stream.ended) {
      return kEnded;
    }
    if (!stream.has_state) {
      return kWaiting;
    }
    state = stream.state;
    received_at = stream.received_at;
    return kLive;
  }

  bool set_gains(HandSide side, const HandGains& kp, const HandGains& kd, float effort_limit,
                 std::string& error) {
    WujiDevice* handle = devices_[static_cast<std::size_t>(side)].handle;
    if (handle == nullptr) {
      error = "the hand is not connected";
      return false;
    }
    if (wuji_hand_2_set_all_effort_limit(handle, effort_limit) != WUJI_STATUS_OK ||
        wuji_hand_2_set_all_mit_params(handle, kp.data(), kd.data()) != WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    return true;
  }

  bool send(HandSide side, const HandJoints& command, std::string& error) {
    WujiJointCommandPublisher* publisher = devices_[static_cast<std::size_t>(side)].publisher;
    if (publisher == nullptr) {
      error = "the hand is not connected";
      return false;
    }
    std::array<WujiJointCommand, kJointsPerHand> commands{};
    for (std::size_t joint = 0; joint < kJointsPerHand; ++joint) {
      commands[joint] = {.position = command.position[joint],
                         .velocity = command.velocity[joint],
                         .effort = command.effort[joint]};
    }
    if (wuji_joint_command_publisher_send(publisher, commands.data()) != WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    return true;
  }

  bool set_power(HandSide side, bool powered, std::string& error) {
    WujiDevice* handle = devices_[static_cast<std::size_t>(side)].handle;
    if (handle == nullptr) {
      error = "the hand is not connected";
      return false;
    }
    const WujiStatus status =
        powered ? wuji_hand_2_enable(handle, nullptr) : wuji_hand_2_disable(handle, nullptr);
    if (status != WUJI_STATUS_OK) {
      error = sdk_error();
      return false;
    }
    return true;
  }

 private:
  struct Stream {
    std::mutex mutex;
    HandJoints state{};
    std::chrono::steady_clock::time_point received_at{};
    bool has_state{false};
    bool ended{false};
  };

  struct Device {
    WujiDevice* handle{nullptr};
    WujiSub* subscription{nullptr};
    WujiJointCommandPublisher* publisher{nullptr};
    Stream stream;
  };

  // Runs on an SDK thread. Incomplete frames are skipped; the session's state timeout catches a
  // hand that stops sending complete ones.
  static void on_joint_states(
      WujiFrameKind kind, const WujiJointStateFrame* frame,
      void* user_data) {  // NOSONAR: The vendor C callback ABI requires an opaque context pointer.
    auto* stream = static_cast<Stream*>(user_data);
    const std::lock_guard lock(stream->mutex);
    if (kind == WUJI_FRAME_KIND_END || kind == WUJI_FRAME_KIND_ERROR) {
      stream->ended = true;
      return;
    }
    HandJoints decoded{};
    if (kind != WUJI_FRAME_KIND_OK || frame == nullptr ||
        !decode_joint_state_frame(*frame, decoded)) {
      return;
    }
    stream->state = decoded;
    stream->received_at = std::chrono::steady_clock::now();
    stream->has_state = true;
  }

  std::array<Device, kHandCount> devices_{};
};

WujiHandsSdkAdapter::WujiHandsSdkAdapter() : impl_(std::make_unique<Impl>()) {}

WujiHandsSdkAdapter::~WujiHandsSdkAdapter() = default;

bool WujiHandsSdkAdapter::discover(std::vector<DiscoveredHand>& hands, std::string& error) {
  return impl_->discover(hands, error);
}

bool WujiHandsSdkAdapter::connect(HandSide side, const std::string& serial_number,
                                  std::string& error) {
  return impl_->connect(side, serial_number, error);
}

StateStream WujiHandsSdkAdapter::latest_state(HandSide side, HandJoints& state,
                                              std::chrono::steady_clock::time_point& received_at) {
  return impl_->latest_state(side, state, received_at);
}

bool WujiHandsSdkAdapter::set_gains(HandSide side, const HandGains& kp, const HandGains& kd,
                                    float effort_limit, std::string& error) {
  return impl_->set_gains(side, kp, kd, effort_limit, error);
}

bool WujiHandsSdkAdapter::send(HandSide side, const HandJoints& command, std::string& error) {
  return impl_->send(side, command, error);
}

bool WujiHandsSdkAdapter::enable(HandSide side, std::string& error) {
  return impl_->set_power(side, true, error);
}

bool WujiHandsSdkAdapter::disable(HandSide side, std::string& error) {
  return impl_->set_power(side, false, error);
}

}  // namespace isaac::os::wuji_hands
