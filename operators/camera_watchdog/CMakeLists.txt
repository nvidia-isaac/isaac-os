# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan-camera)

if(NOT TARGET holoscan::sipl_capture_op)
  message(STATUS "Skipping the camera watchdog because Holoscan Camera does not provide SIPL capture.")
  return()
endif()

add_library(camera_watchdog_op INTERFACE)
add_library(isaac::operators::camera_watchdog ALIAS camera_watchdog_op)
target_include_directories(camera_watchdog_op INTERFACE ${PROJECT_SOURCE_DIR})
target_link_libraries(camera_watchdog_op INTERFACE holoscan::core holoscan::logger holoscan::sipl_capture_op)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
