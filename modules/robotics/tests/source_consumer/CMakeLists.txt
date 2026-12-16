# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(robotics_source_consumer VERSION 9.8.7 LANGUAGES C CXX)

if(NOT IS_DIRECTORY "${ROBOTICS_SOURCE_DIR}")
  message(FATAL_ERROR "Set ROBOTICS_SOURCE_DIR to an isolated copy of modules/robotics.")
endif()

set(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS OFF CACHE BOOL "Build robotics schemas")
set(HOLOSCAN_ROBOTICS_BUILD_ROS2 OFF CACHE BOOL "Build robotics ROS 2 integration")
set(ISAAC_BUILD_TESTS OFF CACHE BOOL "Build Isaac OS tests")
add_subdirectory("${ROBOTICS_SOURCE_DIR}" robotics)

# The executable is defined in the parent directory to test dependency visibility.
# Reuse the public example, which checks transform insertion and interpolation.
add_executable(robotics_source_consumer "${ROBOTICS_SOURCE_DIR}/examples/pose_tree/main.cc")
target_link_libraries(robotics_source_consumer PRIVATE holoscan::robotics::pose_tree)
enable_testing()
add_test(NAME robotics_source_consumer COMMAND robotics_source_consumer)
