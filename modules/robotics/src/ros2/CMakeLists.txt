# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Both the repository build and the standalone module use this target definition.
if(TARGET ros2_bridge)
  return()
endif()

include(GNUInstallDirs)
include(isaac_deps/holoscan)
include(isaac_add_ros2_msg_schema)
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

option(HOLOSCAN_ROBOTICS_ROS2_CUDA "Enable ROS 2 CUDA buffer support" OFF)

get_filename_component(robotics_module_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_library(ros2_bridge INTERFACE)
add_library(holoscan::robotics::ros2 ALIAS ros2_bridge)
set_target_properties(ros2_bridge PROPERTIES
  EXPORT_NAME ros2
  HOLOSCAN_ROBOTICS_ROS2_CUDA "${HOLOSCAN_ROBOTICS_ROS2_CUDA}"
)
target_compile_features(ros2_bridge INTERFACE cxx_std_20)
target_include_directories(ros2_bridge INTERFACE
  $<BUILD_INTERFACE:${robotics_module_root}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(ros2_bridge INTERFACE
  # Public converter templates compile calls to fmt and the schema adapters.
  fmt::fmt
  holoscan::core
  holoscan::robotics::schemas::camera_info
  holoscan::robotics::schemas::geometry
  holoscan::robotics::schemas::image
  holoscan::robotics::schemas::joint
  holoscan::robotics::schemas::math
  holoscan::sensor_io
)
# Each ROS message package lists its generated targets in <package>_TARGETS.
# The installed package must discover these packages before loading this target's export.
target_link_libraries(ros2_bridge INTERFACE
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  rclcpp::rclcpp
)

# Use the same explicit feature for dependencies, public definitions, tests and package metadata.
# The standalone default is host-only; the legacy entry preserves dependency autodetection.
if(HOLOSCAN_ROBOTICS_ROS2_CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(cuda_buffer REQUIRED)
  if(NOT TARGET CUDA::cudart OR NOT TARGET cuda_buffer::cuda_buffer)
    message(FATAL_ERROR "ROS 2 GPU support requires the CUDA runtime and cuda_buffer CMake targets.")
  endif()
  target_link_libraries(ros2_bridge INTERFACE
    CUDA::cudart
    cuda_buffer::cuda_buffer
  )
  target_compile_definitions(ros2_bridge INTERFACE ISAAC_ROS2_BRIDGE_CUDA_BUFFER=1)
  message(STATUS "ROS 2 CUDA buffer support is enabled.")
else()
  message(STATUS "ROS 2 CUDA buffer support is disabled; device-memory topics are unavailable.")
endif()

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
