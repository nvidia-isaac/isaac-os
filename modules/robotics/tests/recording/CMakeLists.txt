# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(robotics_recording_installed_consumer LANGUAGES CXX)

enable_testing()

# None of the recording components requires the optional ROS bridge.
foreach(_package IN ITEMS ament_cmake cuda_buffer geometry_msgs nav_msgs rclcpp sensor_msgs)
  set("CMAKE_DISABLE_FIND_PACKAGE_${_package}" TRUE)
endforeach()

if(ROBOTICS_RECORDING_CASE STREQUAL "recording_schema_only")
  # The SDK itself can require CUDA; this component adds no writer dependency.
  find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS recording_schema)
  foreach(_target IN ITEMS
      holoscan::robotics::detail::foxglove_c holoscan::robotics::detail::foxglove_sdk
      holoscan::robotics::mcap_logger holoscan::robotics::mcap_replayer)
    if(TARGET "${_target}")
      message(FATAL_ERROR "A recording schema import loaded a writer or reader dependency")
    endif()
  endforeach()
  add_executable(robotics_recording_schema_consumer schema.cc)
  target_link_libraries(robotics_recording_schema_consumer PRIVATE holoscan::robotics::recording_schema)
  add_test(NAME robotics_recording_schema_consumer COMMAND robotics_recording_schema_consumer)
  set_tests_properties(robotics_recording_schema_consumer PROPERTIES TIMEOUT 30)
elseif(ROBOTICS_RECORDING_CASE STREQUAL "logger_only")
  find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS mcap_logger)
  if(TARGET holoscan::robotics::mcap_replayer OR TARGET mcap)
    message(FATAL_ERROR "A logger-only import loaded the replay component or MCAP reader archive")
  endif()
  add_executable(robotics_logger_consumer logger.cc)
  target_link_libraries(robotics_logger_consumer PRIVATE holoscan::robotics::mcap_logger)
  add_test(NAME robotics_logger_consumer
    COMMAND robotics_logger_consumer "${CMAKE_CURRENT_BINARY_DIR}/logger-only.mcap")
  set_tests_properties(robotics_logger_consumer PROPERTIES TIMEOUT 30)
elseif(ROBOTICS_RECORDING_CASE STREQUAL "optional_logger_unbuilt")
  find_package(holoscan-robotics CONFIG REQUIRED
    COMPONENTS recording_schema OPTIONAL_COMPONENTS mcap_logger)
  if(NOT holoscan-robotics_FOUND OR NOT TARGET holoscan::robotics::recording_schema)
    message(FATAL_ERROR "An unavailable optional logger prevented schema discovery")
  endif()
  if(holoscan-robotics_mcap_logger_FOUND OR TARGET holoscan::robotics::mcap_logger)
    message(FATAL_ERROR "The package exposed a logger component that was not built")
  endif()
  return()
elseif(ROBOTICS_RECORDING_CASE STREQUAL "required_logger_missing")
  set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit TRUE)
  find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS mcap_logger)
  return()
elseif(ROBOTICS_RECORDING_CASE STREQUAL "replayer_only")
  # Preserve SDK prerequisites while testing the replay target in isolation.
  find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS mcap_replayer)
  if(TARGET holoscan::robotics::mcap_logger OR TARGET holoscan::robotics::detail::foxglove_sdk
      OR TARGET holoscan::robotics::detail::foxglove_c)
    message(FATAL_ERROR "A replay-only import loaded the recording or Foxglove targets")
  endif()
  get_target_property(_replayer_links holoscan::robotics::mcap_replayer INTERFACE_LINK_LIBRARIES)
  if(_replayer_links MATCHES "foxglove|mcap_logger|mcap::|libmcap|\\.a($|;|>)"
      OR "mcap" IN_LIST _replayer_links)
    message(FATAL_ERROR "The replay target exposes a private recording or static MCAP dependency")
  endif()
  add_executable(robotics_replayer_consumer replayer.cc)
  target_link_libraries(robotics_replayer_consumer PRIVATE holoscan::robotics::mcap_replayer)
  add_test(NAME robotics_replayer_consumer
    COMMAND robotics_replayer_consumer "${CMAKE_CURRENT_BINARY_DIR}/absent-recording.mcap")
  set_tests_properties(robotics_replayer_consumer PROPERTIES TIMEOUT 30)
else()
  find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS mcap_logger mcap_replayer schemas)
  add_executable(robotics_recording_roundtrip roundtrip.cc)
  # The installed targets must supply all dependencies and the C++20 requirement.
  target_link_libraries(robotics_recording_roundtrip PRIVATE
    holoscan::robotics::mcap_logger
    holoscan::robotics::mcap_replayer
    holoscan::robotics::schemas
  )
  add_test(NAME robotics_recording_roundtrip
    COMMAND robotics_recording_roundtrip "${CMAKE_CURRENT_BINARY_DIR}/roundtrip.mcap")
  set_tests_properties(robotics_recording_roundtrip PROPERTIES TIMEOUT 30)
endif()

if(TARGET holoscan::robotics OR TARGET holoscan::robotics::ros2)
  message(FATAL_ERROR "A recording component request loaded the aggregate or ROS targets")
endif()
