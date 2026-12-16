# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET joint_cpu_messages)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/robotics_schema_helpers.cmake")

set(joint_cpu_messages_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

holoscan_add_flatbuffer_schema(
  TARGET joint_command_cpu_generated
  SCHEMAS joint_command_cpu.fbs
  OUTPUT_DIR "${joint_cpu_messages_generated_dir}"
  BFBS_EMBED
  TRAITS_HEADER joint_command_cpu_schema_traits.h
  MAX_SERIALIZED_SIZE 2048
)

holoscan_add_flatbuffer_schema(
  TARGET joint_state_cpu_generated
  SCHEMAS joint_state_cpu.fbs
  OUTPUT_DIR "${joint_cpu_messages_generated_dir}"
  BFBS_EMBED
  TRAITS_HEADER joint_state_cpu_schema_traits.h
  MAX_SERIALIZED_SIZE 3000
)

add_library(joint_cpu_messages INTERFACE)
add_dependencies(joint_cpu_messages joint_command_cpu_generated joint_state_cpu_generated)
target_link_libraries(joint_cpu_messages INTERFACE
  holoscan::core
  holoscan::schema
)
robotics_configure_schema(joint_cpu_messages joint INTERFACE)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
