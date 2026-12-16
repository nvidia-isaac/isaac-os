# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET camera_info_cpu_messages)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/robotics_schema_helpers.cmake")
get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

set(camera_info_cpu_messages_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

holoscan_add_flatbuffer_schema(
  TARGET camera_info_cpu_generated
  SCHEMAS camera_info_cpu.fbs
  INCLUDE_DIRS "${_robotics_module_dir}/schemas/math"
  OUTPUT_DIR "${camera_info_cpu_messages_generated_dir}"
  BFBS_EMBED
  TRAITS_HEADER camera_info_cpu_schema_traits.h
  MAX_SERIALIZED_SIZE 2048
)

add_library(camera_info_cpu_messages INTERFACE)
add_dependencies(camera_info_cpu_messages camera_info_cpu_generated)
target_link_libraries(camera_info_cpu_messages INTERFACE
  holoscan::core
  holoscan::robotics::schemas::math
  holoscan::schema
)
robotics_configure_schema(camera_info_cpu_messages camera_info INTERFACE)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
