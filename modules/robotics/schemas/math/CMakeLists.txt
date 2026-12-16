# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET math_cpu_messages)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/robotics_schema_helpers.cmake")
get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

set(math_cpu_messages_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Embeddable structs, not standalone messages -- no root_type in the .fbs and no TRAITS_* here
# (TRAITS_HEADER and its associated metadata are only needed for a schema with its own
# registered root type).
holoscan_add_flatbuffer_schema(
  TARGET matrix3x4d_generated
  SCHEMAS matrix3x4d.fbs
  OUTPUT_DIR "${math_cpu_messages_generated_dir}"
)

holoscan_add_flatbuffer_schema(
  TARGET matrix6d_generated
  SCHEMAS matrix6d.fbs
  OUTPUT_DIR "${math_cpu_messages_generated_dir}"
)

# Compiled (not INTERFACE, unlike its sibling *_cpu_messages libs): Pack/UnPack need ordinary
# (non-inline) linkage so consumers only need the declaration in matrix*d_adapter.h in scope,
# not the definition -- see matrix3d_adapter.cc et al.
add_library(math_cpu_messages SHARED
  "${_robotics_module_dir}/src/schemas/math/matrix3x4d_adapter.cc"
  "${_robotics_module_dir}/src/schemas/math/matrix6d_adapter.cc"
)
add_dependencies(math_cpu_messages matrix3x4d_generated matrix6d_generated)
target_link_libraries(math_cpu_messages PUBLIC
  Eigen3::Eigen
  $<BUILD_INTERFACE:flatbuffers::flatbuffers>
  $<INSTALL_INTERFACE:flatbuffers::flatbuffers>
  holoscan::core
  holoscan::schema
)
robotics_configure_schema(math_cpu_messages math PUBLIC)
robotics_export_symbols(math_cpu_messages math_cpu_messages)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
