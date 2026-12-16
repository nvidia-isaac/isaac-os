# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET recording_schema)
  return()
endif()

include(GNUInstallDirs)
include(isaac_deps/flatbuffers)
include(isaac_deps/holoscan)

get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_recording_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Keep the wire namespace, field IDs, file identifier and embedded BFBS unchanged.
holoscan_add_flatbuffer_schema(
  TARGET tensor_frame_generated
  SCHEMAS tensor_frame.fbs
  OUTPUT_DIR "${_recording_generated_dir}"
  BFBS_EMBED
)

add_library(recording_schema INTERFACE)
add_library(holoscan::robotics::recording_schema ALIAS recording_schema)
add_dependencies(recording_schema tensor_frame_generated)
set_target_properties(recording_schema PROPERTIES
  EXPORT_NAME recording_schema
  HOLOSCAN_ROBOTICS_GENERATED_RECORDING_SCHEMA_DIR "${_recording_generated_dir}"
)
target_compile_features(recording_schema INTERFACE cxx_std_20)
target_include_directories(recording_schema INTERFACE
  $<BUILD_INTERFACE:${_robotics_module_dir}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_include_directories(recording_schema SYSTEM INTERFACE
  $<BUILD_INTERFACE:${_recording_generated_dir}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/recording/generated>
)
# Tensor dtype adapters use DLPack through the SDK's public include contract. This target
# does not depend on CUDA, the MCAP reader, the Foxglove writer or video codec libraries.
target_link_libraries(recording_schema INTERFACE
  $<BUILD_INTERFACE:flatbuffers::flatbuffers>
  $<INSTALL_INTERFACE:flatbuffers::flatbuffers>
  holoscan::core
)
