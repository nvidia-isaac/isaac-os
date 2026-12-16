# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET mcap_replayer)
  return()
endif()

include(GenerateExportHeader)
include(GNUInstallDirs)
include(isaac_deps/holoscan)
include(isaac_deps/mcap)

get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
if(NOT TARGET recording_schema)
  add_subdirectory("${_robotics_module_dir}/schemas/recording" recording_schema)
endif()

add_library(mcap_replayer SHARED
  compressed_video_builder.cc
  mcap_file.cc
  mcap_replayer.cc
  pacing.cc
  replay_stats.cc
)
add_library(holoscan::robotics::mcap_replayer ALIAS mcap_replayer)
set(_recording_generated_include_dir "${CMAKE_CURRENT_BINARY_DIR}/include")
generate_export_header(mcap_replayer
  EXPORT_FILE_NAME
    "${_recording_generated_include_dir}/holoscan/robotics/recording/mcap_replayer/export.hpp"
  EXPORT_MACRO_NAME HOLOSCAN_ROBOTICS_MCAP_REPLAYER_EXPORT
)
set_target_properties(mcap_replayer PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  EXPORT_NAME mcap_replayer
  HOLOSCAN_ROBOTICS_GENERATED_INCLUDE_DIR "${_recording_generated_include_dir}"
  OUTPUT_NAME holoscan_robotics_mcap_replayer
  POSITION_INDEPENDENT_CODE ON
  SOVERSION ${holoscan_robotics_VERSION_MAJOR}
  VERSION ${holoscan_robotics_VERSION}
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(mcap_replayer PUBLIC cxx_std_20)
target_include_directories(mcap_replayer
  PUBLIC
    $<BUILD_INTERFACE:${_recording_generated_include_dir}>
    $<BUILD_INTERFACE:${_robotics_module_dir}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${_robotics_module_dir}/src/recording"
)
# Public headers contain MCAP types. Expose headers, never the static archive: a downstream
# shared library must not re-export MCAP's zstd symbols and collide with Foxglove's own zstd.
target_include_directories(mcap_replayer SYSTEM PUBLIC
  "$<BUILD_INTERFACE:$<TARGET_PROPERTY:mcap,INTERFACE_INCLUDE_DIRECTORIES>>"
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/third_party>
)
target_link_options(mcap_replayer PRIVATE "-Wl,--exclude-libs,ALL")
target_link_libraries(mcap_replayer
  PUBLIC
    holoscan::core
    holoscan::schema
    holoscan::sensor_io
    recording_schema
  PRIVATE
    fmt::fmt
    mcap
)

if(ISAAC_ENABLE_NV_VIDEO_SDK)
  include("${_robotics_module_dir}/cmake/robotics_runtime_helpers.cmake")
  include(isaac_deps/cuda)
  # Only the implementation uses NVDEC/NPP. This definition does not affect public layouts.
  target_compile_definitions(mcap_replayer PRIVATE ISAAC_ENABLE_NV_VIDEO_SDK)
  target_link_libraries(mcap_replayer
    PRIVATE
      CUDA::cuda_driver
      CUDA::nppicc
      CUDA::nppidei
  )
  robotics_link_private_runtime(mcap_replayer nv_video_decoder)
endif()

# Behavior tests use the schema fixtures; replay round trips also need the writer.
if(ISAAC_BUILD_TESTS AND (LIB_mcap_replayer OR
    (HOLOSCAN_ROBOTICS_BUILD_SCHEMAS AND HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER)))
  include(isaac_deps/mcap)
  add_subdirectory(tests)
endif()
