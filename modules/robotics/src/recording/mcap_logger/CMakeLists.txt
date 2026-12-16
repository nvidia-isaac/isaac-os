# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET mcap_logger)
  return()
endif()

include(GenerateExportHeader)
include(GNUInstallDirs)
include(isaac_deps/cuda)
include(isaac_deps/foxglove-sdk)
include(isaac_deps/holoscan)

get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
if(NOT TARGET recording_schema)
  add_subdirectory("${_robotics_module_dir}/schemas/recording" recording_schema)
endif()

add_library(mcap_logger SHARED
  frame_encoder.cc
  mcap_sink.cc
)
add_library(holoscan::robotics::mcap_logger ALIAS mcap_logger)
set(_recording_generated_include_dir "${CMAKE_CURRENT_BINARY_DIR}/include")
generate_export_header(mcap_logger
  EXPORT_FILE_NAME
    "${_recording_generated_include_dir}/holoscan/robotics/recording/mcap_logger/export.hpp"
  EXPORT_MACRO_NAME HOLOSCAN_ROBOTICS_MCAP_LOGGER_EXPORT
)
set_target_properties(mcap_logger PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  EXPORT_NAME mcap_logger
  HOLOSCAN_ROBOTICS_GENERATED_INCLUDE_DIR "${_recording_generated_include_dir}"
  OUTPUT_NAME holoscan_robotics_mcap_logger
  POSITION_INDEPENDENT_CODE ON
  SOVERSION ${holoscan_robotics_VERSION_MAJOR}
  VERSION ${holoscan_robotics_VERSION}
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(mcap_logger PUBLIC cxx_std_20)
target_include_directories(mcap_logger
  PUBLIC
    $<BUILD_INTERFACE:${_recording_generated_include_dir}>
    $<BUILD_INTERFACE:${_robotics_module_dir}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${_robotics_module_dir}/src/recording"
)
target_link_libraries(mcap_logger
  PUBLIC
    # Public inline tensor code calls CUDA runtime and fmt functions.
    CUDA::cudart
    fmt::fmt
    holoscan::core
    holoscan::schema
    holoscan::sensor_io
    $<BUILD_INTERFACE:isaac::foxglove_sdk>
    $<INSTALL_INTERFACE:holoscan::robotics::detail::foxglove_sdk>
    recording_schema
)

if(ISAAC_ENABLE_NV_VIDEO_SDK)
  include("${_robotics_module_dir}/cmake/robotics_runtime_helpers.cmake")
  # This definition changes FrameEncoder's layout, so every consumer must agree.
  # Codec implementation libraries stay private: public headers forward-declare the session.
  target_compile_definitions(mcap_logger PUBLIC ISAAC_ENABLE_NV_VIDEO_SDK)
  target_link_libraries(mcap_logger
    PRIVATE
      CUDA::cuda_driver
      CUDA::nppidei
  )
  robotics_link_private_runtime(mcap_logger image_schema)
  robotics_link_private_runtime(mcap_logger nv_video_encoder)
endif()

# Behavior tests use the schema fixtures; replay round trips also need the writer.
if(ISAAC_BUILD_TESTS AND (LIB_mcap_logger OR HOLOSCAN_ROBOTICS_BUILD_SCHEMAS))
  include(isaac_deps/mcap)
  add_subdirectory(tests)
endif()
