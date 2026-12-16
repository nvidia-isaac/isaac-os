# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)
include(GenerateExportHeader)
include(GNUInstallDirs)
# Resolve FlatBuffers before SDK discovery; Eigen uses the SDK find module.
include(isaac_deps/flatbuffers)
include(isaac_deps/holoscan)
include(isaac_deps/eigen)

if(NOT TARGET flatbuffers::flatc)
  message(FATAL_ERROR "Schema generation requires the FlatBuffers compiler. Install flatc with the matching FlatBuffers development package.")
endif()

function(robotics_configure_schema target component scope)
  get_filename_component(module_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
  set(generated_dir "${${target}_generated_dir}")
  if(component STREQUAL "wire")
    set(generated_dir "${wire_generated_dir}")
  endif()
  add_library(holoscan::robotics::schemas::${component} ALIAS ${target})
  set_target_properties(${target} PROPERTIES
    EXPORT_NAME schemas::${component}
    HOLOSCAN_ROBOTICS_GENERATED_SCHEMA_DIR "${generated_dir}"
    HOLOSCAN_ROBOTICS_SCHEMA_COMPONENT "${component}"
  )
  target_compile_features(${target} ${scope} cxx_std_20)
  target_include_directories(${target} ${scope}
    $<BUILD_INTERFACE:${module_dir}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  if(generated_dir)
    target_include_directories(${target} SYSTEM ${scope}
      $<BUILD_INTERFACE:${generated_dir}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/schemas/generated/${component}>
    )
  endif()
endfunction()

function(robotics_export_symbols target header_dir)
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/robotics_version.cmake")
  set(generated_include_dir "${CMAKE_CURRENT_BINARY_DIR}/include")
  string(TOUPPER "${header_dir}" macro_name)
  generate_export_header(${target}
    EXPORT_FILE_NAME "${generated_include_dir}/holoscan/robotics/schemas/${header_dir}/export.hpp"
    EXPORT_MACRO_NAME "HOLOSCAN_ROBOTICS_${macro_name}_EXPORT"
  )
  set_target_properties(${target} PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    HOLOSCAN_ROBOTICS_GENERATED_INCLUDE_DIR "${generated_include_dir}"
    OUTPUT_NAME holoscan_robotics_${target}
    POSITION_INDEPENDENT_CODE ON
    SOVERSION ${HOLOSCAN_ROBOTICS_VERSION_MAJOR}
    VERSION ${HOLOSCAN_ROBOTICS_VERSION}
    VISIBILITY_INLINES_HIDDEN ON
  )
  target_include_directories(${target} PUBLIC $<BUILD_INTERFACE:${generated_include_dir}>)
endfunction()
