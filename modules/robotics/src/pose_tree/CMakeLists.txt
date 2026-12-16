# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET pose_tree)
  return()
endif()

include(GenerateExportHeader)
include(GNUInstallDirs)
if(NOT TARGET Eigen3::Eigen)
  include(isaac_deps/eigen)
endif()
if(NOT TARGET holoscan::core)
  include(isaac_deps/holoscan)
endif()

get_filename_component(_robotics_module_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${_robotics_module_source_dir}/cmake/robotics_version.cmake")
set(_pose_tree_generated_include_dir "${CMAKE_CURRENT_BINARY_DIR}/include")

add_library(pose_tree SHARED
  first_fit_allocator_base.cpp
  pose_tree.cpp
  pose_tree_history.cpp
)
add_library(holoscan::robotics::pose_tree ALIAS pose_tree)

# This is a development ABI. Source aliases do not make the implementation ABI stable.
set_target_properties(pose_tree PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  EXPORT_NAME pose_tree
  HOLOSCAN_ROBOTICS_GENERATED_INCLUDE_DIR "${_pose_tree_generated_include_dir}"
  OUTPUT_NAME holoscan_robotics_pose_tree
  POSITION_INDEPENDENT_CODE ON
  SOVERSION ${HOLOSCAN_ROBOTICS_VERSION_MAJOR}
  VERSION ${HOLOSCAN_ROBOTICS_VERSION}
  VISIBILITY_INLINES_HIDDEN ON
)
generate_export_header(pose_tree
  EXPORT_FILE_NAME
    "${_pose_tree_generated_include_dir}/holoscan/robotics/pose_tree/export.hpp"
  EXPORT_MACRO_NAME HOLOSCAN_ROBOTICS_POSE_TREE_EXPORT
)
target_compile_features(pose_tree PUBLIC cxx_std_20)
target_include_directories(pose_tree PUBLIC
  $<BUILD_INTERFACE:${_pose_tree_generated_include_dir}>
  $<BUILD_INTERFACE:${_robotics_module_source_dir}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(pose_tree
  PUBLIC
    Eigen3::Eigen
    holoscan::core
)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
