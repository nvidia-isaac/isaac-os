# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
include("${CMAKE_CURRENT_LIST_DIR}/cmake/robotics_version.cmake")
project(holoscan_robotics VERSION ${HOLOSCAN_ROBOTICS_VERSION} LANGUAGES C CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

# Full-checkout builds reuse the Isaac OS dependency setup.
get_filename_component(_isaac_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_robotics_has_isaac_deps FALSE)
if(EXISTS "${_isaac_source_dir}/cmake/isaac_deps/holoscan.cmake")
  set(_robotics_has_isaac_deps TRUE)
  list(APPEND CMAKE_MODULE_PATH "${_isaac_source_dir}/cmake")
endif()
option(ISAAC_BUILD_TESTS "Build tests" ${PROJECT_IS_TOP_LEVEL})
option(HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA "Build the shared recording format" OFF)
option(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER "Build MCAP recording and live Foxglove streaming" OFF)
option(HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER "Build MCAP replay" OFF)
option(ISAAC_ENABLE_NV_VIDEO_SDK "Enable NVIDIA Video Codec SDK support" OFF)
if(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER OR HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER)
  set(HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA ON)
endif()
option(HOLOSCAN_ROBOTICS_BUILD_POSE_TREE "Build the pose tree component" ON)
option(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS "Build the complete schema component" ON)
option(HOLOSCAN_ROBOTICS_BUILD_ROS2 "Build the ROS 2 component" OFF)
option(HOLOSCAN_ROBOTICS_ROS2_CUDA "Enable the ROS 2 CUDA buffer backend" OFF)

if(NOT _robotics_has_isaac_deps AND
    (HOLOSCAN_ROBOTICS_BUILD_SCHEMAS OR HOLOSCAN_ROBOTICS_BUILD_ROS2 OR
     HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA OR ISAAC_BUILD_TESTS))
  message(FATAL_ERROR
    "An isolated robotics source tree supports pose tree only. Schemas, ROS 2, recording, and module tests require the full Isaac OS checkout. Configure with -DHOLOSCAN_ROBOTICS_BUILD_SCHEMAS=OFF -DHOLOSCAN_ROBOTICS_BUILD_ROS2=OFF -DHOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA=OFF -DHOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER=OFF -DHOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER=OFF -DISAAC_BUILD_TESTS=OFF.")
endif()

if(HOLOSCAN_ROBOTICS_BUILD_ROS2 AND NOT HOLOSCAN_ROBOTICS_BUILD_SCHEMAS)
  message(FATAL_ERROR "ROS 2 requires the schema component. Enable HOLOSCAN_ROBOTICS_BUILD_SCHEMAS.")
endif()
if(NOT HOLOSCAN_ROBOTICS_BUILD_POSE_TREE AND NOT HOLOSCAN_ROBOTICS_BUILD_SCHEMAS
    AND NOT HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA)
  message(FATAL_ERROR "No robotics components were selected. Enable pose tree, schemas, or recording.")
endif()

# The installed SDK supplies its own compatible FlatBuffers compiler and runtime.
# Root builds retain the repository's dependency setup and reuse existing targets.
if(NOT _robotics_has_isaac_deps)
  # This also covers an isolated module added by a downstream CMake project.
  # Check any SDK already loaded by the caller before discovering its package.
  if(TARGET holoscan::core)
    foreach(_robotics_sdk_version IN ITEMS Holoscan_VERSION holoscan_VERSION HOLOSCAN_VERSION)
      if(DEFINED ${_robotics_sdk_version} AND NOT "${${_robotics_sdk_version}}" STREQUAL "" AND
          ("${${_robotics_sdk_version}}" VERSION_LESS 5.1 OR
           "${${_robotics_sdk_version}}" VERSION_GREATER_EQUAL 6.0))
        message(FATAL_ERROR "Robotics requires Holoscan 5.1 or later in the 5.x series; the caller loaded ${${_robotics_sdk_version}}.")
      endif()
    endforeach()
  endif()
  # GLOBAL keeps dependency targets visible to consumers outside this directory.
  find_package(Holoscan 5.1...<6.0 REQUIRED CONFIG GLOBAL)
  find_package(Eigen3 3.3 REQUIRED GLOBAL)
elseif(PROJECT_IS_TOP_LEVEL)
  include(isaac_deps/holoscan)
  if(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS OR HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA)
    if(NOT TARGET flatbuffers::flatc OR NOT TARGET flatbuffers::flatbuffers)
      message(FATAL_ERROR "Schema generation requires both flatc and the FlatBuffers runtime targets.")
    endif()
  endif()
endif()
if(ISAAC_BUILD_TESTS)
  enable_testing()
endif()

# A module import always advertises complete components. Root builds may already
# have some of these targets, so each canonical target file guards its definition.
if(HOLOSCAN_ROBOTICS_BUILD_POSE_TREE)
  add_subdirectory(src/pose_tree)
endif()
if(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS)
  # Math precedes the schemas that embed its native adapters.
  add_subdirectory(schemas/math)
  add_subdirectory(schemas/camera_info)
  add_subdirectory(schemas/geometry)
  add_subdirectory(src/schemas/image)
  add_subdirectory(schemas/joint)
  add_subdirectory(src/schemas/wire)
  add_library(robotics_schemas INTERFACE)
  add_library(holoscan::robotics::schemas ALIAS robotics_schemas)
  set_target_properties(robotics_schemas PROPERTIES EXPORT_NAME schemas)
  target_link_libraries(robotics_schemas INTERFACE
    camera_info_cpu_messages
    geometry_cpu_messages
    image_schema
    isaac_messages_cc
    joint_cpu_messages
    math_cpu_messages
  )
endif()
if(HOLOSCAN_ROBOTICS_BUILD_ROS2)
  add_subdirectory(src/ros2)
endif()

# Recording is opt-in. Only the writer loads Foxglove; replay remains independent.
if(HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA)
  include(isaac_install)
  add_subdirectory(schemas/recording)
  if(ISAAC_ENABLE_NV_VIDEO_SDK AND
      (HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER OR HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER))
    # Root applications may define image_schema without selecting it for installation.
    if(NOT HOLOSCAN_ROBOTICS_BUILD_SCHEMAS OR NOT TARGET image_schema)
      message(FATAL_ERROR "Recording with video codecs requires HOLOSCAN_ROBOTICS_BUILD_SCHEMAS.")
    endif()
    if((HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER OR ISAAC_BUILD_TESTS) AND NOT TARGET nv_video_decoder)
      add_subdirectory(src/recording/nv_video_decoder)
    endif()
    if(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER AND NOT TARGET nv_video_encoder)
      add_subdirectory(src/recording/nv_video_encoder)
    endif()
  endif()
  if(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER)
    add_subdirectory(src/recording/mcap_logger)
  endif()
  if(HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER)
    add_subdirectory(src/recording/mcap_replayer)
  endif()
endif()

set(_robotics_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/holoscan-robotics")
set(HOLOSCAN_ROBOTICS_BUILT_COMPONENTS)
add_library(robotics INTERFACE)
add_library(holoscan::robotics ALIAS robotics)
set_target_properties(robotics PROPERTIES EXPORT_NAME robotics)

function(robotics_install_component name)
  install(TARGETS ${ARGN} EXPORT Robotics${name}Targets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT holoscan-robotics
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT holoscan-robotics
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT holoscan-robotics
  )
  install(EXPORT Robotics${name}Targets
    FILE "Robotics${name}Targets.cmake"
    NAMESPACE holoscan::robotics::
    DESTINATION "${_robotics_config_dir}" COMPONENT holoscan-robotics
  )
  foreach(target IN LISTS ARGN)
    get_target_property(generated_include_dir ${target} HOLOSCAN_ROBOTICS_GENERATED_INCLUDE_DIR)
    if(generated_include_dir)
      install(DIRECTORY "${generated_include_dir}/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT holoscan-robotics)
    endif()
    get_target_property(generated_schema_dir ${target} HOLOSCAN_ROBOTICS_GENERATED_SCHEMA_DIR)
    if(generated_schema_dir)
      get_target_property(schema_component ${target} HOLOSCAN_ROBOTICS_SCHEMA_COMPONENT)
      install(DIRECTORY "${generated_schema_dir}/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/schemas/generated/${schema_component}"
        COMPONENT holoscan-robotics
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.bfbs")
    endif()
  endforeach()
endfunction()

if(HOLOSCAN_ROBOTICS_BUILD_POSE_TREE)
  list(APPEND HOLOSCAN_ROBOTICS_BUILT_COMPONENTS pose_tree)
  target_link_libraries(robotics INTERFACE pose_tree)
  robotics_install_component(pose_tree pose_tree)
  install(DIRECTORY include/holoscan/robotics/detail include/holoscan/robotics/pose_tree
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics" COMPONENT holoscan-robotics)
endif()
if(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS)
  list(APPEND HOLOSCAN_ROBOTICS_BUILT_COMPONENTS schemas)
  target_link_libraries(robotics INTERFACE robotics_schemas)
  robotics_install_component(schemas
    camera_info_cpu_messages geometry_cpu_messages image_schema isaac_messages_cc
    joint_cpu_messages math_cpu_messages robotics_schemas)
  install(DIRECTORY include/holoscan/robotics/schemas
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics" COMPONENT holoscan-robotics)
  install(DIRECTORY schemas/camera_info schemas/geometry schemas/joint schemas/math schemas/wire
    DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/schemas" COMPONENT holoscan-robotics
    FILES_MATCHING PATTERN "*.fbs")
endif()
set(HOLOSCAN_ROBOTICS_BUILT_ROS2_CUDA OFF)
if(HOLOSCAN_ROBOTICS_BUILD_ROS2)
  list(APPEND HOLOSCAN_ROBOTICS_BUILT_COMPONENTS ros2)
  target_link_libraries(robotics INTERFACE ros2_bridge)
  get_target_property(HOLOSCAN_ROBOTICS_BUILT_ROS2_CUDA ros2_bridge HOLOSCAN_ROBOTICS_ROS2_CUDA)
  robotics_install_component(ros2 ros2_bridge)
  install(DIRECTORY include/holoscan/robotics/ros2
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics" COMPONENT holoscan-robotics)
endif()
set(HOLOSCAN_ROBOTICS_BUILT_RECORDING_VIDEO_CODECS OFF)
include("${CMAKE_CURRENT_LIST_DIR}/cmake/robotics_recording.cmake")
robotics_install_recording_components()

install(TARGETS robotics EXPORT RoboticsTargets COMPONENT holoscan-robotics)
install(EXPORT RoboticsTargets FILE RoboticsTargets.cmake NAMESPACE holoscan::
  DESTINATION "${_robotics_config_dir}" COMPONENT holoscan-robotics)
# Dependencies can be created in another component directory or built by CPM.
# Read the selected versions from the directories that defined their targets.
if(HOLOSCAN_ROBOTICS_BUILD_POSE_TREE OR HOLOSCAN_ROBOTICS_BUILD_SCHEMAS)
  get_target_property(_robotics_eigen_source_dir Eigen3::Eigen SOURCE_DIR)
  get_directory_property(Eigen3_VERSION DIRECTORY "${_robotics_eigen_source_dir}"
    DEFINITION Eigen3_VERSION)
  if(NOT Eigen3_VERSION)
    message(FATAL_ERROR "Cannot determine the Eigen version used by the robotics module.")
  endif()
endif()
if(HOLOSCAN_ROBOTICS_BUILD_SCHEMAS OR HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA)
  get_target_property(_robotics_flatbuffers_source_dir flatbuffers::flatbuffers SOURCE_DIR)
  get_target_property(_robotics_flatbuffers_imported flatbuffers::flatbuffers IMPORTED)
  if(_robotics_flatbuffers_imported)
    get_directory_property(Flatbuffers_VERSION DIRECTORY "${_robotics_flatbuffers_source_dir}"
      DEFINITION Flatbuffers_VERSION)
  else()
    get_directory_property(Flatbuffers_VERSION DIRECTORY "${_robotics_flatbuffers_source_dir}"
      DEFINITION FlatBuffers_VERSION)
  endif()
  if(NOT Flatbuffers_VERSION)
    message(FATAL_ERROR "Cannot determine the FlatBuffers version used by the robotics module.")
  endif()
endif()
configure_package_config_file(cmake/holoscan-robotics-config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/holoscan-robotics-config.cmake"
  INSTALL_DESTINATION "${_robotics_config_dir}"
  PATH_VARS CMAKE_INSTALL_DATADIR CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/holoscan-robotics-config-version.cmake"
  VERSION ${HOLOSCAN_ROBOTICS_VERSION}
  COMPATIBILITY ExactVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/holoscan-robotics-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/holoscan-robotics-config-version.cmake"
  DESTINATION "${_robotics_config_dir}" COMPONENT holoscan-robotics)
install(FILES docs/installed.md
  DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics"
  RENAME README.md COMPONENT holoscan-robotics)
install(FILES docs/reference/schema_size_limits.md
  DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/reference"
  COMPONENT holoscan-robotics)
install(FILES metadata.json
  DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics" COMPONENT holoscan-robotics)
install(FILES LICENSE.txt
  DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics" COMPONENT holoscan-robotics)
if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
