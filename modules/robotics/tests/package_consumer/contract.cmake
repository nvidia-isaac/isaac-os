# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(robotics_subset output)
  if(ROBOTICS_BUILT_POSE)
    set(${output} pose_tree PARENT_SCOPE)
  elseif(ROBOTICS_BUILT_SCHEMAS)
    set(${output} schemas PARENT_SCOPE)
  else()
    message(FATAL_ERROR "Package test requires at least one public component")
  endif()
endfunction()

function(robotics_consumer name component)
  cmake_path(IS_PREFIX ROBOTICS_EXPECT_PREFIX "${holoscan-robotics_DIR}" NORMALIZE _relocated)
  if(NOT _relocated)
    message(FATAL_ERROR
      "Consumer found robotics outside the relocated prefix: ${holoscan-robotics_DIR}")
  endif()

  # Inspect the real imported target usage requirements, not a hand-built mock.
  get_property(_imports DIRECTORY PROPERTY IMPORTED_TARGETS)
  foreach(_target IN LISTS _imports)
    if(NOT _target MATCHES "^holoscan::robotics($|::)")
      continue()
    endif()
    get_target_property(_configurations "${_target}" IMPORTED_CONFIGURATIONS)
    set(_properties
      IMPORTED_LOCATION
      INTERFACE_INCLUDE_DIRECTORIES
      INTERFACE_LINK_DIRECTORIES
      INTERFACE_LINK_LIBRARIES
      INTERFACE_SOURCES
      INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
    )
    foreach(_configuration IN LISTS _configurations)
      list(APPEND _properties "IMPORTED_LOCATION_${_configuration}")
    endforeach()
    foreach(_property IN LISTS _properties)
      get_target_property(_value "${_target}" "${_property}")
      string(REPLACE "${ROBOTICS_EXPECT_PREFIX}" "<relocated-prefix>" _value "${_value}")
      foreach(_forbidden IN ITEMS
          "${ROBOTICS_FORBIDDEN_SOURCE}" "${ROBOTICS_FORBIDDEN_BUILD}" "${ROBOTICS_FORBIDDEN_PREFIX}")
        string(FIND "${_value}" "${_forbidden}" _match)
        if(NOT _match EQUAL -1)
          message(FATAL_ERROR "${_target} ${_property} leaks ${_forbidden}: ${_value}")
        endif()
      endforeach()
    endforeach()
  endforeach()

  set(_pose OFF)
  set(_ros2 OFF)
  set(_schemas OFF)
  if(component STREQUAL "whole")
    set(_target holoscan::robotics)
    set(_pose "${ROBOTICS_BUILT_POSE}")
    set(_ros2 "${ROBOTICS_BUILT_ROS2}")
    set(_schemas "${ROBOTICS_BUILT_SCHEMAS}")
  else()
    set(_target "holoscan::robotics::${component}")
    if(component STREQUAL "pose_tree")
      set(_pose ON)
    elseif(component STREQUAL "schemas")
      set(_schemas ON)
    elseif(component STREQUAL "ros2")
      # ROS exposes only its required schema dependencies. The schema component
      # separately promises all schema families, including the wire messages.
      set(_ros2 ON)
    endif()
  endif()
  if(NOT TARGET "${_target}")
    message(FATAL_ERROR "Package did not define ${_target}")
  endif()
  if(_schemas)
    if(NOT holoscan-robotics_SCHEMA_DIR STREQUAL ROBOTICS_EXPECT_SCHEMA_DIR)
      message(FATAL_ERROR
        "Schema source directory did not relocate: ${holoscan-robotics_SCHEMA_DIR}")
    endif()
    foreach(_schema IN ITEMS math/matrix3x4d.fbs joint/joint_state_cpu.fbs)
      if(NOT EXISTS "${holoscan-robotics_SCHEMA_DIR}/${_schema}")
        message(FATAL_ERROR "Installed reusable schema is missing: ${_schema}")
      endif()
    endforeach()
  endif()
  add_executable("${name}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/main.cc")
  target_compile_definitions("${name}" PRIVATE
    "ROBOTICS_CONSUMER_POSE=$<BOOL:${_pose}>"
    "ROBOTICS_CONSUMER_ROS2=$<BOOL:${_ros2}>"
    "ROBOTICS_CONSUMER_SCHEMAS=$<BOOL:${_schemas}>"
    "ROBOTICS_EXPECT_ROS2_CUDA=$<BOOL:${holoscan-robotics_ROS2_CUDA}>"
  )
  # Deliberately do not set a language standard or checkout include directory:
  # the installed public target must carry its C++20 and header requirements.
  target_link_libraries("${name}" PRIVATE "${_target}")
  add_test(NAME "${name}" COMMAND "${name}")
  set_tests_properties("${name}" PROPERTIES TIMEOUT 30)
endfunction()
