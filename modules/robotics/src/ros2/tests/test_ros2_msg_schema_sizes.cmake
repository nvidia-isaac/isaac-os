# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tests the size rules of isaac_add_ros2_msg_schema without a ROS 2 install: the sizes a call asks
# for, and what a later call does when it meets a message that was already generated. Run with
#   cmake -DREPO=<repository root> -P test_ros2_msg_schema_sizes.cmake

cmake_minimum_required(VERSION 3.24)

include("${REPO}/cmake/isaac_add_ros2_msg_schema.cmake")

# Keep what the code under test reports instead of stopping at the first error.
function(message MODE)
  string(JOIN "" _text ${ARGN})
  set_property(GLOBAL APPEND PROPERTY REPORTED "${MODE}: ${_text}")
endfunction()

function(fail WHAT)
  _message(SEND_ERROR "FAIL: ${WHAT}")
endfunction()

function(expect_equal WHAT ACTUAL EXPECTED)
  if(NOT "${ACTUAL}" STREQUAL "${EXPECTED}")
    fail("${WHAT}: expected '${EXPECTED}', got '${ACTUAL}'")
  endif()
endfunction()

function(expect_reported WHAT PATTERN)
  get_property(_reported GLOBAL PROPERTY REPORTED)
  if(NOT "${_reported}" MATCHES "${PATTERN}")
    fail("${WHAT}: expected a report matching '${PATTERN}', got '${_reported}'")
  endif()
endfunction()

function(expect_nothing_reported WHAT)
  get_property(_reported GLOBAL PROPERTY REPORTED)
  if(_reported)
    fail("${WHAT}: expected no report, got '${_reported}'")
  endif()
endfunction()

# One line of the closure the code generator prints: name, stem, source and nested messages.
function(entry OUT FULL NESTED)
  set("${OUT}" "${FULL}\tstem\t/none.msg\t${NESTED}" PARENT_SCOPE)
endfunction()

set(OUTER "t/msg/Outer")
set(INNER "t/msg/Inner")
set(DEEP "t/msg/Deep")
set(OTHER "t/msg/Other")

# A nested message takes the size of the message that nests it, the default included.
entry(_inner "${INNER}" "")
entry(_outer "${OUTER}" "${INNER}")
_isaac_ros2_msg_schema_wanted_sizes(
  DEFAULT 4096 REQUESTED "${OUTER}" EXPLICIT "" CLOSURE "${_inner}" "${_outer}")
expect_equal("outer takes the default" "${_wanted_size_${OUTER}}" 4096)
expect_equal("nested takes the default" "${_wanted_size_${INNER}}" 4096)
expect_equal("nested names its parent" "${_wanted_from_${INNER}}" "${OUTER}")
expect_equal("a listed message names no parent" "${_wanted_from_${OUTER}}" "")

# An explicit size on the parent is inherited, even when it is below the default.
unset(_wanted_size_${INNER})
_isaac_ros2_msg_schema_wanted_sizes(
  DEFAULT 4096 REQUESTED "${OUTER}" EXPLICIT "${OUTER}=1024" CLOSURE "${_inner}" "${_outer}")
expect_equal("explicit parent size" "${_wanted_size_${OUTER}}" 1024)
expect_equal("nested inherits an explicit size" "${_wanted_size_${INNER}}" 1024)

# Every level below the listed message inherits.
entry(_deep "${DEEP}" "")
entry(_inner_of_deep "${INNER}" "${DEEP}")
entry(_outer_of_inner "${OUTER}" "${INNER}")
_isaac_ros2_msg_schema_wanted_sizes(
  DEFAULT 4096 REQUESTED "${OUTER}" EXPLICIT "${OUTER}=8192"
  CLOSURE "${_deep}" "${_inner_of_deep}" "${_outer_of_inner}")
expect_equal("a nested level inherits" "${_wanted_size_${INNER}}" 8192)
expect_equal("a deeper level inherits" "${_wanted_size_${DEEP}}" 8192)

# A message nested by several messages takes the largest of their sizes, in either order.
entry(_other "${OTHER}" "${INNER}")
foreach(_order IN ITEMS "A" "B")
  unset(_wanted_size_${INNER})
  if(_order STREQUAL "A")
    set(_requested "${OUTER}" "${OTHER}")
    set(_explicit "${OUTER}=1024" "${OTHER}=16384")
  else()
    set(_requested "${OTHER}" "${OUTER}")
    set(_explicit "${OTHER}=16384" "${OUTER}=1024")
  endif()
  _isaac_ros2_msg_schema_wanted_sizes(
    DEFAULT 4096 REQUESTED ${_requested} EXPLICIT ${_explicit}
    CLOSURE "${_inner}" "${_outer}" "${_other}")
  expect_equal("shared nested size, order ${_order}" "${_wanted_size_${INNER}}" 16384)
  expect_equal("shared nested names the larger parent, order ${_order}"
               "${_wanted_from_${INNER}}" "${OTHER}")
endforeach()

# A message that is both listed and nested keeps its own size.
unset(_wanted_size_${INNER})
_isaac_ros2_msg_schema_wanted_sizes(
  DEFAULT 4096 REQUESTED "${OUTER}" "${INNER}" EXPLICIT "${OUTER}=8192" "${INNER}=2048"
  CLOSURE "${_inner}" "${_outer}")
expect_equal("a listed nested message keeps its size" "${_wanted_size_${INNER}}" 2048)
expect_equal("a listed nested message names no parent" "${_wanted_from_${INNER}}" "")

# A later call that meets a message at the same size reports nothing.
set_property(GLOBAL PROPERTY REPORTED "")
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" TRUE 4096 4096 listed)
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" FALSE 4096 4096 "nested in ${OUTER}")
expect_nothing_reported("the same size")

# A listed message at another size is an error, and says where the first size came from.
set_property(GLOBAL PROPERTY REPORTED "")
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" TRUE 1024 4096 listed)
expect_reported("listed against listed" "FATAL_ERROR: .*already has a maximum size of 4096 bytes \\(listed\\), not 1024\\.")
set_property(GLOBAL PROPERTY REPORTED "")
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" TRUE 1024 4096 "nested in ${OUTER}")
expect_reported("listed against nested"
                "FATAL_ERROR: .*already has a maximum size of 4096 bytes \\(nested in ${OUTER}\\), not 1024\\.")

# A message that is only nested keeps the earlier size and reports nothing, larger or smaller.
set_property(GLOBAL PROPERTY REPORTED "")
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" FALSE 1024 4096 listed)
expect_nothing_reported("the earlier size is larger")
_isaac_ros2_msg_schema_check_reuse(call "${INNER}" FALSE 4096 1024 "nested in ${OTHER}")
expect_nothing_reported("the earlier size is smaller")

_message(STATUS "ALL CHECKS RAN")
