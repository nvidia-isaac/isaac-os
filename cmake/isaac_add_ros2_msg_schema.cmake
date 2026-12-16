# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# Works out the size each message of one call asks for. A listed message asks for its own size from
# EXPLICIT (entries like "<pkg>/msg/<Name>=<bytes>") or for DEFAULT. A message that is only nested
# asks for the largest size of the messages that nest it, so it is never tighter than they are.
# CLOSURE is the output of ros2_msg_codegen.py, dependencies first. Sets these in the caller's
# scope, for each message in the closure:
#   _wanted_size_<message>  the size it asks for
#   _wanted_from_<message>  the message that set it, empty for a listed message
function(_isaac_ros2_msg_schema_wanted_sizes)
  cmake_parse_arguments(ARG "" "DEFAULT" "REQUESTED;EXPLICIT;CLOSURE" ${ARGN})
  set(_entries ${ARG_CLOSURE})
  list(REVERSE _entries)  # a message comes after the messages it nests, so this is parents first
  foreach(_entry IN LISTS _entries)
    string(REPLACE "\t" ";" _entry "${_entry}")
    list(GET _entry 0 _full)
    list(LENGTH _entry _fields)
    set(_nested)
    if(_fields GREATER 3)
      list(GET _entry 3 _nested)
      string(REPLACE "," ";" _nested "${_nested}")
    endif()

    if(_full IN_LIST ARG_REQUESTED)
      set(_size "${ARG_DEFAULT}")
      foreach(_pair IN LISTS ARG_EXPLICIT)
        string(REPLACE "=" ";" _pair "${_pair}")
        list(GET _pair 0 _pair_name)
        if(_pair_name STREQUAL _full)
          list(GET _pair 1 _size)
        endif()
      endforeach()
      set("_wanted_size_${_full}" "${_size}")
      set("_wanted_from_${_full}" "")
      set("_wanted_size_${_full}" "${_size}" PARENT_SCOPE)
      set("_wanted_from_${_full}" "" PARENT_SCOPE)
    endif()

    foreach(_dep IN LISTS _nested)
      if(_dep IN_LIST ARG_REQUESTED)
        continue()
      endif()
      if(NOT DEFINED "_wanted_size_${_dep}"
         OR "${_wanted_size_${_dep}}" LESS "${_wanted_size_${_full}}")
        set("_wanted_size_${_dep}" "${_wanted_size_${_full}}")
        set("_wanted_from_${_dep}" "${_full}")
        set("_wanted_size_${_dep}" "${_wanted_size_${_full}}" PARENT_SCOPE)
        set("_wanted_from_${_dep}" "${_full}" PARENT_SCOPE)
      endif()
    endforeach()
  endforeach()
endfunction()

# Reports a call that lists a message an earlier call already generated at another size. The
# generated target cannot change, so the earlier size stays and the call is an error. A call that
# only nests the message keeps the earlier size without a report. RECORDED_FROM is "listed" or
# "nested in <message>".
function(_isaac_ros2_msg_schema_check_reuse TARGET FULL LISTED WANTED RECORDED RECORDED_FROM)
  if(LISTED AND NOT RECORDED EQUAL WANTED)
    message(FATAL_ERROR
      "isaac_add_ros2_msg_schema(${TARGET}): ${FULL} already has a maximum size of "
      "${RECORDED} bytes (${RECORDED_FROM}), not ${WANTED}. Use the same size, or make the call "
      "that needs it first.")
  endif()
endfunction()

# Generates a FlatBuffers mirror of ROS 2 messages, plus the converter that lets Ros2Bridge carry
# them with exact field parity and no hand-written Converter.
#
#   isaac_add_ros2_msg_schema(
#     TARGET <name>
#     MSGS <pkg>/msg/<Name>[=<bytes>] ...
#     DEFAULT_MAX_SERIALIZED_SIZE <bytes>
#   )
#
# Link <name> into the consumer and include the converter header of each message used, for example
# "ros2_sensor_msgs_battery_state_converter.h". The size bounds one serialized message, as
# MAX_SERIALIZED_SIZE does for holoscan_add_flatbuffer_schema: DEFAULT_MAX_SERIALIZED_SIZE for every
# message listed in MSGS, and =<bytes> for a message of its own. A message that is only nested in
# another takes the size of the message that nests it, or the largest of them. The first call that
# generates a message fixes its size, so a later call that lists it with another size is an error.
# A later call that only nests it keeps the first size.
#
# Messages are found through AMENT_PREFIX_PATH and the CMAKE_PREFIX_PATH entries, so a ROS 2
# environment must be sourced, and are generated at configure time. The README of
# modules/robotics/src/ros2 ("Generated converters") describes the mirror, the converter lookup
# and what is not supported.
function(isaac_add_ros2_msg_schema)
  cmake_parse_arguments(ARG "" "TARGET;DEFAULT_MAX_SERIALIZED_SIZE"
                        "MSGS" ${ARGN})
  if(ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "isaac_add_ros2_msg_schema received unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT ARG_TARGET OR NOT ARG_MSGS OR NOT ARG_DEFAULT_MAX_SERIALIZED_SIZE)
    message(FATAL_ERROR
      "isaac_add_ros2_msg_schema requires TARGET, MSGS and DEFAULT_MAX_SERIALIZED_SIZE")
  endif()

  include(isaac_deps/holoscan)
  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)

  set(_codegen "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../modules/robotics/src/ros2/tools/ros2_msg_codegen.py")
  set(_out_dir "${PROJECT_BINARY_DIR}/generated/ros2_msg_schemas")

  # A message is <pkg>/msg/<Name>, optionally followed by =<bytes> for a size of its own.
  set(_requested)
  set(_explicit)
  foreach(_msg IN LISTS ARG_MSGS)
    if(NOT _msg MATCHES "^([^/=]+/msg/[^/=]+)(=([1-9][0-9]*))?$")
      message(FATAL_ERROR
        "isaac_add_ros2_msg_schema: '${_msg}' is not <pkg>/msg/<Name> or <pkg>/msg/<Name>=<bytes>")
    endif()
    set(_name "${CMAKE_MATCH_1}")
    if(_name IN_LIST _requested)
      message(FATAL_ERROR "isaac_add_ros2_msg_schema: ${_name} is listed twice")
    endif()
    list(APPEND _requested "${_name}")
    if(CMAKE_MATCH_3)
      list(APPEND _explicit "${_name}=${CMAKE_MATCH_3}")
    endif()
  endforeach()
  set(_codegen_args --out-dir "${_out_dir}")
  foreach(_msg IN LISTS _requested)
    list(APPEND _codegen_args --msg "${_msg}")
  endforeach()
  foreach(_prefix IN LISTS CMAKE_PREFIX_PATH)
    list(APPEND _codegen_args --search-path "${_prefix}")
  endforeach()

  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${_codegen}" ${_codegen_args}
    OUTPUT_VARIABLE _closure
    ERROR_VARIABLE _codegen_error
    RESULT_VARIABLE _codegen_result
  )
  if(NOT _codegen_result EQUAL 0)
    message(FATAL_ERROR "isaac_add_ros2_msg_schema(${ARG_TARGET}) failed:\n${_codegen_error}")
  endif()
  string(REGEX REPLACE "\n$" "" _closure "${_closure}")
  string(REPLACE "\n" ";" _closure "${_closure}")

  _isaac_ros2_msg_schema_wanted_sizes(
    DEFAULT "${ARG_DEFAULT_MAX_SERIALIZED_SIZE}"
    REQUESTED ${_requested}
    EXPLICIT ${_explicit}
    CLOSURE ${_closure})

  # One line per message: its name, its file stem, the .msg it was read from and the messages it
  # nests. The size rules use the nested-messages field. Collect the include directories of every
  # message in the closure: a schema includes the schemas it nests, and a converter header the
  # converter headers of the messages it nests.
  set(_message_dirs)
  set(_inputs "${_codegen}")
  foreach(_entry IN LISTS _closure)
    string(REPLACE "\t" ";" _entry "${_entry}")
    list(GET _entry 0 _full)
    list(GET _entry 1 _stem)
    list(GET _entry 2 _source)
    list(APPEND _message_dirs "${_out_dir}/${_stem}")
    list(APPEND _inputs "${_source}")
  endforeach()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inputs})

  set(_generated_targets)
  set(_packages)
  foreach(_entry IN LISTS _closure)
    string(REPLACE "\t" ";" _entry "${_entry}")
    list(GET _entry 0 _full)
    list(GET _entry 1 _stem)
    string(REGEX REPLACE "/.*" "" _package "${_full}")
    list(APPEND _packages "${_package}")

    # Two different messages that would share a file stem, in one call or in two, are an error.
    get_property(_owner GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_OWNER_${_stem}")
    if(_owner AND NOT _owner STREQUAL _full)
      message(FATAL_ERROR
        "isaac_add_ros2_msg_schema(${ARG_TARGET}): ${_owner} and ${_full} would both generate "
        "files named ${_stem}")
    endif()

    set(_max_size "${_wanted_size_${_full}}")
    set(_listed FALSE)
    if(_full IN_LIST _requested)
      set(_listed TRUE)
      set(_origin "listed")
    else()
      set(_origin "nested in ${_wanted_from_${_full}}")
    endif()
    set(_generated_target "ros2_msg_schema_${_stem}")
    list(APPEND _generated_targets "${_generated_target}")
    if(TARGET "${_generated_target}")
      get_property(_first_size GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_SIZE_${_stem}")
      get_property(_first_origin GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_ORIGIN_${_stem}")
      _isaac_ros2_msg_schema_check_reuse("${ARG_TARGET}" "${_full}" "${_listed}" "${_max_size}"
                                         "${_first_size}" "${_first_origin}")
      continue()
    endif()
    set_property(GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_SIZE_${_stem}" "${_max_size}")
    set_property(GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_ORIGIN_${_stem}" "${_origin}")
    set_property(GLOBAL PROPERTY "ISAAC_ROS2_MSG_SCHEMA_OWNER_${_stem}" "${_full}")

    # holoscan_add_flatbuffer_schema takes its schema paths relative to the directory it is called
    # from, so each message is generated from a directory of its own.
    set(_message_dir "${_out_dir}/${_stem}")
    set(_include_dirs)
    foreach(_dir IN LISTS _message_dirs)
      string(APPEND _include_dirs " \"${_dir}\"")
    endforeach()
    file(CONFIGURE OUTPUT "${_message_dir}/CMakeLists.txt" @ONLY CONTENT [=[
# Generated by isaac_add_ros2_msg_schema. Do not edit.
holoscan_add_flatbuffer_schema(
  TARGET @_generated_target@
  SCHEMAS @_stem@.fbs
  INCLUDE_DIRS@_include_dirs@
  OUTPUT_DIR "@_message_dir@"
  BFBS_EMBED
  TRAITS_HEADER @_stem@_schema_traits.h
  MAX_SERIALIZED_SIZE @_max_size@
)
]=])
    add_subdirectory("${_message_dir}" "${PROJECT_BINARY_DIR}/ros2_msg_schemas/${_stem}")
  endforeach()
  list(REMOVE_DUPLICATES _packages)

  add_library("${ARG_TARGET}" INTERFACE)
  add_dependencies("${ARG_TARGET}" ${_generated_targets})
  # Treat generated FlatBuffers headers as system headers so CUDA diagnostics such as unused
  # generated _va variables do not leak into consumers.
  target_include_directories("${ARG_TARGET}" SYSTEM INTERFACE ${_message_dirs})
  target_link_libraries("${ARG_TARGET}" INTERFACE
    holoscan::core
    holoscan::robotics::ros2
    holoscan::schema
  )
  # Each ROS message package lists its generated targets in <package>_TARGETS.
  foreach(_package IN LISTS _packages)
    find_package(${_package} REQUIRED)
    target_link_libraries("${ARG_TARGET}" INTERFACE ${${_package}_TARGETS})
  endforeach()
endfunction()
