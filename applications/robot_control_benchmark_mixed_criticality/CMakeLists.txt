# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds the networked controller, external observer and optional packet checks.
# Also supports a standalone observer build without CUDA or Holoscan.

# A Linux observer can build this directory without CUDA or Holoscan.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(robot_control_benchmark_mixed_criticality_observer LANGUAGES CXX)
  option(MIXED_CRITICALITY_OBSERVER_ONLY "Build only the external observer" ON)
  if(NOT MIXED_CRITICALITY_OBSERVER_ONLY)
    message(FATAL_ERROR "Use the Isaac OS root build for the controller.")
  endif()
  get_filename_component(benchmark_source_root "${PROJECT_SOURCE_DIR}/../.." ABSOLUTE)
  list(APPEND CMAKE_MODULE_PATH "${benchmark_source_root}/cmake")
  find_package(CLI11 CONFIG REQUIRED)
  option(ISAAC_BUILD_TESTS "Build basic checks" OFF)
  set(ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP OFF)
  add_subdirectory("${benchmark_source_root}/common/ethernet_transport"
                   "${CMAKE_CURRENT_BINARY_DIR}/ethernet_transport")
else()
  set(benchmark_source_root "${PROJECT_SOURCE_DIR}")
  include(isaac_deps/cli11)
  include(isaac_deps/cuda)
  include(isaac_deps/holoscan)
endif()
add_executable(robot_control_benchmark_mixed_criticality_observer observer_app.cc)
target_compile_features(robot_control_benchmark_mixed_criticality_observer PRIVATE cxx_std_20)
target_include_directories(robot_control_benchmark_mixed_criticality_observer PRIVATE ${benchmark_source_root})
target_link_libraries(robot_control_benchmark_mixed_criticality_observer PRIVATE
  CLI11::CLI11 isaac::common::ethernet_transport::raw_packet pthread)
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(DEFINED ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP AND NOT ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP)
    message(FATAL_ERROR "The controller requires ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP=ON.")
  endif()
  add_executable(robot_control_benchmark_mixed_criticality_controller
    ${PROJECT_SOURCE_DIR}/common/robot_control_benchmark/gpu_motion_ik.cu
    ${PROJECT_SOURCE_DIR}/common/robot_control_benchmark/motion_backend.cc
    controller_app.cc
    controller_ops.cc
    controller_report.cc
    controller_transport.cc
    gpu_contention_op.cc
  )
  target_compile_features(robot_control_benchmark_mixed_criticality_controller PRIVATE cuda_std_20 cxx_std_20)
  target_include_directories(robot_control_benchmark_mixed_criticality_controller PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(robot_control_benchmark_mixed_criticality_controller PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2>)
  target_link_libraries(robot_control_benchmark_mixed_criticality_controller PRIVATE
    CLI11::CLI11 CUDA::cublas CUDA::cuda_driver CUDA::cudart holoscan::core
    iceoryx2-c::shared-lib isaac::common::ethernet_transport::af_xdp pthread)
endif()
option(MIXED_CRITICALITY_INSTALL_RUNTIME "Bundle the controller SDK runtime from the build image" OFF)
set(MIXED_CRITICALITY_RUNTIME_IMAGE "" CACHE STRING "Immutable producer image ID for the runtime bundle")
if(MIXED_CRITICALITY_INSTALL_RUNTIME)
  if(NOT TARGET robot_control_benchmark_mixed_criticality_controller)
    message(FATAL_ERROR "Runtime packaging requires the controller. Use the Isaac OS root build.")
  endif()
  string(LENGTH "${MIXED_CRITICALITY_RUNTIME_IMAGE}" runtime_image_length)
  if(NOT MIXED_CRITICALITY_RUNTIME_IMAGE MATCHES "^sha256:[0-9a-f]+$" OR
     NOT runtime_image_length EQUAL 71)
    message(FATAL_ERROR "Set MIXED_CRITICALITY_RUNTIME_IMAGE to the producer image's sha256 ID.")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(MIXED_CRITICALITY_PATCHELF patchelf REQUIRED)
endif()

# Embed the build revision in each binary. The header is refreshed on build, and
# CMake leaves its timestamp alone when no metadata changed.
set(build_info_dir "${CMAKE_CURRENT_BINARY_DIR}/build-info/$<CONFIG>")
set(build_info_header "${build_info_dir}/mixed_benchmark_build_info.hpp")
add_custom_target(mixed_benchmark_build_info
  BYPRODUCTS "${build_info_header}"
  COMMAND "${CMAKE_COMMAND}" "-Dsource_root=${benchmark_source_root}"
          "-Doutput=${build_info_header}" "-Dconfig=$<CONFIG>"
          "-Dcompiler=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
          "-Dcuda=${CMAKE_CUDA_COMPILER_VERSION}" "-Darchitectures=${CMAKE_CUDA_ARCHITECTURES}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/write_build_info.cmake"
  VERBATIM
)
foreach(endpoint observer controller)
  set(endpoint_target "robot_control_benchmark_mixed_criticality_${endpoint}")
  if(TARGET "${endpoint_target}")
    add_dependencies("${endpoint_target}" mixed_benchmark_build_info)
    target_include_directories("${endpoint_target}" PRIVATE "${build_info_dir}")
  endif()
endforeach()

if(ISAAC_BUILD_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(robot_control_benchmark_mixed_criticality_wire_test tests/wire_test.cc)
  target_compile_features(robot_control_benchmark_mixed_criticality_wire_test PRIVATE cxx_std_20)
  target_include_directories(robot_control_benchmark_mixed_criticality_wire_test PRIVATE ${benchmark_source_root})
  target_link_libraries(robot_control_benchmark_mixed_criticality_wire_test PRIVATE CLI11::CLI11)
  target_compile_options(robot_control_benchmark_mixed_criticality_wire_test PRIVATE -UNDEBUG)
  add_test(NAME robot_control_benchmark_mixed_criticality_python
    COMMAND "${Python3_EXECUTABLE}" -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  set_tests_properties(robot_control_benchmark_mixed_criticality_python
    PROPERTIES LABELS "applications;python" TIMEOUT 30)
  add_test(NAME robot_control_benchmark_mixed_criticality_wire COMMAND robot_control_benchmark_mixed_criticality_wire_test)
endif()

set_target_properties(robot_control_benchmark_mixed_criticality_observer PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS robot_control_benchmark_mixed_criticality_observer RUNTIME DESTINATION bin)
if(TARGET robot_control_benchmark_mixed_criticality_controller)
  set_target_properties(robot_control_benchmark_mixed_criticality_controller PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS robot_control_benchmark_mixed_criticality_controller RUNTIME DESTINATION bin)
endif()

if(MIXED_CRITICALITY_INSTALL_RUNTIME)
  configure_file(install_runtime.cmake.in install_runtime.configured.cmake @ONLY)
  file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/install_runtime-$<CONFIG>.cmake"
    INPUT "${CMAKE_CURRENT_BINARY_DIR}/install_runtime.configured.cmake")
  # Package after common/ installs the transport libraries. Freeze this directory's path.
  cmake_language(EVAL CODE "
    cmake_language(DEFER DIRECTORY [[${PROJECT_SOURCE_DIR}]] CALL install
      SCRIPT [[${CMAKE_CURRENT_BINARY_DIR}/install_runtime-$<CONFIG>.cmake]])")
  install(FILES "${PROJECT_SOURCE_DIR}/LICENSE.txt" "${PROJECT_SOURCE_DIR}/NOTICE.txt"
    DESTINATION share/mixed-criticality/licenses)
endif()
