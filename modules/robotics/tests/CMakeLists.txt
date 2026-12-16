# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT ISAAC_BUILD_TESTS)
  return()
endif()

get_filename_component(_robotics_test_repo_source_dir
  "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

# Unit suites are registered by their component definitions. This test consumes
# the actual installed package from a separate project after moving its prefix.
configure_file(
  installed_package.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/installed_package.cmake"
  @ONLY
)
add_test(NAME robotics_installed_package
  COMMAND "${CMAKE_COMMAND}"
    "-DROBOTICS_TEST_CONFIG=$<CONFIG>"
    -P "${CMAKE_CURRENT_BINARY_DIR}/installed_package.cmake"
)
set_tests_properties(robotics_installed_package PROPERTIES
  LABELS "cpp;robotics;installed_consumer"
  RUN_SERIAL TRUE
  TIMEOUT 900
)
