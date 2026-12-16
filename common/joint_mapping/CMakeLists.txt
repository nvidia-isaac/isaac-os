# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)

add_library(joint_mapping SHARED joint_mapping.cc)
add_library(isaac::common::joint_mapping ALIAS joint_mapping)
target_include_directories(joint_mapping PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(joint_mapping PUBLIC holoscan::core)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
