# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(joint_layout_op SHARED joint_layout_ops.cc)
add_library(isaac::operators::joint_layout ALIAS joint_layout_op)

include(isaac_deps/holoscan)
target_include_directories(joint_layout_op PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(joint_layout_op
  PUBLIC
    holoscan::core
    holoscan::robotics::schemas::joint
  PRIVATE
    holoscan::sensor_io
)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
