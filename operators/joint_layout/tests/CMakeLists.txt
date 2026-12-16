# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_joint_layout
  test_hand_freshness.cc
  test_joint_command_combiner_op.cc
  test_joint_layout_diagnostics.cc
  test_joint_layout_ops.cc
)

include(isaac_deps/gtest)
target_link_libraries(test_joint_layout
  PRIVATE
    GTest::gtest_main
    isaac::operators::joint_layout
)

add_test(
  NAME test_joint_layout
  COMMAND test_joint_layout
)
set_tests_properties(test_joint_layout PROPERTIES
  LABELS "cpp;operators"
  TIMEOUT 60
)
