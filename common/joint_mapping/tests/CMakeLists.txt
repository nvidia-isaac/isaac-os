# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)
add_executable(test_joint_mapping test_joint_mapping.cc)
target_link_libraries(test_joint_mapping PRIVATE GTest::gtest_main isaac::common::joint_mapping)
add_test(NAME test_joint_mapping COMMAND test_joint_mapping)
set_tests_properties(test_joint_mapping PROPERTIES LABELS "common;cpp" TIMEOUT 30)
