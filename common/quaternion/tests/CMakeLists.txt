# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

add_executable(test_quaternion_conversion test_quaternion_conversion.cc)
target_link_libraries(test_quaternion_conversion
  PRIVATE
    GTest::gtest_main
    isaac::common::quaternion
)

add_test(NAME test_quaternion_conversion COMMAND test_quaternion_conversion)
set_tests_properties(test_quaternion_conversion PROPERTIES
  LABELS "common;cpp"
  TIMEOUT 30
)
