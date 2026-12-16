# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

add_executable(test_sipl_camera test_camera_config.cc test_camera_startup.cc)
target_link_libraries(test_sipl_camera PRIVATE GTest::gtest_main isaac::common::fsync isaac::common::sipl)
add_test(NAME test_sipl_camera COMMAND test_sipl_camera)
set_tests_properties(test_sipl_camera PROPERTIES LABELS "cpp;common" TIMEOUT 60)
