# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

add_executable(test_fsync test_fsync_process.cc)
target_link_libraries(test_fsync PRIVATE GTest::gtest_main isaac::common::fsync)
add_test(NAME test_fsync COMMAND test_fsync)
set_tests_properties(test_fsync PROPERTIES LABELS "cpp;common" TIMEOUT 30)
