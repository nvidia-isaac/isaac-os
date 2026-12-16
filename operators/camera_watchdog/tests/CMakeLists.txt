# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

add_executable(test_camera_watchdog test_camera_watchdog.cc)
target_link_libraries(test_camera_watchdog PRIVATE GTest::gtest_main holoscan::core isaac::operators::camera_watchdog)

add_test(NAME test_camera_watchdog COMMAND test_camera_watchdog)
set_tests_properties(test_camera_watchdog PROPERTIES LABELS "camera;cpp;operators" TIMEOUT 30)
