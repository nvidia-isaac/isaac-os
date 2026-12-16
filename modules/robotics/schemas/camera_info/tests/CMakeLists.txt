# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

add_executable(test_camera_info_cpu_message_defaults test_camera_info_cpu_message_defaults.cc)
# Test-only NaN initialization makes missing Eigen defaults deterministic without reading
# uninitialized storage. Production and transport targets keep Eigen's normal configuration.
target_compile_definitions(test_camera_info_cpu_message_defaults
  PRIVATE EIGEN_INITIALIZE_MATRICES_BY_NAN
)
target_link_libraries(test_camera_info_cpu_message_defaults
  PRIVATE
    GTest::gtest_main
    flatbuffers::flatbuffers
    holoscan::robotics::schemas::camera_info
)

add_test(NAME test_camera_info_cpu_message_defaults COMMAND test_camera_info_cpu_message_defaults)
set_tests_properties(test_camera_info_cpu_message_defaults PROPERTIES
  LABELS "cpp;common"
  TIMEOUT 30
)

add_executable(test_camera_info_cpu_messages test_camera_info_cpu_messages.cc)
target_link_libraries(test_camera_info_cpu_messages
  PRIVATE
    GTest::gtest_main
    holoscan::robotics::schemas::camera_info
)

add_test(NAME test_camera_info_cpu_messages COMMAND test_camera_info_cpu_messages)
set_tests_properties(test_camera_info_cpu_messages PROPERTIES
  LABELS "cpp;common"
  TIMEOUT 30
)
