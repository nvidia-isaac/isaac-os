# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

# These tests never load the vendor SDK library. Graph/session tests use simulated hands,
# and frame decoding needs only the SDK header.
add_executable(test_wuji_frame_decoding test_wuji_frame_decoding.cc)
target_include_directories(test_wuji_frame_decoding PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_wuji_frame_decoding
  PRIVATE
    GTest::gtest_main
    isaac::wuji_sdk_headers
)

# Exercises the real graph boundary against native current feedback, without vendor SDK I/O.
add_executable(test_wuji_hands_operators test_wuji_hands_operators.cc)
target_include_directories(test_wuji_hands_operators PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_wuji_hands_operators
  PRIVATE
    GTest::gtest_main
    holoscan::core
    isaac::operators::wuji_hands::state_subscriber
)

add_executable(test_wuji_hands_session test_wuji_hands_session.cc)
target_include_directories(test_wuji_hands_session PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_wuji_hands_session
  PRIVATE
    GTest::gtest_main
    isaac::operators::wuji_hands::session
)

add_executable(test_wuji_hands_params test_wuji_hands_params.cc)
target_link_libraries(test_wuji_hands_params
  PRIVATE
    GTest::gtest_main
    isaac::operators::wuji_hands::params
)

add_test(NAME test_wuji_frame_decoding COMMAND test_wuji_frame_decoding)
add_test(NAME test_wuji_hands_operators COMMAND test_wuji_hands_operators)
add_test(NAME test_wuji_hands_params COMMAND test_wuji_hands_params)
add_test(NAME test_wuji_hands_session COMMAND test_wuji_hands_session)
set_tests_properties(test_wuji_frame_decoding test_wuji_hands_operators test_wuji_hands_params test_wuji_hands_session PROPERTIES
  LABELS "cpp;operators"
  TIMEOUT 30
)
