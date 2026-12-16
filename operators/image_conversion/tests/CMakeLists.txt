# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/gtest)

# The CUDA kernel tests do not depend on Holoscan or NPP.
add_executable(test_yuv_to_rgb test_yuv_to_rgb.cc)
target_link_libraries(test_yuv_to_rgb PRIVATE
  GTest::gtest_main
  isaac::operators::image_conversion::yuv_to_rgb_kernel
)
add_test(NAME test_yuv_to_rgb COMMAND test_yuv_to_rgb)
set_tests_properties(test_yuv_to_rgb PROPERTIES LABELS "cpp;operators" TIMEOUT 60)

add_executable(test_nv12_layout test_nv12_layout.cc)
target_include_directories(test_nv12_layout PRIVATE ${PROJECT_SOURCE_DIR})

add_test(NAME test_nv12_layout COMMAND test_nv12_layout)
set_tests_properties(test_nv12_layout PROPERTIES
  LABELS "cpp;operators"
  TIMEOUT 30
)

add_executable(test_yuv_to_rgb_op test_yuv_to_rgb_op.cc)
target_link_libraries(test_yuv_to_rgb_op PRIVATE
  GTest::gtest_main
  isaac::operators::image_conversion::yuv_to_rgb
)
add_test(NAME test_yuv_to_rgb_op COMMAND test_yuv_to_rgb_op)
set_tests_properties(test_yuv_to_rgb_op PROPERTIES LABELS "cpp;operators" TIMEOUT 60)
