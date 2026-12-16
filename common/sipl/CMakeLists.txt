# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)

add_library(sipl INTERFACE)
add_library(isaac::common::sipl ALIAS sipl)
target_include_directories(sipl INTERFACE ${PROJECT_SOURCE_DIR})
target_link_libraries(sipl INTERFACE holoscan::config holoscan::core holoscan::sensor_io)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
