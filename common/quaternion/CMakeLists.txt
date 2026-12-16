# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)
include(isaac_deps/flatbuffers)

add_library(quaternion INTERFACE)
add_library(isaac::common::quaternion ALIAS quaternion)
target_include_directories(quaternion INTERFACE ${PROJECT_SOURCE_DIR})
# The installed SDK schema target does not expose the FlatBuffers headers used by geometry.
target_link_libraries(quaternion INTERFACE
  flatbuffers::flatbuffers
  holoscan::schema
)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
