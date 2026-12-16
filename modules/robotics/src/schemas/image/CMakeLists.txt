# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET image_schema)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/robotics_schema_helpers.cmake")

add_library(image_schema SHARED image_schema.cc)
target_link_libraries(image_schema
  PUBLIC
    holoscan::core
    holoscan::sensor_io
  PRIVATE
    fmt::fmt
)
robotics_configure_schema(image_schema image PUBLIC)
robotics_export_symbols(image_schema image_schema)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
