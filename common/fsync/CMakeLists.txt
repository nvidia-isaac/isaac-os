# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)
add_library(fsync SHARED fsync_process.cc)
add_library(isaac::common::fsync ALIAS fsync)
target_include_directories(fsync PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(fsync PRIVATE Threads::Threads)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
