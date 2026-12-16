# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)

# Reserves GPU SMs for a control partition through a CUDA Green Context.
add_library(green_context SHARED green_context.cc)
add_library(isaac::common::green_context ALIAS green_context)
target_include_directories(green_context PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(green_context PRIVATE holoscan::config holoscan::core)
