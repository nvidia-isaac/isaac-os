# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(robotics_pose_tree_example LANGUAGES CXX)

find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS pose_tree)

add_executable(robotics_pose_tree_example main.cc)
target_link_libraries(robotics_pose_tree_example PRIVATE holoscan::robotics::pose_tree)
