# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Read the module version in each caller's scope. Root builds can create component
# targets before the module project, and their PROJECT_VERSION belongs to Isaac OS.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/../metadata.json")
file(READ "${CMAKE_CURRENT_LIST_DIR}/../metadata.json" _robotics_metadata)
string(JSON HOLOSCAN_ROBOTICS_VERSION GET "${_robotics_metadata}" module version)
string(REGEX MATCH "^[0-9]+" HOLOSCAN_ROBOTICS_VERSION_MAJOR "${HOLOSCAN_ROBOTICS_VERSION}")
unset(_robotics_metadata)
