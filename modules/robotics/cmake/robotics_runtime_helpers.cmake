# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# Link a private shared runtime that the module installs beside its public libraries.
# CMake exports named private shared targets as IMPORTED_LINK_DEPENDENT_LIBRARIES,
# even inside BUILD_INTERFACE. Link the file to keep the support target out of the
# package API, and retain its transitive compile usage through COMPILE_ONLY.
# The caller must install the runtime and its dependencies with a relocatable RPATH.
function(robotics_link_private_runtime target dependency)
  target_link_libraries(${target} PRIVATE
    "$<BUILD_INTERFACE:$<COMPILE_ONLY:${dependency}>>"
    "$<BUILD_INTERFACE:$<TARGET_FILE:${dependency}>>"
  )
  # TARGET_FILE in target_link_libraries does not establish target build ordering.
  add_dependencies(${target} ${dependency})
endfunction()
