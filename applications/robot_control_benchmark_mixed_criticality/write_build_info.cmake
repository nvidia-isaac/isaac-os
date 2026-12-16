# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Called at build time so rebuilding after a checkout refreshes the embedded identity.
find_program(git_executable git)
set(revision unknown)
set(source_state unknown)
if(git_executable AND EXISTS "${source_root}/.git")
  execute_process(
    COMMAND "${git_executable}" rev-parse --verify HEAD
    WORKING_DIRECTORY "${source_root}"
    RESULT_VARIABLE git_result
    OUTPUT_VARIABLE head
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(git_result STREQUAL "0" AND head MATCHES "^[0-9a-f]+$")
    set(revision "${head}")
    execute_process(
      COMMAND "${git_executable}" status --porcelain
      WORKING_DIRECTORY "${source_root}"
      RESULT_VARIABLE git_result
      OUTPUT_VARIABLE changes
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(git_result STREQUAL "0")
      if(changes STREQUAL "")
        set(source_state clean)
      else()
        set(source_state dirty)
      endif()
    endif()
  endif()
endif()

file(CONFIGURE OUTPUT "${output}" CONTENT [=[
#pragma once
inline constexpr char mixed_benchmark_build_info[] = R"metadata(revision=@revision@
source_state=@source_state@
build_config=@config@
cxx=@compiler@
cuda=@cuda@
cuda_architectures=@architectures@
)metadata";
]=] @ONLY)
