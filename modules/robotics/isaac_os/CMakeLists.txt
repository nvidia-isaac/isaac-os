# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Root source-build integration. Applications, operators, and common libraries
# select these targets through the existing COMMON dependencies and LIB_* options.
# The standalone module entry owns package defaults and install rules.
get_filename_component(_robotics_module_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# Root application builds can create targets before the module project() runs.
if(NOT DEFINED holoscan_robotics_VERSION OR NOT DEFINED holoscan_robotics_VERSION_MAJOR)
  include("${_robotics_module_dir}/cmake/robotics_version.cmake")
  set(holoscan_robotics_VERSION "${HOLOSCAN_ROBOTICS_VERSION}")
  set(holoscan_robotics_VERSION_MAJOR "${HOLOSCAN_ROBOTICS_VERSION_MAJOR}")
endif()

# Register dependents before their prerequisites: add_isaac_common() enables
# dependency LIB_* options when it processes the selected dependent.
# Round-trip tests record their own input. Production replay does not depend on the logger.
set(_mcap_replayer_dependencies geometry_cpu_messages image_schema)
if(ISAAC_BUILD_TESTS)
  list(APPEND _mcap_replayer_dependencies mcap_logger)
endif()
add_isaac_common(mcap_replayer
  SOURCE_DIR "${_robotics_module_dir}/src/recording/mcap_replayer"
  DEPENDS ${_mcap_replayer_dependencies})
# Read the CUDA choice before the canonical ROS 2 target file. An explicit ON or
# OFF wins. Otherwise a root build turns the feature on when both packages exist.
option(LIB_ros2_bridge "Build the ros2_bridge common library" ${BUILD_ALL})
if(LIB_ros2_bridge AND NOT DEFINED HOLOSCAN_ROBOTICS_ROS2_CUDA)
  find_package(CUDAToolkit QUIET)
  find_package(cuda_buffer QUIET)
  set(_robotics_ros2_cuda_default OFF)
  if(CUDAToolkit_FOUND AND cuda_buffer_FOUND)
    set(_robotics_ros2_cuda_default ON)
  endif()
  option(HOLOSCAN_ROBOTICS_ROS2_CUDA "Enable ROS 2 CUDA buffer support"
    "${_robotics_ros2_cuda_default}")
endif()
add_isaac_common(ros2_bridge
  SOURCE_DIR "${_robotics_module_dir}/src/ros2"
  DEPENDS camera_info_cpu_messages geometry_cpu_messages image_schema joint_cpu_messages math_cpu_messages)
add_isaac_common(mcap_logger
  SOURCE_DIR "${_robotics_module_dir}/src/recording/mcap_logger"
  DEPENDS image_schema joint_cpu_messages)
# Each recording component selects only the codec implementation it uses.
if(ISAAC_ENABLE_NV_VIDEO_SDK)
  if(LIB_mcap_replayer OR (ISAAC_BUILD_TESTS AND LIB_mcap_logger))
    add_subdirectory("${_robotics_module_dir}/src/recording/nv_video_decoder" nv_video_decoder)
  endif()
  if(LIB_mcap_logger)
    add_subdirectory("${_robotics_module_dir}/src/recording/nv_video_encoder" nv_video_encoder)
  endif()
endif()
add_isaac_common(image_schema SOURCE_DIR "${_robotics_module_dir}/src/schemas/image")
add_isaac_common(joint_cpu_messages SOURCE_DIR "${_robotics_module_dir}/schemas/joint")
add_isaac_common(geometry_cpu_messages
  SOURCE_DIR "${_robotics_module_dir}/schemas/geometry"
  DEPENDS math_cpu_messages)
add_isaac_common(camera_info_cpu_messages
  SOURCE_DIR "${_robotics_module_dir}/schemas/camera_info"
  DEPENDS math_cpu_messages)
add_isaac_common(math_cpu_messages SOURCE_DIR "${_robotics_module_dir}/schemas/math")
add_isaac_common(pose_tree SOURCE_DIR "${_robotics_module_dir}/src/pose_tree")
unset(_robotics_module_dir)
unset(_robotics_ros2_cuda_default)
unset(_mcap_replayer_dependencies)
