# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)
include(isaac_add_ros2_msg_schema)
find_package(std_srvs REQUIRED)

# The pose crosses the bridge as a generated mirror of geometry_msgs/PoseStamped, so the graph sees
# exactly the fields ROS 2 carries and no hand-written schema or Converter is needed for it.
isaac_add_ros2_msg_schema(
  TARGET ros2_bridge_reference_msgs
  MSGS geometry_msgs/msg/PoseStamped
  DEFAULT_MAX_SERIALIZED_SIZE 4096
)

add_executable(ros2_bridge_reference main.cc)
target_include_directories(ros2_bridge_reference PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(ros2_bridge_reference
  PRIVATE
    ${std_srvs_TARGETS}
    holoscan::core
    holoscan::robotics::ros2
    ros2_bridge_reference_msgs
)

if(ISAAC_BUILD_TESTS)
  add_test(NAME test_ros2_bridge_reference
    COMMAND ros2_bridge_reference --duration-s=2
  )
  set_tests_properties(test_ros2_bridge_reference PROPERTIES
    LABELS "applications;cpp;integration"
    TIMEOUT 30
  )

  add_subdirectory(tests)
endif()
