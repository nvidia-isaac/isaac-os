# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(isaac_deps/holoscan)
include(isaac_deps/wuji-sdk)

# Hands session over an abstract SDK, so it can be tested without hands or the Wuji SDK.
add_library(wuji_hands_session SHARED
  wuji_hands_session.cc
)
add_library(isaac::operators::wuji_hands::session ALIAS wuji_hands_session)
target_include_directories(wuji_hands_session PUBLIC ${PROJECT_SOURCE_DIR})

# Initializing the Wuji SDK starts its threads, so applications construct the adapter only after
# blocking their shutdown signals.
add_library(wuji_hands_sdk_adapter SHARED
  wuji_hands_sdk_adapter.cc
)
add_library(isaac::operators::wuji_hands::sdk_adapter ALIAS wuji_hands_sdk_adapter)
target_include_directories(wuji_hands_sdk_adapter PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(wuji_hands_sdk_adapter
  PRIVATE
    isaac::wuji_sdk
)

add_library(wuji_hands_params INTERFACE)
add_library(isaac::operators::wuji_hands::params ALIAS wuji_hands_params)
target_include_directories(wuji_hands_params INTERFACE ${PROJECT_SOURCE_DIR})
target_link_libraries(wuji_hands_params
  INTERFACE
    holoscan::core
    isaac::operators::wuji_hands::session
)

add_library(wuji_hands_command_publisher_op SHARED
  wuji_hands_command_publisher.cc
)
add_library(isaac::operators::wuji_hands::command_publisher ALIAS wuji_hands_command_publisher_op)
target_include_directories(wuji_hands_command_publisher_op PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(wuji_hands_command_publisher_op
  PUBLIC
    holoscan::core
    holoscan::robotics::schemas::joint
    isaac::operators::wuji_hands::session
)

add_library(wuji_hands_state_subscriber_op SHARED
  wuji_hands_state_subscriber.cc
)
add_library(isaac::operators::wuji_hands::state_subscriber ALIAS wuji_hands_state_subscriber_op)
target_include_directories(wuji_hands_state_subscriber_op PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(wuji_hands_state_subscriber_op
  PUBLIC
    holoscan::core
    holoscan::robotics::schemas::joint
    isaac::operators::wuji_hands::session
)

if(ISAAC_BUILD_TESTS)
  add_subdirectory(tests)
endif()
