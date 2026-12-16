# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Raw-packet I/O can be built independently of AF_XDP.
option(ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP "Build the AF_XDP transport" ON)
include(isaac_deps/ethernet_raw_packet)
get_filename_component(transport_source_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(ethernet_raw_packet SHARED raw_packet_qp.cc)
add_library(isaac::common::ethernet_transport::raw_packet ALIAS ethernet_raw_packet)
target_compile_features(ethernet_raw_packet PUBLIC cxx_std_20)
target_include_directories(ethernet_raw_packet PUBLIC "${transport_source_root}")
target_link_libraries(ethernet_raw_packet PUBLIC PkgConfig::IBVERBS)
install(TARGETS ethernet_raw_packet LIBRARY DESTINATION lib)

if(ISAAC_ETHERNET_TRANSPORT_BUILD_AF_XDP)
  find_package(Threads REQUIRED)
  include(isaac_deps/ethernet_af_xdp)
  add_library(ethernet_af_xdp SHARED af_xdp_socket.cc)
  add_library(isaac::common::ethernet_transport::af_xdp ALIAS ethernet_af_xdp)
  target_compile_features(ethernet_af_xdp PUBLIC cxx_std_20)
  target_include_directories(ethernet_af_xdp PUBLIC "${transport_source_root}")
  target_link_libraries(ethernet_af_xdp PUBLIC PkgConfig::LIBXDP
    PRIVATE Threads::Threads)
  install(TARGETS ethernet_af_xdp LIBRARY DESTINATION lib)
endif()
