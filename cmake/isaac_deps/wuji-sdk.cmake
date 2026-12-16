# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Wuji SDK dependency setup.
#
# Downloads the pinned C SDK release for the target architecture: one self-contained library and
# its header. The library starts no threads when it loads; wuji_init() starts them, so callers
# initialize the SDK only after blocking their shutdown signals. The SDK keeps logs and
# telemetry under $HOME/.wuji.

include(isaac_set)

# Remove the former version override from existing build caches.
unset(ISAAC_WUJI_SDK_VERSION CACHE)
set(ISAAC_WUJI_SDK_VERSION "2026.8.17")

if(TARGET isaac::wuji_sdk)
  return()
endif()

set(_wuji_aarch64_sha256 "f23edd337c189c69ab0625bc0b41e9a7f2eb5c6996b6963d5f57ccd3f9c0bb7b")
set(_wuji_x86_64_sha256 "924ee77da602a0352629bdc7bc5e7532e2f9f15ac26dafdfa4dfa001126fde7a")
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _wuji_processor)
if(_wuji_processor MATCHES "^(aarch64|arm64)")
  set(_wuji_platform "aarch64-linux-gnu")
  set(_wuji_default_sha256 "${_wuji_aarch64_sha256}")
elseif(_wuji_processor MATCHES "^(x86_64|amd64)")
  set(_wuji_platform "x86_64-linux-gnu")
  set(_wuji_default_sha256 "${_wuji_x86_64_sha256}")
else()
  message(FATAL_ERROR
    "Wuji publishes the C SDK ${ISAAC_WUJI_SDK_VERSION} for AArch64 and x86_64 only; the current "
    "target processor is '${CMAKE_SYSTEM_PROCESSOR}'."
  )
endif()
unset(_wuji_processor)
unset(_wuji_aarch64_sha256)
unset(_wuji_x86_64_sha256)

set(_wuji_package "wuji-sdk-c-${ISAAC_WUJI_SDK_VERSION}-${_wuji_platform}")
isaac_set(ISAAC_WUJI_SDK_SHA256
  TYPE STRING
  DESCRIPTION "Wuji SDK archive SHA256 override; empty selects the pinned release hash"
)
set(_wuji_sha256 "${ISAAC_WUJI_SDK_SHA256}")
if(_wuji_sha256 STREQUAL "")
  set(_wuji_sha256 "${_wuji_default_sha256}")
endif()
isaac_set(ISAAC_WUJI_SDK_URL
  TYPE STRING
  DESCRIPTION "Wuji SDK archive URL override; empty selects the pinned release and target architecture"
)
set(_wuji_url "${ISAAC_WUJI_SDK_URL}")
if(_wuji_url STREQUAL "")
  set(_wuji_url
    "https://github.com/wuji-technology/wuji-sdk/releases/download/v${ISAAC_WUJI_SDK_VERSION}/${_wuji_package}.tar.gz"
  )
endif()
unset(_wuji_default_sha256)
unset(_wuji_platform)

include(isaac_add_resource)
include(isaac_install)

isaac_add_resource(wuji_sdk
  URL "${_wuji_url}"
  EXPECTED_HASH "SHA256=${_wuji_sha256}"
  STRIP_PREFIX "${_wuji_package}"
  ARCHIVE_PATTERNS
    "${_wuji_package}/include/wuji_sdk.h"
    "${_wuji_package}/lib/libwuji_sdk_c.so"
  CONFIG_TIME
)
unset(_wuji_sha256)
unset(_wuji_url)
set(_wuji_root "${wuji_sdk_CONTENT_DIR}")
unset(_wuji_package)

unset(WUJI_SDK_INCLUDE_DIR CACHE)
find_path(WUJI_SDK_INCLUDE_DIR
  NAMES wuji_sdk.h
  HINTS "${_wuji_root}/include"
  NO_DEFAULT_PATH
  REQUIRED
)

unset(WUJI_SDK_LIBRARY CACHE)
find_library(WUJI_SDK_LIBRARY
  NAMES wuji_sdk_c
  HINTS "${_wuji_root}/lib"
  NO_DEFAULT_PATH
  REQUIRED
)
unset(_wuji_root)

# The SDK's structs, enums, and constants are header-only. Code that only uses them links the
# headers alone, so it never starts the SDK.
add_library(wuji_sdk_headers INTERFACE IMPORTED GLOBAL)
set_target_properties(wuji_sdk_headers PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${WUJI_SDK_INCLUDE_DIR}"
)
add_library(isaac::wuji_sdk_headers ALIAS wuji_sdk_headers)

add_library(wuji_sdk_c SHARED IMPORTED GLOBAL)
set_target_properties(wuji_sdk_c PROPERTIES
  IMPORTED_LOCATION "${WUJI_SDK_LIBRARY}"
  INTERFACE_LINK_LIBRARIES "wuji_sdk_headers"
)
add_library(isaac::wuji_sdk ALIAS wuji_sdk_c)

isaac_install(
  COMPONENT DEP_wuji_sdk
  TARGETS wuji_sdk_c
)

message(STATUS "Found Wuji SDK ${ISAAC_WUJI_SDK_VERSION}: ${WUJI_SDK_LIBRARY}")
