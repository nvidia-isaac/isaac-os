# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(robotics_install_recording_components)
  if(NOT HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA)
    return()
  endif()
  list(APPEND HOLOSCAN_ROBOTICS_BUILT_COMPONENTS recording_schema)
  target_link_libraries(robotics INTERFACE recording_schema)
  robotics_install_component(recording_schema recording_schema)
  install(DIRECTORY include/holoscan/robotics/recording/schema
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/recording"
    COMPONENT holoscan-robotics)
  get_target_property(_generated recording_schema HOLOSCAN_ROBOTICS_GENERATED_RECORDING_SCHEMA_DIR)
  install(DIRECTORY "${_generated}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/recording/generated"
    COMPONENT holoscan-robotics FILES_MATCHING PATTERN "*.h" PATTERN "*.bfbs")
  install(DIRECTORY schemas/recording/
    DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/schemas/recording"
    COMPONENT holoscan-robotics FILES_MATCHING PATTERN "*.fbs")

  foreach(_component IN ITEMS mcap_logger mcap_replayer)
    if(TARGET "${_component}")
      string(TOUPPER "${_component}" _option)
      if(HOLOSCAN_ROBOTICS_BUILD_${_option})
        list(APPEND HOLOSCAN_ROBOTICS_BUILT_COMPONENTS "${_component}")
        target_link_libraries(robotics INTERFACE "${_component}")
        robotics_install_component("${_component}" "${_component}")
        set_target_properties("${_component}" PROPERTIES INSTALL_RPATH "$ORIGIN")
        install(DIRECTORY "include/holoscan/robotics/recording/${_component}"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/recording"
          COMPONENT holoscan-robotics)
      endif()
    endif()
  endforeach()
  if(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER)
    # Foxglove's pinned C++ wrapper exposes C SDK types in public headers.
    # Give installed consumers scoped dependency targets instead of cache paths.
    get_target_property(_foxglove_library foxglove_c IMPORTED_LOCATION)
    get_filename_component(_foxglove_root "${_foxglove_library}/../.." ABSOLUTE)
    install(DIRECTORY "${_foxglove_root}/include/"
      DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/third_party"
      COMPONENT holoscan-robotics)
    set_target_properties(foxglove_sdk PROPERTIES INSTALL_RPATH "$ORIGIN")
    install(TARGETS foxglove_sdk LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
      COMPONENT holoscan-robotics)
    install(IMPORTED_RUNTIME_ARTIFACTS foxglove_c
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT holoscan-robotics)
    # The pinned C++ archive omits its MIT license; keep the upstream text public.
    install(FILES licenses/foxglove-sdk/license.txt licenses/foxglove-sdk/NOTICE.txt
      DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/licenses/foxglove-sdk"
      COMPONENT holoscan-robotics)
  endif()
  if(HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER)
    # Public replay declarations need MCAP types, but never its static archive.
    get_target_property(_mcap_include_dirs mcap INTERFACE_INCLUDE_DIRECTORIES)
    set(_mcap_headers_found FALSE)
    foreach(_include IN LISTS _mcap_include_dirs)
      # MCAP may expose its header directory as $<BUILD_INTERFACE:path>.
      # Unwrap that expression so configure-time file checks and install() use a path.
      string(REGEX REPLACE "^\\$<BUILD_INTERFACE:(.*)>$" "\\1" _include "${_include}")
      if(EXISTS "${_include}/mcap/reader.hpp")
        install(DIRECTORY "${_include}/mcap"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/robotics/third_party"
          COMPONENT holoscan-robotics)
        install(FILES "${_include}/../LICENSE"
          DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/licenses/mcap"
          RENAME license.txt COMPONENT holoscan-robotics)
        set(_mcap_headers_found TRUE)
      endif()
    endforeach()
    if(NOT _mcap_headers_found)
      message(FATAL_ERROR "MCAP public headers could not be located for installation.")
    endif()
  endif()
  if(ISAAC_ENABLE_NV_VIDEO_SDK)
    set(_codec_targets)
    if(HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER)
      list(APPEND _codec_targets nv_encoder nv_video_encoder)
    endif()
    if(HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER)
      list(APPEND _codec_targets nv_decoder nv_video_decoder)
    endif()
    if(_codec_targets)
      set(HOLOSCAN_ROBOTICS_BUILT_RECORDING_VIDEO_CODECS ON PARENT_SCOPE)
      set_target_properties(${_codec_targets} PROPERTIES INSTALL_RPATH "$ORIGIN")
      install(TARGETS ${_codec_targets} LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        COMPONENT holoscan-robotics)
      install(FILES
        "${NVC_SDK_DIR}/LicenseAgreement.pdf"
        "${NVC_SDK_DIR}/NOTICES.txt"
        licenses/nvidia-video-codec-sdk/NOTICE.txt
        DESTINATION "${CMAKE_INSTALL_DATADIR}/holoscan-robotics/licenses/nvidia-video-codec-sdk"
        COMPONENT holoscan-robotics)
    endif()
  endif()
  set(HOLOSCAN_ROBOTICS_BUILT_COMPONENTS "${HOLOSCAN_ROBOTICS_BUILT_COMPONENTS}" PARENT_SCOPE)
endfunction()
