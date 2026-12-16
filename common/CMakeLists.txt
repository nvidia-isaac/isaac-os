# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(robot_control_benchmark)



add_isaac_common(joint_command_chunk_cpu)
add_isaac_common(joint_mapping)

add_isaac_common(so101_cpu_messages)
add_isaac_common(so101_driver)
add_isaac_common(ethernet_transport)
add_isaac_common(sipl DEPENDS fsync)
add_isaac_common(fsync)
add_isaac_common(green_context)
add_isaac_common(quaternion)
add_isaac_common(tensorrt_engine)
