# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

robotics_subset(_component)
find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS "${_component}")
robotics_consumer(contract_first "${_component}")
