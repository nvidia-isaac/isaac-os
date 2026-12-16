<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GR00T N1.7 fused inference

## Camera timing

The primary camera uses `in_image`. When constructing the operator with named views,
list the primary view first and any auxiliary views after it. Use `camera(name)` to
wire either kind of view. Each view feeds the matching `input.video.<name>` model binding.

By default, inference starts on primary camera frames at the configured cadence.
Set `trigger_camera` to select a different view. The triggering frame anchors action
playback. For simulation, `align_observations` pairs the primary camera and joint
state by exact capture time before sampling auxiliary views.

Auxiliary views contribute their latest available frames. The camera pipeline
provides frames that belong to the same observation. The inference cadence
advances after the operator emits a prediction.

## Model export for CUDA Graph replay

CUDA Graph replay requires fixed tensor shapes. If the positions returned by
`NonZero` depend only on the fixed prompt, attention mask, and input dimensions,
compute them once during export and store them as constants in the ONNX backbone.


