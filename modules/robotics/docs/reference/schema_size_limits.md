<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics schema size limits

`MAX_SERIALIZED_SIZE` sets the build-time byte limit for each generated owning schema below.
It applies to the complete serialized FlatBuffer payload, including strings, vectors, metadata,
and padding. It is not the C++ object's `sizeof`, a per-field limit, or the size of the outer
transport envelope.

| Schema | `MAX_SERIALIZED_SIZE` (bytes) |
| --- | --- |
| `CameraInfoCpu` | 2048 |
| `JointCommandCpu` | 2048 |
| `JointStateCpu` | 3000 |
| `OdometryCpu` | 2048 |
| `PoseCpu` | 512 |
| `TransformCpu` | 768 |
| `TwistCpu` | 512 |

In the source checkout, these values are configured in `CMakeLists.txt` under
`modules/robotics/schemas/camera_info`, `modules/robotics/schemas/joint`, and
`modules/robotics/schemas/geometry`. Embedded math structs count toward their enclosing
message's payload; they do not have separate message limits.

The payload-size contract is **inclusive**: an otherwise valid payload exactly at the limit
is within the bound. For the generated owning codecs:

- `SchemaPackageDescriptor::encode()` returns `ErrorCode::kResourceExhausted` when the value
  cannot fit in its bounded serialization storage.
- `SchemaPackageDescriptor::materialize()` rejects a payload above the bound with
  `ErrorCode::kCodecError`.

Neither operation truncates the message. Constructing a native object with large strings or
vectors does not check this limit; check the codec result when serializing it.

**Known limitation in Holoscan SDK 5.1:** encoding also needs temporary FlatBuffers workspace
within the same capacity. A valid message whose final payload is exactly at the limit can
therefore fail with `kResourceExhausted`. Providing a larger destination to `encode()` does
not bypass the package bound. Until the SDK workspace limitation is fixed, keep messages
below the limit with room for encoder workspace, and test the largest messages your
application can produce. A payload below the limit alone does not guarantee encoding success.
