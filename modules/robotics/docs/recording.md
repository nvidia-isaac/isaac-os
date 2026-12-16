# Recording, replay, and Foxglove

The Robotics module owns the recording format shared by the logger and replayer. Each can
consume that format without taking ownership of the other. The Foxglove converter remains a
separate viewer artifact under `tools/foxglove/isaac-to-foxglove-converter`.

This change moves existing implementations and preserves their wire formats and behavior. It
adds installed CMake components; it does not define a new recording format, a lossless video
codec, or a new replay delivery policy.

## Component and dependency boundary

| Component or artifact | Responsibility | Dependencies |
| --- | --- | --- |
| `recording_schema` | TensorFrame schema, generated headers, tensor dtype and video format helpers | Holoscan/FlatBuffers schema tooling; no Foxglove writer or codec implementation |
| `mcap_logger` | Typed graph taps, MCAP writing, optional live streaming | Recording schema, Holoscan, CUDA runtime, fmt, Foxglove SDK 0.14.3; CUDA remains required with video encoding disabled |
| `mcap_replayer` | Read valid recordings, rebuild messages, pace graph inputs | Recording schema, Holoscan, fmt, private MCAP reader and compression libraries; no production logger dependency |
| Optional video backends | Encode or decode H.264/H.265 image topics | `ISAAC_ENABLE_NV_VIDEO_SDK`, Video Codec SDK, CUDA/NPP, driver and GPU codec support |
| Viewer `.foxe` | Convert selected Isaac schemas to native Foxglove panel schemas | Node/npm only at build time; Foxglove host at runtime; independent of the C++ install |

The replayer keeps the MCAP archive private and uses `-Wl,--exclude-libs,ALL`. The MCAP reader
and Foxglove SDK have separate zstd dependencies. Exposing the archive or its symbols to
consumers can cause symbol collisions when a process loads both libraries. Preserve this
boundary when changing exports or compression dependencies.

`ISAAC_ENABLE_NV_VIDEO_SDK` changes the logger's public class layout. Build consumers with the
exported target so they inherit the same feature definition. Do not set that definition by hand
on a consumer of a prebuilt artifact. Codec support also requires usable runtime hardware;
enabling the build option alone cannot supply an NVENC/NVDEC engine.

## Build and consume

From the Isaac OS checkout, in the supported development environment:

```sh
cmake -S modules/robotics -B build/robotics-recording \
  -DHOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA=ON \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER=ON \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER=ON \
  -DISAAC_ENABLE_NV_VIDEO_SDK=OFF
cmake --build build/robotics-recording --parallel
ctest --test-dir build/robotics-recording --output-on-failure
cmake --install build/robotics-recording \
  --prefix "$PWD/install/robotics" --component holoscan-robotics
```

All three recording options default to `OFF`. Enabling the logger or replayer also enables
`recording_schema`. Set `ISAAC_ENABLE_NV_VIDEO_SDK=ON` in a separate build directory to include
video backends. The standalone build still needs the full Isaac OS checkout and its dependency
helpers. See [the module guide](../README.md) for dependency provisioning and SDK 5.1 discovery.

An installed consumer requests only the components it needs:

```cmake
find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS mcap_logger mcap_replayer)
add_executable(recording_app main.cc)
target_link_libraries(recording_app PRIVATE
  holoscan::robotics::mcap_logger
  holoscan::robotics::mcap_replayer)
```

```cpp
#include <holoscan/robotics/recording/mcap_logger/mcap_logger.h>
#include <holoscan/robotics/recording/mcap_replayer/mcap_replayer.h>
```

The C++ namespaces remain unchanged. Source and installed consumers use the module headers
and `holoscan::robotics::*` targets. The old recording headers under `common/` are removed.
The development package version is `0.1.0`; rebuild the module and consumers together. Release
packaging and publication remain
separate from this development install.

## Wire compatibility contract

| Data | Stable identity and layout | Consumer behavior |
| --- | --- | --- |
| MCAP profile | `isaac_mcap_logger` | Preserved across the source move |
| Native schema topics | Existing schema name, FlatBuffers payload and embedded binary schema | Replayer requires the requested topic type to match the recording |
| Tensor envelope | `isaac.mcap_logger.TensorFrame`, FlatBuffers file identifier `ISTF` | Same root name, field IDs, enum values, and tensor bytes |
| Tensor metadata | `metadata` bytes, `metadata_schema_name`, and `metadata_binary_schema` | Nested metadata is separate from the tensor data; generic outer decoding does not decode it |
| Encoded image | `foxglove.CompressedVideo`, Protobuf, format `h264` or `h265` | Uses the host video backend; not a TensorFrame conversion |
| Encoded image metadata | `<topic>/metadata`, `holoscan.schema.Image`, same log time as video | Replayer pairs the channels to recover metadata missing from CompressedVideo |

The source schema is [tensor_frame.fbs](../schemas/recording/tensor_frame.fbs). Do not rename its
wire namespace to match its new directory or C++ package. Do not reorder existing fields or enum
values. A directory move is not a format version change. Generated binary schema bytes may differ
when generator or include metadata changes; verify decoded identities and fields as well as
representative payloads. Existing `isaac.hsdk5.mcap_logger.TensorFrame` recordings are outside the
current converter's supported names; this migration does not restore that historical alias.

Raw tensor recording preserves bytes. Video encoding is lossy and cannot promise byte-for-byte
pixel recovery. Encoded replay requires both the video channel and a valid matching metadata
sidecar. A raw-image fallback is an explicit producer choice; a configured encoded topic does
not silently change its channel schema after encoder failure.

## Viewer compatibility and artifact

Build the viewer separately with the committed npm lockfile:

```sh
cd tools/foxglove/isaac-to-foxglove-converter
npm ci
npm run package:verified
```

The artifact is `nvidia.isaac-to-foxglove-converter-0.0.3.foxe`. Install it through Foxglove's
Extensions panel. The CMake install does not deploy it to a user's Foxglove profile.

| Input | Viewer path | Qualification limit |
| --- | --- | --- |
| Pose, twist, transform, camera info | Native geometry and camera conversions | Capture timestamp required; camera binning/ROI and angular velocity have no output mapping |
| Image TensorFrame | RawImage conversion from `tensors[0]` and nested Image metadata | Packed RGB8/RGBA8/BGR8/BGRA8/MONO8/MONO16 only; no padded rows or planar YUV |
| Other TensorFrame types | Outer envelope can be inspected generically | No generic nested metadata reflection or native tensor panel is implemented |
| H.264/H.265 CompressedVideo | Foxglove's own video path; converter not involved | Host/browser codec support must be checked per deployment |
| Live stream | Logger WebSocket source with the same schema registrations | File tests do not certify delivery to a live viewer |

The converter's tests exercise serialized Image metadata, timestamp conversion, pixel values,
row stride, unsupported encodings, and exact converter registrations. They do not launch Foxglove
or prove browser video playback. Keep native viewer checks separate from C++ encode/decode checks.

## Lifecycle and validation

Start the logger after graph compilation with its endpoint catalog. Stop the graph before
`logger.shutdown()` to finish the file. Start replay after `run_async()`, then stop replay before
stopping the graph. These orders preserve attachment and thread ownership. See the existing
[logger guide](../src/recording/mcap_logger/README.md) and
[replayer guide](../src/recording/mcap_replayer/README.md) for the full APIs.

Replay publishes with the existing `kDropOldest` queue policy. A slow consumer can lose samples;
replay statistics count published messages, not confirmed consumption. This migration does not
change backpressure semantics. Use bounded fixtures and count consumed messages when qualifying
round-trip behavior.

Required evidence for a supported deployment includes:

- Valid-file recording and replay with schema identity, values, timestamp order, and finalization.
- An installed consumer after the source and build trees are hidden, with optional components
  selected separately and with logger plus replayer loaded together.
- Raw tensor coverage and encoded round trips on each required codec/device combination.
- A real Foxglove check of raw image, H.264, H.265, and live-stream inputs on the supported viewer.

Missing hardware or viewer access is a qualification gap, not a passing test. Preserve the
existing logger/replayer test suites when moving code. Add new codecs, schema conversions, or
replay policies only with their own interface and compatibility review.
