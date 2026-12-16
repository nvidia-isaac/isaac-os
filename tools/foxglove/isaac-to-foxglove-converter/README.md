# Isaac to Foxglove Converter Extension

This viewer artifact accompanies the Holoscan Robotics recording components in Isaac OS.
It converts selected recorded messages to Foxglove native panel schemas. It builds and installs
as a `.foxe` extension, separately from the C++ `holoscan-robotics` package. Installing the C++
package does not install the viewer extension, and a viewer machine does not need CUDA or Holoscan.

## Supported conversions

| Recorded schema | Native panel schema | Limits |
| --- | --- | --- |
| `isaac.PoseCpu` | `foxglove.PoseInFrame` | Requires position, orientation, and capture timestamp |
| `isaac.TwistCpu` | `foxglove.SceneUpdate` | Shows linear velocity as an arrow; omits near-zero velocity |
| `isaac.TransformCpu` | `foxglove.FrameTransform` | Uses parent/child frame IDs and capture timestamp |
| `isaac.CameraInfoCpu` | `foxglove.CameraCalibration` | Requires valid dimensions and K/R/P matrices; no binning or ROI fields in the output schema |
| `isaac.mcap_logger.TensorFrame` with `holoscan.schema.Image` metadata | `foxglove.RawImage` | Packed RGB8, RGBA8, BGR8, BGRA8, MONO8, or MONO16 in `tensors[0]`; no padded rows or planar encodings |

Other tensor frames expose the outer envelope through Foxglove's generic decoder. Their nested
metadata stays an opaque byte array: this extension does not use `metadata_binary_schema` for
reflection or provide native panels for arbitrary tensors.

Encoded video uses `foxglove.CompressedVideo` and bypasses this converter. Playback depends on
the codec support in the Foxglove host and its browser or desktop runtime. This extension neither
adds a video decoder nor certifies H.264/H.265 playback on every host.

See the [recording contract](../../../modules/robotics/docs/recording.md) for wire identities,
C++ dependencies, and the verification boundary. Version `0.0.3` retains its existing schema
registrations. It does not support the old `isaac.hsdk5.mcap_logger.TensorFrame` name.

## Build and package

Run from this directory with Node.js and npm available. Use the committed lockfile:

```sh
npm ci
npm run package:verified
```

`package:verified` runs ESLint, TypeScript checks, and converter tests, then builds the production
bundle and writes `nvidia.isaac-to-foxglove-converter-0.0.3.foxe` in this directory. No C++ build,
Holoscan installation, `flatc`, or source generator is required. Keep the lockfile and package
version with the artifact when recording build provenance. This is a local artifact build;
registry publication and release qualification are separate work.

To run checks without packaging, use `npm run verify`. To make a development bundle, use
`npm run build`.

## Install and check

Open Foxglove's **Extensions** panel, choose **Install extension from file**, and select the
`.foxe` file. For a local development installation, use `npm run local-install`.

Open a finalized MCAP file produced by the logger. Select a supported topic in an Image or 3D
panel, and check its values against the input. For encoded video, check H.264 and H.265 separately
on each supported viewer host. For a live source, connect to the logger's WebSocket endpoint.
A successful extension build or converter unit test does not verify this host integration.

The [recording guide](../../../docs/how-to/record_and_inspect_data_with_mcap_and_foxglove.mdx)
has file and live-source examples. The generated Holoscan bindings are documented under
[src/generated/holoscan-schema](src/generated/holoscan-schema/README.md).
