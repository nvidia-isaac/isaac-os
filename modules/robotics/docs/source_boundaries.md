# Source and installation boundaries

The module owns its robotics APIs and implementations under `modules/robotics`.
Building those implementations and consuming an installed package have different
requirements. Keeping the module in Isaac OS lets applications and the module use
the same target definitions and dependency versions.

## Three ways to use the module

| Use case | Inputs | Current support |
| --- | --- | --- |
| Build the module from a full Isaac OS checkout | Module source, repository build helpers, and external development dependencies | Pose tree, schemas, optional ROS 2, and recording; configure with `-S modules/robotics`. |
| Build a copy of only `modules/robotics` | Module source and installed Holoscan SDK and Eigen packages | Pose tree only, with schemas, ROS 2, recording, and module tests disabled. |
| Use an installed module in another project | Installed headers, libraries, CMake exports, and selected external dependencies | Each component included in that installation; no Isaac OS source checkout is needed. |

```mermaid
flowchart LR
    source[Module source and public headers] --> build[CMake module build]
    helpers[Isaac OS build helpers] --> build
    dependencies[External SDK and development dependencies] --> build
    build --> generated[Generated headers and compiled libraries]
    generated --> install[Module installation]
    install --> consumer[Independent C++ project]
    dependencies --> consumer
    classDef module fill:#e5f3cc,stroke:#76b900,color:#111;
    classDef external fill:#f2f2f2,stroke:#666,color:#111;
    class source,build,generated,install module;
    class helpers,dependencies,consumer external;
```

Green nodes belong to the module build or its output. Gray nodes are inputs or
consumers outside it. The installed consumer has no dependency on the producer's
source tree or build directory. It still needs the external packages used by the
selected component. Installation does not bundle the entire Holoscan SDK or ROS 2.

## Files needed outside the module during a source build

Paths in this table are relative to the Isaac OS repository root. These are
build inputs, not public include paths for installed consumers.

| Component | Production implementation inside the module | Repository inputs outside the module |
| --- | --- | --- |
| Pose tree | `src/pose_tree/*.cpp`, `include/holoscan/robotics/pose_tree/`, and `include/holoscan/robotics/detail/` | Full-checkout builds reuse `cmake/isaac_deps/{holoscan,eigen}.cmake`. Isolated pose builds use installed packages directly and need no other Isaac OS source. |
| Schemas | `.fbs` files under `schemas/`, adapters under `include/holoscan/robotics/schemas/`, and `src/schemas/` | Dependency setup in `cmake/isaac_deps/{flatbuffers,holoscan,eigen}.cmake`, as selected by the schema; shared `cmake/isaac_cpm_find_package.cmake`, `cmake/isaac_set.cmake`, and `cmake/isaac_target_scope.cmake`. |
| ROS 2 | Header implementations under `include/holoscan/robotics/ros2/` and generator `src/ros2/tools/ros2_msg_codegen.py` | Schema build inputs above and `cmake/isaac_add_ros2_msg_schema.cmake`. ROS packages, Python, and ROSIDL packages are external dependencies. |
| Recording format | `schemas/recording/` and `include/holoscan/robotics/recording/schema/` | Holoscan/FlatBuffers dependency helpers and shared CMake bootstrap. |
| MCAP logger | `src/recording/mcap_logger/` and matching public headers | `cmake/isaac_deps/{cuda,foxglove-sdk,holoscan}.cmake`, shared bootstrap, and `cmake/isaac_install.cmake`. |
| MCAP replay | `src/recording/mcap_replayer/` and matching public headers | `cmake/isaac_deps/{mcap,lz4,holoscan}.cmake`, `cmake/Findlz4.cmake`, shared bootstrap, and both patches in `third_party/mcap_builder/`. |
| Optional video codecs | Private libraries in `src/recording/nv_video_encoder/` and `src/recording/nv_video_decoder/` | SDK adapter `cmake/isaac_deps/nvidia-video-codec/logger.cpp`; dependency setup in `cmake/isaac_deps/{nvidia-video-codec,nvidia-encode-driver,nvidia-decode-driver}.cmake`. |
| Unit tests | Component test sources under the module | Repository GoogleTest bootstrap, including `cmake/isaac_deps/gtest.cmake`. The ROS schema-size test also locates the repository ROS generation helper. |

Production C++ for pose, schemas, ROS 2, and recording is module-owned, including
the video encoder and decoder wrappers. The codec libraries stay private under
`src/recording/`; their headers are not installed or exposed as public components.
The root Video Codec SDK helper still builds the SDK's sample implementation and
its logger adapter. Other repository inputs provide build orchestration. For example,
`isaac_add_ros2_msg_schema.cmake` invokes the module-owned Python generator and
Holoscan's schema generation function. A downstream installed consumer does not
run that helper to use the existing ROS bridge headers.

The ROS mirror-generation CMake helper and Python tool are not installed as a
downstream code-generation API. Applications that call that helper still need
the full checkout. This is separate from consuming the installed ROS component.

Recording installation also needs license inputs. Foxglove's pinned release archive
omits its license, so the module includes its upstream license and attribution under
`licenses/foxglove-sdk/`. MCAP's license comes from its source archive. Video Codec SDK
license and notices come from that SDK, with a module-owned attribution file. These are
public inputs; the install does not read internal review metadata.

A public export still contains the root build helpers, SDK logger adapter, and patches
listed above. Exporting the repository is different from copying only the module
directory. A module-only recording build would also need a supported dependency
setup for these inputs. Moving the codec wrappers does not provide that setup.

## Generated files and installed targets

Schema generation reads module-owned `.fbs` inputs and uses the SDK's compatible
FlatBuffers compiler and runtime. Generated C++ headers, binary schema files,
traits, and pose export headers belong to the build directory. Installation
copies the required generated files into the installation prefix. Consumers
must not add a producer build directory to their include paths.

The exported CMake targets declare public includes, C++20, and link dependencies.
For example, `holoscan::robotics::pose_tree` exposes Holoscan core and Eigen.
The ROS target exposes its selected ROS packages and, if enabled at build time,
CUDA and `cuda_buffer`. Consumers cannot enable CUDA ROS support on an artifact
that was built without it.

`holoscan-robotics-config.cmake` is the package entry point for all components.
It defines the bundled Foxglove support targets only when importing `mcap_logger`;
Foxglove is not a separate Robotics package or public component.
Package configuration discovers dependencies before it loads component exports.
A pose-only import does not require Robotics schemas or ROS 2. Holoscan itself
can still require CUDA or other SDK dependencies. Shared libraries must also be
resolvable by the runtime loader; a successful CMake configure alone is not a
runtime check. See the [installed package guide](installed.md).

## Why a module-only checkout is more restrictive

A separate CMake entry point does not imply an isolated source tree. With the
full checkout, the module can include the shared dependency helpers. With only
the module subtree, those files do not exist. The configure guard rejects
unsupported selections before compilation starts.

Extending source isolation requires an explicit build-support contract: use
installed dependency packages, or provide the needed helpers in a supported
location. It also requires adapting tests and making ROS code generation
available without repository-relative paths. Copying all root helpers into the
module would create two implementations to maintain.

This work can proceed without moving the module to another repository or
changing its runtime APIs. The acceptance test is to copy only the module,
configure it with installed prerequisites, build each supported selection,
then install and consume it from an independent project.

## What the checks establish

- Component unit tests check behavior in the source build.
- The isolated pose source-consumer fixture checks `add_subdirectory` from a
  parent project containing only the module copy and installed prerequisites.
- Installed-package tests relocate the prefix and build independent consumers.
  They inspect target properties, compiler dependency records, and dynamic paths
  for references to the producer source, build directory, or old prefix.
- Those installed-package tests keep the producer checkout mounted. A separate
  consumer run without that checkout is a stronger check of source independence.

See [development](development.md) for build commands and
[test details](../tests/README.md) for the fixtures. A passing full-checkout
build does not establish module-only source isolation or binary release
qualification.
