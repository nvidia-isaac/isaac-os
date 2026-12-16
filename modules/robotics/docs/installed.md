# Using the installed Holoscan Robotics package

Build a C++ application against an installed Robotics package without the Isaac OS source
tree. The package contains the components selected by its producer: public headers,
libraries, schemas, and CMake exports. It requires CMake 4 or newer, C++20, and Holoscan SDK
5.1 or later in the 5.x series.

## Prepare dependencies

For a first consumer build, reuse the SDK/ROS development container used to produce the
package. Keep the complete Robotics installation prefix accessible in that container and
create the consumer in a separate directory, such as `/tmp/robotics-consumer`. This reuses
the producer's installed SDK and dependencies without using its Robotics source files.

For another environment, install the matching SDK development package and the dependencies
below for its operating system and architecture. The Robotics installation does not install
these prerequisites. Use the [SDK installation guide](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation)
for installation methods, selecting the SDK version required by the producer rather than
copying commands for another release. Follow the ROS installation guide for your
distribution, such as [Humble on Ubuntu Jammy](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html).

| Component | Required dependencies |
| --- | --- |
| `pose_tree` | Holoscan core and Eigen |
| `schemas` | Holoscan core/schema/sensor I/O, Eigen, the FlatBuffers version selected by the producer, and fmt for adapters |
| `ros2` | Robotics schemas, ament, rclcpp, geometry/nav/sensor messages; CUDA runtime and `cuda_buffer` when built with ROS CUDA support |
| `recording_schema` | Holoscan and matching FlatBuffers compiler/runtime |
| `mcap_logger` | Recording schema, Holoscan, CUDA Toolkit, fmt; Foxglove headers/runtime are bundled |
| `mcap_replayer` | Recording schema, Holoscan, system LZ4 runtime; MCAP headers are bundled |

Keep dependency CMake packages discoverable through the environment or `CMAKE_PREFIX_PATH`.
The SDK's own CUDA requirements apply even when Robotics ROS CUDA support is disabled.

Source the ROS environment before configuring a ROS consumer. In the repository's
development container, its entrypoint already runs these setup scripts:

```bash
source /opt/ros/setup.bash
if [ -f /opt/isaac_os/ros_overlay/local_setup.bash ]; then
  source /opt/isaac_os/ros_overlay/local_setup.bash
fi
```

For another ROS installation, use its setup script, such as
`source /opt/ros/humble/setup.bash`, followed by the matching `cuda_buffer` overlay setup
script when consuming a package built with ROS CUDA support.

## Build an external consumer

Create a directory outside the Isaac OS checkout:

```sh
mkdir -p /tmp/robotics-consumer
cd /tmp/robotics-consumer
```

Put this `CMakeLists.txt` in it:

```cmake
cmake_minimum_required(VERSION 4.0)
project(robotics_consumer LANGUAGES C CXX)

find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS pose_tree)
add_executable(robotics_consumer main.cc)
target_link_libraries(robotics_consumer PRIVATE holoscan::robotics::pose_tree)
```

Create `main.cc` in the same directory:

```cpp
#include <holoscan/robotics/pose_tree/pose_tree.hpp>

int main() {
  holoscan::robotics::pose_tree::PoseTree tree;
  return tree.init(8, 64, 256, 4, 16, 1, 8) ? 0 : 1;
}
```

From that directory, configure with the absolute installation prefix:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/robotics/install
cmake --build build --parallel
./build/robotics_consumer
```

The executable returns zero on success. Replace the example prefix with the directory
passed to `cmake --install --prefix`. If the dependencies are outside CMake's usual search
paths, supply all prefixes as a semicolon-separated list:

```sh
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="/path/to/robotics/install;/path/to/holoscan;/path/to/eigen"
```

The imported target provides the include directories and C++ standard. Do not add the
producer checkout or build directory to the consumer's include or library paths.

## Component discovery

| CMake component | Public target | Purpose |
| --- | --- | --- |
| `pose_tree` | `holoscan::robotics::pose_tree` | Frame transforms and bounded pose history |
| `schemas` | `holoscan::robotics::schemas` | Camera, geometry, image, joint, math, and wire types |
| `ros2` | `holoscan::robotics::ros2` | ROS 2 topic and service integration with Holoscan graphs |
| `recording_schema` | `holoscan::robotics::recording_schema` | Shared TensorFrame schema and format helpers |
| `mcap_logger` | `holoscan::robotics::mcap_logger` | MCAP writing and live Foxglove streaming |
| `mcap_replayer` | `holoscan::robotics::mcap_replayer` | Typed MCAP replay without a logger dependency |

Request only the components your program needs. A required component that was not built
fails package discovery. A call without `COMPONENTS` loads all built components and defines
`holoscan::robotics`. A subset import loads its prerequisites without defining an incomplete
aggregate. A later whole-package import defines the aggregate after loading the remaining
features.

ROS CUDA support is fixed when the package is built. Consumer options cannot enable it in
an artifact built without that support. Inspect `holoscan-robotics_AVAILABLE_COMPONENTS`
and `holoscan-robotics_ROS2_CUDA` after package discovery to see the built configuration.
Use `find_package(holoscan-robotics CONFIG ...)` as shown above; SDK 5.1 does not discover
this external package through `find_package(holoscan COMPONENTS robotics)`.

Before serializing messages, check the [schema size limits](reference/schema_size_limits.md)
and handle codec errors.

## Relocate the installation

Copy the complete installation prefix to its new location and configure the consumer
against that location. Preserve the directory layout, library symlinks, and selected
component files. Install the compatible SDK and external dependencies on the destination
system, and make their runtime libraries discoverable there.

Reconfigure the consumer after moving the prefix. A consumer built against the old location
can retain that path in its build files or runtime search paths. Relocation of the Robotics
package does not make an executable independent of its SDK, operating system, or architecture.

The module's installed-package tests build and run separate consumers after renaming the
installation prefix. They also check public target usage, generated schemas, and dependency
records for producer source/build paths.

## Recording dependencies and use

Request `mcap_logger` and/or `mcap_replayer` in `COMPONENTS`, and link the matching targets.
They load `recording_schema` automatically. Public includes are
`holoscan/robotics/recording/mcap_logger/mcap_logger.h` and
`holoscan/robotics/recording/mcap_replayer/mcap_replayer.h`. Existing C++ namespaces remain
`isaac::os::mcap_logger` and `isaac::os::mcap_replayer`. TensorFrame retains its `ISTF` identifier
and `isaac.mcap_logger` wire namespace.

Writer installs include pinned Foxglove SDK headers and runtime libraries. Replay installs
include MCAP headers, with its static implementation hidden inside the replay shared library.
Do not link a separate MCAP archive to use replay; that can expose conflicting Zstd symbols.
CUDA Toolkit is required by the logger even when video encoding is disabled. Both components
retain the SDK's dependencies. Replay also needs the system LZ4 runtime.

`holoscan-robotics_RECORDING_VIDEO_CODECS` reports the artifact's codec feature. Codec-enabled
installs include private Video Codec SDK helper libraries; the NVIDIA driver and CUDA/NPP runtime
remain external requirements. Hardware NVENC/NVDEC support must match the selected codec.
Do not override `ISAAC_ENABLE_NV_VIDEO_SDK` in a consuming target: the exported logger target
sets this ABI-affecting definition to match the library.

The Foxglove converter is a separate `.foxe` artifact built from
`tools/foxglove/isaac-to-foxglove-converter` in the source checkout. Install it through the viewer's
Extensions panel. This C++ install does not deploy viewer profiles or certify browser codecs.
See `modules/robotics/docs/recording.md` in the checkout for format and lifecycle details.

Recording installs include dependency licenses/notices under
`share/holoscan-robotics/licenses/`. These inputs come from public module files and the
pinned dependency archives; installation does not require internal review records.

## Public interfaces and development documentation

Use `<holoscan/robotics/pose_tree/pose_tree.hpp>` for pose,
`<holoscan/robotics/schemas/<group>.hpp>` for schemas, and
`<holoscan/robotics/ros2/ros2_bridge.h>` for ROS 2. Generated schema types retain their
namespaces and wire identities. ROS converter specializations remain in
`isaac::os::ros2_bridge`. Installed `detail/` headers complete type definitions; they are
not a stable extension API. `holoscan-robotics_SCHEMA_DIR` gives the installed schema-source
directory when schemas are built.

For source development, obtain the full Isaac OS checkout and start with the module's
README. It links the build instructions, source boundaries, test cases, and pose and ROS
API guides. Those source guides are not part of the installed package.

Version `0.1.0` and SONAME version `0` are development identifiers, not a released ABI
promise. Rebuild the module and its consumers together when sources or dependencies change.
