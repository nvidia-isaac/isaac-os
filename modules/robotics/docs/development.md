# Develop Holoscan Robotics

Use this guide to build selected Robotics components, run their tests, and install a CMake
package for another application. Development uses the full Isaac OS checkout and its
existing toolchain container. [Source boundaries](source_boundaries.md) explains which
parts can also be built from an isolated module checkout.

## Enter the development environment

The host needs Git, `uv`, Docker, and the NVIDIA Container Toolkit. Use a host and NVIDIA
driver supported by the selected Holoscan SDK image. The first build also needs access to
the image registry and pinned dependency downloads.

From the Isaac OS repository root, build the toolchain image:

```sh
./isaac_os build-container --img isaac-os-robotics-dev:local
```

The build and run commands use the repository `Dockerfile` and mount the full checkout. The Dockerfile
selects Holoscan SDK 5.1 and provides the build tools, ROS 2 environment, and optional video
codec SDK. Its entrypoint sources ROS 2 and the CUDA buffer overlay when available.
The wrapper uses the repository-pinned Holoscan CLI 5.1.0; the CLI version and SDK version
are separate.

For several worktrees, reuse one writable host cache. Before entering the container, set
`robotics_cache_dir` to an existing Isaac OS cache; create `$HOME/.cache/isaac-os` if none
exists. Use the same mount path on every invocation that reuses a build directory:

```sh
robotics_cache_dir="$HOME/.cache/isaac-os"
mkdir -p "$robotics_cache_dir"
export ISAAC_OS_EXTRA_DOCKER_RUN_ARGS="-v $robotics_cache_dir:/cache/isaac-os -e CPM_SOURCE_CACHE=/cache/isaac-os/cpm -e ISAAC_RESOURCE_CACHE=/cache/isaac-os/resources"
```

Enter the container from the same host shell:

```sh
./isaac_os run-container --img isaac-os-robotics-dev:local --no-docker-build
```

Run the remaining full-checkout commands inside that container, from the repository root.
Each configuration uses a separate build directory so a previous feature selection cannot
change a later build.

## Select components

| Configuration | Additional dependencies | CMake selection |
| --- | --- | --- |
| Pose tree | Holoscan core and Eigen | `HOLOSCAN_ROBOTICS_BUILD_POSE_TREE=ON` |
| Schemas | Holoscan schema/sensor I/O, matching FlatBuffers compiler and runtime, Eigen, fmt | `HOLOSCAN_ROBOTICS_BUILD_SCHEMAS=ON` |
| Host ROS 2 | Schemas, ament, rclcpp, geometry/nav/sensor messages | `HOLOSCAN_ROBOTICS_BUILD_ROS2=ON`, `HOLOSCAN_ROBOTICS_ROS2_CUDA=OFF` |
| ROS 2 CUDA | Host ROS dependencies, CUDA runtime, `cuda_buffer` | Both ROS options `ON` |
| Recording format | Holoscan and FlatBuffers | `HOLOSCAN_ROBOTICS_BUILD_RECORDING_SCHEMA=ON` |
| MCAP logger | Recording format, CUDA runtime, fmt, Foxglove SDK | `HOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER=ON` |
| MCAP replay | Recording format, MCAP, system LZ4 | `HOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER=ON` |
| Video codecs | Core schemas, Video Codec SDK, NVIDIA encode/decode driver libraries, CUDA/NPP, supported GPU | `ISAAC_ENABLE_NV_VIDEO_SDK=ON` with logger and/or replay |
| Tests | GoogleTest; ROS tests also need Python 3.12 or newer, `std_srvs`, `diagnostic_msgs`, `shape_msgs`, `rcl_interfaces`, `rosidl_adapter`, and `rosidl_pycommon` (`rosidl_cmake` on Humble) | `ISAAC_BUILD_TESTS=ON` |

The default standalone build enables pose, schemas, and tests. ROS 2 and ROS 2 CUDA support
default to `OFF`. Recording and video codecs also default to `OFF`; enabling logger or
replay selects the recording schema automatically. Full-checkout CMake helpers resolve pinned
build dependencies; the installed consumer must also have the dependencies required by its
selected components.

The repository image uses Humble on Ubuntu Jammy and Lyrical on Ubuntu Noble. The CUDA
buffer overlay is built for the Lyrical environment. Select host ROS 2 on environments
without `cuda_buffer`; an explicit CUDA selection fails configuration if its packages are
missing. Disabling ROS CUDA support does not remove the SDK's own CUDA requirements.

## Build and test

For pose and schemas:

```sh
cmake -S modules/robotics -B build/robotics-core -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DISAAC_BUILD_TESTS=ON
cmake --build build/robotics-core --parallel
ctest --test-dir build/robotics-core --output-on-failure --no-tests=error
```

For host ROS 2, including pose and schemas:

```sh
cmake -S modules/robotics -B build/robotics-ros2-host -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHOLOSCAN_ROBOTICS_BUILD_ROS2=ON \
  -DHOLOSCAN_ROBOTICS_ROS2_CUDA=OFF \
  -DISAAC_BUILD_TESTS=ON
cmake --build build/robotics-ros2-host --parallel
ctest --test-dir build/robotics-ros2-host --output-on-failure --no-tests=error
```

For ROS 2 CUDA support in an environment with the buffer backend:

```sh
cmake -S modules/robotics -B build/robotics-ros2-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHOLOSCAN_ROBOTICS_BUILD_ROS2=ON \
  -DHOLOSCAN_ROBOTICS_ROS2_CUDA=ON \
  -DISAAC_BUILD_TESTS=ON
cmake --build build/robotics-ros2-cuda --parallel
ctest --test-dir build/robotics-ros2-cuda --output-on-failure --no-tests=error
```

A successful CTest run reports no failed tests. Inspect any skipped GPU tests before treating
the run as validation of a GPU configuration. The installed-package suite installs and
relocates the package, builds separate consumer projects, and checks for producer source
and build paths. See the module's `tests/README.md` for the individual checks.

The root application build can use `ISAAC_BUILD_ROBOTICS_MODULE=ON` to add the same package
install rules. The standalone commands above configure the module directly and avoid
building unrelated applications.

## Build recording and video support

For raw MCAP writing and replay, keep video codecs disabled:

```sh
cmake -S modules/robotics -B build/robotics-recording -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER=ON \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER=ON \
  -DISAAC_ENABLE_NV_VIDEO_SDK=OFF \
  -DISAAC_BUILD_TESTS=ON
cmake --build build/robotics-recording --parallel
ctest --test-dir build/robotics-recording --output-on-failure --no-tests=error
```

The logger requires CUDA even with video codecs disabled. Replay does not depend on the
logger. Full-checkout helpers obtain the pinned Foxglove SDK and MCAP build inputs; the
repository image supplies LZ4 development files and the CUDA toolchain.

For hardware video encoding and decoding, use a separate configuration:

```sh
cmake -S modules/robotics -B build/robotics-recording-video -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_LOGGER=ON \
  -DHOLOSCAN_ROBOTICS_BUILD_MCAP_REPLAYER=ON \
  -DISAAC_ENABLE_NV_VIDEO_SDK=ON \
  -DISAAC_BUILD_TESTS=ON
cmake --build build/robotics-recording-video --parallel
ctest --test-dir build/robotics-recording-video --output-on-failure --no-tests=error
```

The default core schemas must remain enabled for this configuration. The image provides
Video Codec SDK development files. Runtime codec tests also require compatible GPU
hardware and NVIDIA driver libraries exposed by the container runtime. A skipped hardware
test does not establish codec support. See [recording and Foxglove](recording.md) for codec,
format, and viewer-extension details.

## Install a selected configuration

For the core build above:

```sh
cmake --install build/robotics-core \
  --prefix "$PWD/install/robotics" \
  --component holoscan-robotics
```

Substitute a ROS or recording build directory to install that configuration. Use separate installation
prefixes for different feature selections; installing into a populated prefix does not
remove files from a previous configuration.

The installation contains the selected module headers, libraries, schema sources, and
CMake exports. Recording also installs its declared bundled dependencies and license notices.
The SDK and selected external dependencies remain prerequisites. Follow
[Using the installed package](installed.md) to build a consumer outside the checkout.

## Isolated pose source build

Keep the complete module directory, including `cmake`, `include`, `src`, `metadata.json`,
and `LICENSE.txt`. In an environment with installed SDK 5.1 and Eigen 3.3 or newer, run
from that isolated directory:

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/path/to/holoscan;/path/to/eigen" \
  -DHOLOSCAN_ROBOTICS_BUILD_SCHEMAS=OFF \
  -DHOLOSCAN_ROBOTICS_BUILD_ROS2=OFF \
  -DISAAC_BUILD_TESTS=OFF
cmake --build build --parallel
cmake --install build --prefix "$PWD/install" --component holoscan-robotics
```

Replace the dependency prefixes with their installed locations. This layout supports pose
tree only; schemas, ROS 2, recording, and module tests require repository files outside the
module. Leave all recording options disabled for this isolated build.
See [Source boundaries](source_boundaries.md) for dependency paths and downstream source
integration.

## Holoscan CLI entry point

Use the explicit CMake entry point above for this repository layout. With the pinned CLI
5.1.0, changing into `modules/robotics` and running `holoscan install holoscan-robotics` can
still select the enclosing repository. Its `MODULE_holoscan_robotics` flag does not enable
the root build's `ISAAC_BUILD_ROBOTICS_MODULE` option.

Forcing the module as the CLI container root also changes the build context and source
mount to that directory. The current repository Dockerfile and full module build need the
full checkout. A module-only container invocation is therefore not equivalent to the
supported workflow above. CLI `install` builds source and runs CMake installation; it is
not a binary package download. The CMake install and relocation checks do not validate
this module-root CLI workflow.
