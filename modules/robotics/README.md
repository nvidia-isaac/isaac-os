# Holoscan Robotics

Holoscan Robotics provides C++ components for robotics applications: frame transforms,
typed sensor and control data, ROS 2 integration, and MCAP recording/replay. Applications
select the components they need. Source and installed builds use the same public headers
and CMake targets.

The module is developed in the Isaac OS repository. Its installed package can be consumed
by a separate CMake project without the Isaac OS source tree. It requires CMake 4 or newer,
C++20, and Holoscan SDK 5.1 or later in the 5.x series.

## Components and dependencies

| Component | Public target | Purpose | Dependencies |
| --- | --- | --- | --- |
| `pose_tree` | `holoscan::robotics::pose_tree` | Bounded transform history, interpolation, and frame lookup | Holoscan core and Eigen |
| `schemas` | `holoscan::robotics::schemas` and `holoscan::robotics::schemas::<group>` | Typed data in the `math`, `geometry`, `camera_info`, `joint`, `image`, and `wire` groups | Holoscan core/schema/sensor I/O, Eigen, FlatBuffers, and fmt for adapters |
| `ros2` | `holoscan::robotics::ros2` | ROS 2 topic and service integration with Holoscan graphs | Robotics schemas, Holoscan core/sensor I/O, fmt, ament, rclcpp, and geometry/nav/sensor messages; CUDA runtime and `cuda_buffer` when ROS CUDA support is enabled |
| `recording_schema` | `holoscan::robotics::recording_schema` | Shared TensorFrame wire format and helpers | Holoscan and FlatBuffers |
| `mcap_logger` | `holoscan::robotics::mcap_logger` | MCAP writing and live streaming | Recording schema, Holoscan, CUDA runtime, fmt, and bundled Foxglove SDK |
| `mcap_replayer` | `holoscan::robotics::mcap_replayer` | Typed MCAP replay | Recording schema, Holoscan, bundled MCAP headers, and system LZ4; no logger dependency |

Component selection controls Robotics dependencies. For example, a pose-only import does
not load Robotics schema or ROS 2 targets. The Holoscan SDK retains its own dependencies,
including CUDA.

## Build and install from the checkout

Follow [Develop Holoscan Robotics](docs/development.md) to enter the repository toolchain
container, select components, build, run tests, and install the package. The guide gives
separate configurations for pose and schemas, host ROS 2, ROS 2 CUDA support, and recording
with or without video codecs.

The default standalone CMake build enables pose tree, schemas, and their tests. ROS 2 is
opt-in. Recording and video codecs are also opt-in. Each build configuration installs only
the selected components and their declared bundled dependencies.

## Build pose tree from an isolated source tree

Pose tree also supports a checkout containing only `modules/robotics`, with installed SDK
and Eigen dependencies. See [Source boundaries](docs/source_boundaries.md) for the supported
source layouts and [the development guide](docs/development.md#isolated-pose-source-build)
for configure commands. Schemas, ROS 2, recording, and module tests currently require the full
checkout.

## Consume the installed package

Request the components your application uses:

```cmake
find_package(holoscan-robotics CONFIG REQUIRED COMPONENTS pose_tree)
add_executable(my_robot main.cc)
target_link_libraries(my_robot PRIVATE holoscan::robotics::pose_tree)
```

```cpp
#include <holoscan/robotics/pose_tree/pose_tree.hpp>

holoscan::robotics::pose_tree::PoseTree tree;
```

Add the module installation prefix to `CMAKE_PREFIX_PATH`, along with any prefixes needed
by the SDK and other dependencies. [Using the installed package](docs/installed.md) gives
a complete external consumer example, dependency requirements, and component discovery
behavior. The finite [pose-tree example](examples/pose_tree) also checks interpolation.

## Public API and compatibility

- Pose: include `<holoscan/robotics/pose_tree/pose_tree.hpp>` and use
  `holoscan::robotics::pose_tree`. See the [pose guide](docs/pose_tree.md).
- Schemas: include `<holoscan/robotics/schemas/geometry.hpp>` or the matching component header
  (`camera_info`, `image`, `joint`, `math`, or `wire`). Generated types retain their existing
  namespaces and wire identities. Native adapter include paths change; serialized field
  layouts and identifiers do not. Generated descriptor bytes can change with include metadata.
- ROS 2: include `<holoscan/robotics/ros2/ros2_bridge.h>` and use
  `holoscan::robotics::ros2`. See the [bridge guide](src/ros2/README.md) for lifecycle, clocks,
  memory ownership, and supported conversions. Converter specializations remain in
  `isaac::os::ros2_bridge`; the public aliases do not define a new specialization namespace.

Recording uses `<holoscan/robotics/recording/mcap_logger/mcap_logger.h>` and
`<holoscan/robotics/recording/mcap_replayer/mcap_replayer.h>`. Existing
`isaac::os::mcap_logger` and `isaac::os::mcap_replayer` namespaces remain unchanged.
The viewer extension is a separate artifact; see [recording and Foxglove](docs/recording.md).

Source and installed consumers use the same `<holoscan/robotics/...>` headers and
`holoscan::robotics::*` targets. Replace previous common-library includes and target aliases
with these interfaces. Module targets expose their include directories without the checkout
root. Installed `detail/` headers complete public type definitions; they are not a stable
extension API.

The development version is `0.1.0`, with shared-library SONAME version `0`. There is no
released ABI promise. Rebuild the module and its consumers together when sources or
dependencies change.
