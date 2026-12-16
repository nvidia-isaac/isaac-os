# Installed package checks

Build the selected module components before running `robotics_installed_package`
with CTest. The test installs only the `holoscan-robotics` install component into
a directory below its own build directory, then renames that prefix.

Independent consumers compile and run against the relocated package. They cover
individual components, whole-module imports, both import orders, repeated
imports, and imports from sibling CMake directories. Pose and schema consumers
disable ROS package discovery. Optional ROS discovery must preserve required components
when ROS dependencies are unavailable, and recover when those dependencies become available.
Optional pose and schema imports similarly skip missing Eigen and recover on a later import.
Required components, including the schema prerequisite of required ROS, still reject missing Eigen.
Negative configure cases must reject an unknown required component, ROS when the installed
artifact did not build ROS, and required ROS or whole-package imports with missing ROS
dependencies. The schema consumer checks the relocated schema-source directory, generates a new
schema importing the installed math and joint schemas, and verifies a binary
round trip. When pose tree is built, the documented standalone example is also
copied, built, and run against the relocated installation.

The consumers use the real SDK and prerequisite packages selected for the module
build. They do not supply fake SDK targets. Public headers must compile without a
checkout include path or a language standard set by the consumer. The tests also
check installed development files, ELF dynamic paths when `readelf` is available,
target usage requirements, and compiler dependency records for producer source,
build, and old-prefix paths. The producer checkout stays mounted; the checks
detect source leaks without renaming it while
other tests or developers may be using it.

Logs and copied consumer projects remain under `installed-package-<config>` in
the test build directory. These checks validate the direct
`find_package(holoscan-robotics)` entry for SDK 5.1. SDK-side delegation through
`find_package(holoscan COMPONENTS robotics)` is not in the SDK 5.1 source.

## Isolated source consumer

Copy only `modules/robotics` to a separate directory, or obtain that subtree with a sparse
checkout. Configure the fixture against this isolated copy and an installed SDK:

```sh
cmake -S <module-copy>/tests/source_consumer -B build/source-consumer \
  -DROBOTICS_SOURCE_DIR=<module-copy> -DCMAKE_PREFIX_PATH=<sdk-prefix>
cmake --build build/source-consumer --parallel
ctest --test-dir build/source-consumer --output-on-failure --no-tests=error
```

The fixture adds the module as a subdirectory and defines its executable in the parent
project. It links `holoscan::robotics::pose_tree` and runs the public pose example, including
its interpolation check. Only pose tree is enabled; schemas, ROS 2, recording, and repository
unit tests require the full checkout. An isolated source build still needs the SDK's toolchain
and dependencies, including Eigen. It does not bundle those dependencies.
