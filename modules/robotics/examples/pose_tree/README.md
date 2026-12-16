# Installed pose-tree consumer

This finite program links the installed `holoscan::robotics::pose_tree` target.
It creates two frames, stores two transforms, and checks the interpolated translation.
It returns zero on success and a nonzero exit code on failure.

Build and install the Robotics module first, as described in the
[module README](../../README.md#consume-the-installed-package). Then configure this
example as its own CMake project. It uses `find_package`; it does not add the module
sources to its build.

From the Isaac OS repository root:

```sh
cmake -S modules/robotics/examples/pose_tree -B build/robotics-consumer \
  -DCMAKE_PREFIX_PATH="$PWD/install/robotics"
cmake --build build/robotics-consumer --parallel
./build/robotics-consumer/robotics_pose_tree_example
```

Retain the SDK's dependency prefixes in `CMAKE_PREFIX_PATH` if your environment
requires them.

## Holoscan CLI with SDK 5.1

These commands use the repository-pinned Holoscan CLI 5.1.0 with SDK 5.1.

The application metadata describes this standalone consumer. Use the example
directory as the CLI project root:

```sh
holoscan --project-root modules/robotics/examples/pose_tree list --json
holoscan --project-root modules/robotics/examples/pose_tree build \
  pose_tree --local \
  --configure-args="-Dholoscan-robotics_ROOT=$PWD/install/robotics"
holoscan --project-root modules/robotics/examples/pose_tree run \
  pose_tree --local --no-local-build
```

The package-specific root above selects the Robotics installation while the CLI sets its SDK
search path. Use the same SDK environment for both build and run. The metadata's minimum SDK
version is 5.1.0; its tested-version and platform lists are empty because the metadata does not
claim platform qualification.

The module does not register this example in `subprojects.applications`.
CLI 5.1.0 interprets those entries as application names for `APP_<name>` CMake flags,
not relative paths. Its default module search paths also omit `examples/`.
A module-root build configures the module's CMake project; this example must instead
configure against the previously installed package. Listing the module with
`--project-root modules/robotics` does not discover this installed-consumer application.
Module-root CLI integration is a separate follow-up.
