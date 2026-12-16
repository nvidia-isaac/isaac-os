/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <cstdlib>

#include <holoscan/robotics/pose_tree/pose_tree.hpp>

int main() {
  namespace pose = holoscan::robotics::pose_tree;
  pose::PoseTree tree;
  if (!tree.init(8, 64, 256, 4, 16, 1, 8)) {
    return EXIT_FAILURE;
  }

  const auto world = tree.find_or_create_frame("world");
  const auto camera = tree.find_or_create_frame("camera");
  if (!world || !camera || !tree.create_edges(*world, *camera)) {
    return EXIT_FAILURE;
  }

  const auto start = pose::Pose3d::from_translation(pose::Vector3d(1.0, 0.0, 0.0));
  const auto finish = pose::Pose3d::from_translation(pose::Vector3d(3.0, 0.0, 0.0));
  if (!tree.set(*world, *camera, 1.0, start) || !tree.set(*world, *camera, 3.0, finish)) {
    return EXIT_FAILURE;
  }

  const auto midpoint = tree.get(*world, *camera, 2.0);
  return midpoint && std::abs(midpoint->translation.x() - 2.0) < 1e-9 ? EXIT_SUCCESS : EXIT_FAILURE;
}
