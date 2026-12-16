#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Robotics metadata with the repository's pinned Holoscan CLI schemas."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import tomllib

from holoscan_cli.metadata.metadata_validator import validate_json
from holoscan_cli.metadata.utils import read_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = REPO_ROOT / 'modules' / 'robotics'


def check_cli_version() -> None:
    """Reject a different schema release instead of silently changing the contract."""
    with (REPO_ROOT / 'pyproject.toml').open('rb') as stream:
        dependencies = tomllib.load(stream)['project']['dependencies']
    cli_pins = [
        item.removeprefix('holoscan-cli==')
        for item in dependencies
        if item.startswith('holoscan-cli==')
    ]
    if len(cli_pins) != 1:
        raise ValueError(
            'The repository must pin one Holoscan CLI release for metadata validation.'
        )
    installed_version = version('holoscan-cli')
    if installed_version != cli_pins[0]:
        raise ValueError(
            f'Holoscan CLI {installed_version} does not match the repository pin {cli_pins[0]}. '
            'Update the metadata hook dependencies to use the repository pin.'
        )


def check_metadata(module_dir: Path) -> list[str]:
    """Check the module and its example descriptors without executing their commands."""
    descriptors = {module_dir / 'metadata.json': 'module'}
    # The P0 example descriptor must remain present. Include any additional
    # example descriptors so new examples cannot bypass the same schema gate.
    example_paths = {module_dir / 'examples' / 'pose_tree' / 'metadata.json'}
    example_paths.update((module_dir / 'examples').rglob('metadata.json'))
    descriptors.update((path, 'application') for path in sorted(example_paths))
    errors = []
    for path, envelope in descriptors.items():
        try:
            data = read_metadata(path)
            if not isinstance(data, dict) or not isinstance(data.get(envelope), dict):
                raise ValueError(f'Expected an object containing the {envelope} descriptor.')
            valid, detail = validate_json(
                data, 'modules' if envelope == 'module' else 'applications'
            )
            if not valid:
                errors.append(f'{path}: {detail}')
        except (OSError, ValueError, RecursionError) as error:
            errors.append(f'{path}: {error}')
    return errors


def main() -> int:
    """Return a failing exit status for any missing or invalid descriptor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module-dir', type=Path, default=MODULE_DIR)
    args = parser.parse_args()
    try:
        check_cli_version()
    except ValueError as error:
        print(f'Metadata validation cannot run: {error}', file=sys.stderr)
        return 1
    errors = check_metadata(args.module_dir)
    for detail in errors:
        print(f'Metadata validation failed: {detail}', file=sys.stderr)
    if errors:
        return 1
    print('Robotics module and example metadata match the pinned Holoscan CLI schemas.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
