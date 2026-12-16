#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify a controller's installed runtime against its build-time record."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess

RUNTIME_PATH = Path('share/mixed-criticality/runtime.json')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_environment():
    """Check the installed runtime without temporary loader overrides."""
    return {key: value for key, value in os.environ.items() if not key.startswith('LD_')}


def installed_path(prefix, name, directory):
    relative = PurePosixPath(name)
    if len(relative.parts) != 2 or relative.parts[0] != directory or '..' in relative.parts:
        raise ValueError(f'Invalid installed runtime path: {name}.')
    path = prefix / relative
    if not path.resolve().is_relative_to(prefix.resolve()):
        raise ValueError(f'Installed runtime path leaves the installation: {name}.')
    return path


def resolved_libraries(output):
    if 'not found' in output:
        raise RuntimeError(
            'Runtime dependencies are missing. Complete the host installation.\n' + output
        )
    libraries = {}
    for line in output.splitlines():
        name, separator, rest = line.strip().partition(' => ')
        if separator:
            path = rest.rsplit(' (', 1)[0]
            if not Path(path).is_absolute():
                raise ValueError(f'Unable to resolve runtime library {name}: {rest}.')
            if name in libraries and libraries[name] != path:
                raise ValueError(f'Conflicting runtime library locations for {name}.')
            libraries[name] = path
    return libraries


def verify_runtime(binary, record):
    """Check installed files and the loader's actual resolution of bundled libraries."""
    if record.get('schema') != 1 or not re.fullmatch(
        r'sha256:[0-9a-f]{64}', record.get('producer_image', '')
    ):
        raise ValueError('The controller runtime record has no valid producer image identity.')
    prefix = binary.parent.parent
    expected_binary = installed_path(prefix, record['binary']['path'], 'bin')
    if expected_binary != binary or sha256(binary) != record['binary']['sha256']:
        raise ValueError('The installed controller differs from its runtime record. Reinstall it.')
    libraries = record['libraries']
    if not libraries:
        raise ValueError('The controller runtime record contains no bundled libraries.')
    for name, item in libraries.items():
        path = installed_path(prefix, name, 'lib')
        if path.is_symlink() or sha256(path) != item['sha256']:
            raise ValueError(f'The installed runtime library {path} has changed. Reinstall it.')
    for name, target in record['symlinks'].items():
        path = installed_path(prefix, name, 'lib')
        if PurePosixPath(target).name != target or 'lib/' + target not in libraries:
            raise ValueError(f'Invalid runtime library link target: {target}.')
        if not path.is_symlink() or os.readlink(path) != target:
            raise ValueError(
                f'The installed runtime library link {path} has changed. Reinstall it.'
            )
    dependencies = subprocess.check_output(
        ['ldd', str(binary)], text=True, env=runtime_environment()
    )
    resolved = resolved_libraries(dependencies)
    for name, item in libraries.items():
        soname = item['soname']
        actual = resolved.get(soname)
        expected = installed_path(prefix, name, 'lib').resolve()
        if actual is None or Path(actual).resolve() != expected:
            raise ValueError(
                f'The controller must load {soname} from {expected}, but resolves {actual}.'
            )
    return {
        'producer_image': record['producer_image'],
        'libraries': {
            name: {'path': path, 'sha256': sha256(Path(path))}
            for name, path in sorted(resolved.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--record-sha256', required=True)
    args = parser.parse_args()
    if sha256(args.record) != args.record_sha256:
        raise ValueError('The controller runtime record changed after it was collected.')
    record = json.loads(args.record.read_text(encoding='utf-8'))
    print(json.dumps(verify_runtime(args.binary, record), indent=2))


if __name__ == '__main__':
    main()
