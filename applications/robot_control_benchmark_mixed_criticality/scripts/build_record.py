#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run an endpoint build and record its source, commands, log and installed executable."""

import argparse
import json
from pathlib import Path
import subprocess

from runtime_record import RUNTIME_PATH
from runtime_record import runtime_environment
from runtime_record import sha256
from runtime_record import verify_runtime

ARTIFACTS = ('source.patch', 'source-status.txt', 'build.log')


def parse_build_info(output):
    return dict(line.split('=', 1) for line in output.splitlines() if '=' in line)


def source_snapshot(repo):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=repo)

    revision = git('rev-parse', 'HEAD').decode().strip()
    status = git('status', '--porcelain=v1', '--untracked-files=all')
    diff_options = ('--binary', '--full-index', '--no-ext-diff', '--no-textconv')
    patches = [git('diff', *diff_options, 'HEAD', '--')]
    for name in git('ls-files', '-z', '--others', '--exclude-standard').split(b'\0'):
        if not name:
            continue
        diff = subprocess.run(
            ['git', 'diff', '--no-index', *diff_options, '--', '/dev/null', name],
            cwd=repo,
            stdout=subprocess.PIPE,
            check=False,
        )
        if diff.returncode not in (0, 1):
            diff.check_returncode()
        patches.append(diff.stdout)
    return revision, status, b''.join(patches)


def artifact_names(role):
    return (*ARTIFACTS, 'runtime.json') if role == 'controller' else ARTIFACTS


def read_record(directory, role):
    record = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if record.get('schema') not in (1, 2) or record.get('role') != role:
        raise ValueError(f'Invalid build record for the {role}.')
    if set(record['artifacts']) != set(artifact_names(role)):
        raise ValueError(
            f'Incomplete build record for the {role}. Rebuild and record the complete installation.'
        )
    for name, expected in record['artifacts'].items():
        if sha256(directory / name) != expected:
            raise ValueError(f'The {role} build artifact {name} has changed.')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=['controller', 'observer'], required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command or not args.binary.is_absolute():
        parser.error('Provide an absolute installed binary path and a build/install command.')
    repo = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip())
    output = args.output.resolve()
    if output.is_relative_to(repo):
        parser.error('Place the build record outside the source checkout.')
    if args.binary.exists() or args.binary.is_symlink():
        parser.error('Choose a new install path so the build cannot reuse an installed executable.')
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    revision, status, patch = source_snapshot(repo)
    (output / 'source.patch').write_bytes(patch)
    (output / 'source-status.txt').write_bytes(status)
    log_path = output / 'build.log'
    print(f'Build output is being saved to {log_path}', flush=True)
    with log_path.open('wb') as log:
        subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
    if source_snapshot(repo) != (revision, status, patch):
        raise RuntimeError('The checkout changed while building. Build again from stable sources.')
    binary_digest = sha256(args.binary)
    if args.role == 'controller':
        runtime_path = args.binary.parent.parent / RUNTIME_PATH
        if not runtime_path.is_file():
            raise ValueError(
                f'Controller runtime record is missing: {runtime_path}. '
                'Build with MIXED_CRITICALITY_INSTALL_RUNTIME=ON and install the complete prefix.'
            )
        runtime = runtime_path.read_bytes()
        verify_runtime(args.binary, json.loads(runtime))
        (output / 'runtime.json').write_bytes(runtime)
    info = parse_build_info(
        subprocess.check_output([args.binary, '--build-info'], text=True, env=runtime_environment())
    )
    if binary_digest != sha256(args.binary):
        raise RuntimeError('The installed executable changed while recording the build.')
    state = 'dirty' if status else 'clean'
    if (info.get('endpoint'), info.get('revision'), info.get('source_state')) != (
        args.role,
        revision,
        state,
    ):
        raise RuntimeError('The installed executable does not match the recorded source checkout.')
    record = {
        'schema': 2,
        'role': args.role,
        'source_revision': revision,
        'source_state': state,
        'command': command,
        'installed_binary': str(args.binary),
        'binary_sha256': binary_digest,
        'build_info': info,
        'artifacts': {name: sha256(output / name) for name in artifact_names(args.role)},
    }
    (output / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
