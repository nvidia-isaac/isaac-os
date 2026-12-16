#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage the controller's SDK runtime from its build image into its install prefix."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile

# Keep this policy explicit. New dependency families need an installation decision,
# rather than silently copying system libraries or build-cache contents into the package.
BUNDLED_LIBRARY = re.compile(
    r'lib(?:holoscan[^/]*|holomq[^/]*|iceoryx2[^/]*|ethernet_[^/]*)\.so(?:\.[0-9]+)*'
)
HOST_LIBRARIES = frozenset(
    {
        'ld-linux-aarch64.so.1',
        'ld-linux-x86-64.so.2',
        'libanl.so.1',
        'libatomic.so.1',
        'libbpf.so.1',
        'libc.so.6',
        'libdl.so.2',
        'libelf.so.1',
        'libgcc_s.so.1',
        'libgomp.so.1',
        'libibverbs.so.1',
        'libm.so.6',
        'libmlx5.so.1',
        'libnl-3.so.200',
        'libnl-genl-3.so.200',
        'libnl-route-3.so.200',
        'libnuma.so.1',
        'libpthread.so.0',
        'libresolv.so.2',
        'librt.so.1',
        'libstdc++.so.6',
        'libutil.so.1',
        'libxdp.so.1',
        'libz.so.1',
        'libzstd.so.1',
    }
)
HOST_CUDA_LIBRARY = re.compile(
    r'lib(?:cuda|cudart|cublas|cublasLt|nvJitLink|nvrtc|nvrtc-builtins)\.so(?:\.[0-9]+)+'
)
IMAGE_ID = re.compile(r'sha256:[0-9a-f]{64}')


@dataclass
class Library:
    """A resolved library and the names needed to load its installed copy."""

    source: Path
    soname: str
    names: set[str]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command, *, env=None):
    result = subprocess.run(command, env=env, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f'Runtime packaging command failed: {command[0]} {command[-1]}. '
            f'{result.stderr.strip() or result.stdout.strip()}'
        )
    return result.stdout


def _dependencies(path, environment):
    """Read the complete linked dependency graph, including unresolved entries."""
    output = _run(['ldd', str(path)], env=environment)
    if (
        output.strip() == 'statically linked'
        and not _run(['patchelf', '--print-needed', str(path)]).strip()
    ):
        # A shared object can have no DT_NEEDED entries, even though it is not
        # a static archive. Validate that case using the ELF dynamic section.
        return {}
    dependencies = {}
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith(('linux-vdso.', 'linux-gate.')):
            continue
        missing = re.fullmatch(r'(\S+)\s+=>\s+not found', line)
        if missing:
            dependencies[missing[1]] = None
            continue
        resolved = re.fullmatch(r'(\S+)\s+=>\s+(/.+?)\s+\(0x[0-9a-fA-F]+\)', line)
        if resolved:
            dependencies[resolved[1]] = Path(resolved[2])
            continue
        loader = re.fullmatch(r'(/.+?)\s+\(0x[0-9a-fA-F]+\)', line)
        if loader:
            dependencies[Path(loader[1]).name] = Path(loader[1])
            continue
        raise RuntimeError(f'Cannot verify runtime dependencies for {path}: {line}')
    if not dependencies:
        raise RuntimeError(f'No shared-library dependencies were reported for {path}.')
    return dependencies


def _library(source, needed):
    real = source.resolve(strict=True)
    soname = _run(['patchelf', '--print-soname', str(real)]).strip() or needed
    names = {source.name, real.name, soname, needed}
    # Include the SDK's unversioned and versioned aliases without retaining absolute links.
    for candidate in source.parent.glob(source.name.split('.so', 1)[0] + '.so*'):
        if BUNDLED_LIBRARY.fullmatch(candidate.name) and candidate.resolve() == real:
            names.add(candidate.name)
    if any(Path(name).name != name or not BUNDLED_LIBRARY.fullmatch(name) for name in names):
        raise RuntimeError(f'The library has an unsupported runtime filename: {source}.')
    return Library(real, soname, names)


def _classify(name, path, host_dependencies):
    if path is None:
        if name == 'libcuda.so.1':
            # The build image need not have the target host's NVIDIA driver mounted.
            host_dependencies.add(name)
            return False
        raise RuntimeError(
            f'Required runtime library {name} was not found. '
            'Install the matching build-image dependencies before packaging.'
        )
    if BUNDLED_LIBRARY.fullmatch(name):
        return True
    if name in HOST_LIBRARIES or HOST_CUDA_LIBRARY.fullmatch(name):
        host_dependencies.add(name)
        return False
    raise RuntimeError(
        f'Runtime dependency {name} at {path} has no packaging policy. '
        'Review whether it belongs in the SDK bundle or is a required host package.'
    )


def _collect(binary, libdir):
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith('LD_') or key == 'LD_LIBRARY_PATH'
    }
    environment['LC_ALL'] = 'C'
    environment['LD_LIBRARY_PATH'] = str(libdir) + (
        ':' + environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else ''
    )
    libraries = {}
    host_dependencies = set()
    for name, path in _dependencies(binary, environment).items():
        if not _classify(name, path, host_dependencies):
            continue
        library = _library(path, name)
        if name.startswith('libethernet_') and library.source.parent != libdir:
            raise RuntimeError(
                f'The transport library {path} is outside the install prefix. '
                'Install the transport targets before packaging the controller.'
            )
        if library.source in libraries:
            libraries[library.source].names.update(library.names)
        else:
            libraries[library.source] = library
    return list(libraries.values()), host_dependencies


def _check_destinations(libraries, libdir):
    names = {}
    for library in libraries:
        for name in library.names:
            if name in names and names[name] != library.source:
                raise RuntimeError(f'Multiple runtime libraries require the filename {name}.')
            names[name] = library.source
            target = libdir / name
            if target.exists() or target.is_symlink():
                if not name.startswith('libethernet_') or target.resolve() != library.source:
                    raise RuntimeError(
                        f'Runtime library destination already exists: {target}. '
                        'Use a fresh installation prefix.'
                    )


def _patch_runtime(path, rpath, libraries):
    mode = stat.S_IMODE(path.stat().st_mode)
    path.chmod(mode | stat.S_IWUSR)
    try:
        by_source = {library.source: library.soname for library in libraries}
        for needed in _run(['patchelf', '--print-needed', str(path)]).splitlines():
            if not Path(needed).is_absolute():
                continue
            name = by_source.get(Path(needed).resolve())
            if name is None:
                raise RuntimeError(
                    f'The dependency {needed} uses an absolute path outside the SDK bundle. '
                    'Link host dependencies by library name before packaging.'
                )
            # SDK libraries without an ELF SONAME can produce absolute DT_NEEDED
            # entries. RPATH cannot redirect those, so normalize the staged copy.
            _run(['patchelf', '--replace-needed', needed, name, str(path)])
        _run(['patchelf', '--set-rpath', rpath, str(path)])
    finally:
        path.chmod(mode)


def _copy_libraries(libraries, libdir):
    for library in libraries:
        target = libdir / library.source.name
        shutil.copy2(library.source, target)
        _patch_runtime(target, '$ORIGIN', libraries)
        for name in sorted(library.names - {target.name}):
            (libdir / name).symlink_to(target.name)


def _verify_staged(binary, libdir, libraries, host_dependencies):
    environment = {key: value for key, value in os.environ.items() if not key.startswith('LD_')}
    environment['LC_ALL'] = 'C'
    roots = [binary, *(libdir / library.source.name for library in libraries)]
    for root in roots:
        for name, path in _dependencies(root, environment).items():
            if _classify(name, path, host_dependencies) and path.resolve().parent != libdir:
                raise RuntimeError(
                    f'The staged runtime still loads {name} from outside its installation: {path}. '
                    'Check the bundled library dependencies and runtime paths.'
                )


def _manifest(binary, libdir, libraries, image, host_dependencies):
    files = {}
    links = {}
    for library in libraries:
        path = libdir / library.source.name
        files['lib/' + path.name] = {'sha256': _sha256(path), 'soname': library.soname}
        for name in sorted(library.names - {path.name}):
            links['lib/' + name] = path.name
    return {
        'schema': 1,
        'producer_image': image,
        'binary': {'path': 'bin/' + binary.name, 'sha256': _sha256(binary)},
        'libraries': dict(sorted(files.items())),
        'symlinks': dict(sorted(links.items())),
        'host_dependencies': sorted(host_dependencies),
    }


def package_runtime(binary: Path, image: str) -> dict:
    """Install a relocatable SDK runtime and return its verified file manifest."""
    if not IMAGE_ID.fullmatch(image):
        raise ValueError(
            'Provide the producer image ID as sha256 followed by 64 lowercase hex digits.'
        )
    binary = Path(binary)
    if not binary.is_absolute() or binary.parent.name != 'bin' or not binary.is_file():
        raise RuntimeError(
            'Provide an installed controller executable at an absolute prefix/bin path.'
        )
    if binary != binary.resolve():
        raise RuntimeError(
            f'The executable or its installation path uses symbolic links: {binary}.'
        )
    prefix = binary.parent.parent
    libdir = prefix / 'lib'
    if libdir.is_symlink():
        raise RuntimeError(f'The runtime library directory must not be a symbolic link: {libdir}.')
    manifest_path = prefix / 'share' / 'mixed-criticality' / 'runtime.json'
    for parent in (prefix / 'share', manifest_path.parent):
        if parent.is_symlink():
            raise RuntimeError(f'The runtime manifest directory uses a symbolic link: {parent}.')
    if manifest_path.exists() or manifest_path.is_symlink():
        raise RuntimeError(
            f'A runtime manifest already exists at {manifest_path}. Use a fresh prefix.'
        )
    for tool in ('ldd', 'patchelf'):
        if shutil.which(tool) is None:
            raise RuntimeError(f'Runtime packaging requires {tool} in the build image.')
    libraries, host_dependencies = _collect(binary, libdir)
    _check_destinations(libraries, libdir)
    # Validate relocated copies first. A failed collection or loader check must not
    # modify the installed executable, its transport libraries, or the SDK sources.
    with tempfile.TemporaryDirectory(prefix='.runtime-', dir=prefix) as temporary:
        stage = Path(temporary)
        (stage / 'bin').mkdir()
        (stage / 'lib').mkdir()
        staged_binary = stage / 'bin' / binary.name
        shutil.copy2(binary, staged_binary)
        _patch_runtime(staged_binary, '$ORIGIN/../lib', libraries)
        _copy_libraries(libraries, stage / 'lib')
        _verify_staged(staged_binary, stage / 'lib', libraries, host_dependencies)
        manifest = _manifest(staged_binary, stage / 'lib', libraries, image, host_dependencies)
        libdir.mkdir(exist_ok=True)
        for source in sorted((stage / 'lib').iterdir()):
            source.replace(libdir / source.name)
        staged_binary.replace(binary)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_manifest = stage / 'runtime.json'
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        temporary_manifest.replace(manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    manifest = package_runtime(args.binary, args.image)
    count = len(manifest['libraries'])
    print(f'Installed and recorded {count} runtime libraries.')


if __name__ == '__main__':
    main()
