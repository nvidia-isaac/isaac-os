#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise runtime installation with real ELF dependencies and no GPU hardware."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
# pylint: disable=wrong-import-position
from package_runtime import package_runtime
from runtime_record import verify_runtime

IMAGE = 'sha256:' + '1' * 64
TOOLS = ('cc', 'ldd', 'patchelf')


def clean_environment():
    """Keep executable discovery but remove inherited loader overrides."""
    return {key: value for key, value in os.environ.items() if not key.startswith('LD_')}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(all(shutil.which(tool) for tool in TOOLS), 'Requires cc, ldd and patchelf')
class RuntimeBundleTest(unittest.TestCase):
    """Validate transitive resolution after removing the build installation."""

    def setUp(self):
        # addCleanup also runs after setup failures and supports Python 3.10.
        # pylint: disable-next=consider-using-with
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sdk = self.root / 'build-sdk'
        self.sdk.mkdir()
        self.prefix = self.root / 'install'
        (self.prefix / 'bin').mkdir(parents=True)
        (self.prefix / 'lib').mkdir()
        self.binary = self.prefix / 'bin/controller'

    def compile(self, source, output, *arguments):
        subprocess.run(
            ['cc', '-x', 'c', '-', '-o', str(output), *arguments],
            input=source,
            text=True,
            check=True,
            capture_output=True,
            env=clean_environment(),
        )

    def fixture(self, dependency='libiceoryx2_ffi.so.0.9', *, absolute_dependency=False):
        leaf = self.sdk / (dependency if absolute_dependency else dependency + '.1')
        self.compile(
            'int runtime_value(void) { return 42; }',
            leaf,
            '-shared',
            '-fPIC',
            *([] if absolute_dependency else ['-Wl,-soname,' + dependency]),
        )
        if not absolute_dependency:
            (self.sdk / dependency).symlink_to(leaf.name)
        core = self.sdk / 'libholoscan_core.so.5.1.0'
        self.compile(
            'extern int runtime_value(void); '
            'int controller_value(void) { return runtime_value(); }',
            core,
            '-shared',
            '-fPIC',
            '-Wl,-soname,libholoscan_core.so.5',
            '-L' + str(self.sdk),
            '-Wl,' + str(leaf) if absolute_dependency else '-l:' + dependency,
            '-Wl,-rpath,' + str(self.sdk),
        )
        (self.sdk / 'libholoscan_core.so.5').symlink_to(core.name)
        self.compile(
            '#include <stdio.h>\nextern int controller_value(void); '
            'int main(void) { printf("%d\\n", controller_value()); return 0; }',
            self.binary,
            '-L' + str(self.sdk),
            '-l:libholoscan_core.so.5',
            '-Wl,-rpath,' + str(self.sdk),
        )
        return core, leaf

    def test_complete_bundle_runs_after_relocation_without_build_libraries(self):
        core, leaf = self.fixture()
        original = {path: digest(path) for path in (core, leaf)}
        with patch.dict(os.environ, clean_environment(), clear=True):
            manifest = package_runtime(self.binary, IMAGE)
        self.assertEqual({path: digest(path) for path in original}, original)
        self.assertEqual(manifest['schema'], 1)
        self.assertEqual(manifest['producer_image'], IMAGE)
        self.assertEqual(manifest['binary']['path'], 'bin/controller')
        self.assertEqual(manifest['binary']['sha256'], digest(self.binary))
        recorded = self.prefix / 'share/mixed-criticality/runtime.json'
        self.assertEqual(json.loads(recorded.read_text(encoding='utf-8')), manifest)
        for library in (core, leaf):
            path = 'lib/' + library.name
            self.assertEqual(manifest['libraries'][path]['sha256'], digest(self.prefix / path))
        self.assertEqual(
            manifest['symlinks']['lib/libholoscan_core.so.5'], 'libholoscan_core.so.5.1.0'
        )
        self.assertEqual(
            manifest['symlinks']['lib/libiceoryx2_ffi.so.0.9'], 'libiceoryx2_ffi.so.0.9.1'
        )
        self.assertFalse(any(path.startswith('lib/libc.so') for path in manifest['libraries']))

        relocated = self.root / 'deployed'
        self.prefix.rename(relocated)
        shutil.rmtree(self.sdk)
        result = subprocess.check_output(
            [relocated / 'bin/controller'], text=True, env=clean_environment()
        )
        self.assertEqual(result, '42\n')
        dependencies = subprocess.check_output(
            ['ldd', relocated / 'bin/controller'], text=True, env=clean_environment()
        )
        self.assertNotIn('not found', dependencies)
        self.assertNotIn(str(self.sdk), dependencies)
        verified = verify_runtime(relocated / 'bin/controller', manifest)
        self.assertEqual(verified['producer_image'], IMAGE)
        for soname in ('libholoscan_core.so.5', 'libiceoryx2_ffi.so.0.9'):
            self.assertEqual(
                Path(verified['libraries'][soname]['path']).resolve(),
                (relocated / 'lib' / soname).resolve(),
            )
            self.assertEqual(
                verified['libraries'][soname]['sha256'], digest(relocated / 'lib' / soname)
            )

    def test_absolute_dependency_without_soname_is_relocatable(self):
        core, leaf = self.fixture('libiceoryx2_ffi_c.so', absolute_dependency=True)
        original = {path: digest(path) for path in (core, leaf)}
        needed = subprocess.check_output(['patchelf', '--print-needed', core], text=True)
        self.assertIn(str(leaf), needed.splitlines())
        self.assertEqual(
            subprocess.check_output(['patchelf', '--print-soname', leaf], text=True).strip(), ''
        )
        manifest = package_runtime(self.binary, IMAGE)
        self.assertEqual({path: digest(path) for path in original}, original)
        needed = subprocess.check_output(
            ['patchelf', '--print-needed', self.prefix / 'lib' / core.name], text=True
        )
        self.assertIn(leaf.name, needed.splitlines())
        self.assertNotIn(str(self.sdk), needed)

        relocated = self.root / 'deployed'
        self.prefix.rename(relocated)
        shutil.rmtree(self.sdk)
        self.assertEqual(
            subprocess.check_output(
                [relocated / 'bin/controller'], text=True, env=clean_environment()
            ),
            '42\n',
        )
        verified = verify_runtime(relocated / 'bin/controller', manifest)
        self.assertEqual(
            Path(verified['libraries'][leaf.name]['path']).resolve(),
            (relocated / 'lib' / leaf.name).resolve(),
        )

    def test_changed_library_is_rejected_before_launch(self):
        core, _ = self.fixture()
        manifest = package_runtime(self.binary, IMAGE)
        installed = self.prefix / 'lib' / core.name
        installed.write_bytes(installed.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'runtime library.*has changed'):
            verify_runtime(self.binary, manifest)

    def test_wrong_loader_path_rejects_matching_library_outside_installation(self):
        self.fixture()
        manifest = package_runtime(self.binary, IMAGE)
        subprocess.run(
            ['patchelf', '--set-rpath', str(self.sdk) + ':$ORIGIN/../lib', str(self.binary)],
            check=True,
            capture_output=True,
            env=clean_environment(),
        )
        # Keep the file record accurate so the loader location check must reject it.
        manifest['binary']['sha256'] = digest(self.binary)
        with self.assertRaisesRegex(ValueError, 'must load libholoscan_core'):
            verify_runtime(self.binary, manifest)

    def test_library_link_cannot_escape_installation(self):
        core, _ = self.fixture()
        manifest = package_runtime(self.binary, IMAGE)
        link_name = 'lib/libholoscan_core.so.5'
        link = self.prefix / link_name
        target = os.path.relpath(core, link.parent)
        link.unlink()
        link.symlink_to(target)
        manifest['symlinks'][link_name] = target
        with self.assertRaisesRegex(
            ValueError, 'leaves the installation|Invalid runtime library link'
        ):
            verify_runtime(self.binary, manifest)

    def test_missing_transitive_sdk_dependency_prevents_runtime_record(self):
        _, leaf = self.fixture()
        leaf.unlink()
        original = digest(self.binary)
        with patch.dict(os.environ, clean_environment(), clear=True):
            with self.assertRaisesRegex(RuntimeError, 'libiceoryx2_ffi'):
                package_runtime(self.binary, IMAGE)
        self.assertEqual(digest(self.binary), original)
        self.assertFalse((self.prefix / 'share/mixed-criticality/runtime.json').exists())

    def test_unknown_dependency_requires_an_explicit_packaging_decision(self):
        self.fixture('libunreviewed_runtime.so.1')
        original = digest(self.binary)
        with patch.dict(os.environ, clean_environment(), clear=True):
            with self.assertRaisesRegex(RuntimeError, 'libunreviewed_runtime'):
                package_runtime(self.binary, IMAGE)
        self.assertEqual(digest(self.binary), original)
        self.assertFalse((self.prefix / 'share/mixed-criticality/runtime.json').exists())


if __name__ == '__main__':
    unittest.main()
