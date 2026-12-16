# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real Holoscan schemas, including the nested example boundary."""

from collections.abc import Iterator
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools.lint import check_robotics_metadata as checker


@contextlib.contextmanager
def temporary_directory() -> Iterator[Path]:
    """Keep temporary files alive until the test case runs its cleanup stack."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


class RoboticsMetadataTest(unittest.TestCase):
    """Invalid metadata must fail before it reaches module consumers."""

    def setUp(self):
        temporary = self.enterContext(temporary_directory())
        self.module = temporary / 'robotics'
        self.module.mkdir()
        self.example = self.module / 'examples' / 'pose_tree'
        self.example.mkdir(parents=True)
        shutil.copyfile(checker.MODULE_DIR / 'metadata.json', self.module / 'metadata.json')
        shutil.copyfile(
            checker.MODULE_DIR / 'examples' / 'pose_tree' / 'metadata.json',
            self.example / 'metadata.json',
        )

    def assert_invalid_version(self, path, envelope):
        """Use valid JSON with an invalid field type to require schema validation."""
        descriptor = json.loads(path.read_text())
        descriptor[envelope]['version'] = 42
        path.write_text(json.dumps(descriptor))
        errors = checker.check_metadata(self.module)
        self.assertTrue(errors)
        self.assertIn(str(path), '\n'.join(errors))
        self.assertIn("42 is not of type 'string'", '\n'.join(errors))
        output = io.StringIO()
        with patch('sys.argv', ['check', '--module-dir', str(self.module)]):
            with contextlib.redirect_stderr(output):
                self.assertEqual(checker.main(), 1)
        self.assertIn(str(path), output.getvalue())

    def test_current_module_and_example_pass(self):
        checker.check_cli_version()
        self.assertEqual(checker.check_metadata(checker.MODULE_DIR), [])

    def test_invalid_module_field_fails(self):
        self.assert_invalid_version(self.module / 'metadata.json', 'module')

    def test_invalid_nested_application_field_fails(self):
        self.assert_invalid_version(self.example / 'metadata.json', 'application')

    def test_additional_example_is_checked(self):
        nested = self.module / 'examples' / 'nested' / 'new_example'
        nested.mkdir(parents=True)
        path = nested / 'metadata.json'
        shutil.copyfile(self.example / 'metadata.json', path)
        self.assert_invalid_version(path, 'application')

    def test_missing_required_example_fails(self):
        path = self.example / 'metadata.json'
        path.unlink()
        self.assertIn(str(path), '\n'.join(checker.check_metadata(self.module)))

    def test_wrong_example_envelope_fails(self):
        path = self.example / 'metadata.json'
        shutil.copyfile(self.module / 'metadata.json', path)
        self.assertIn('application descriptor', '\n'.join(checker.check_metadata(self.module)))

    def test_malformed_json_returns_failure_exit_status(self):
        path = self.module / 'metadata.json'
        path.write_text('{')
        output = io.StringIO()
        with patch('sys.argv', ['check', '--module-dir', str(self.module)]):
            with contextlib.redirect_stderr(output):
                self.assertEqual(checker.main(), 1)
        self.assertIn(str(path), output.getvalue())

    def test_cli_version_mismatch_fails(self):
        with patch.object(checker, 'version', return_value='99.0.0'):
            with self.assertRaisesRegex(ValueError, 'does not match the repository pin'):
                checker.check_cli_version()


if __name__ == '__main__':
    unittest.main()
