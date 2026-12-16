#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test required host readback and build identity without changing benchmark endpoints."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
# pylint: disable=wrong-import-position
from build_record import artifact_names
from build_record import read_record
from build_record import sha256
from campaign import verify_trial_builds
from host import endpoint_requirements
from host import kernel_requirements
from host import verification_status
from host_preflight import kernel_config_flags
from host_preflight import read_kernel_config


class KernelVerificationTest(unittest.TestCase):
    def test_effective_mask_must_include_every_configured_cpu(self):
        evidence = {
            'kernel_config': {'CONFIG_NO_HZ_FULL': 'y', 'CONFIG_RCU_NOCB_CPU': 'y'},
            'kernel_cmdline': 'nohz_full=8-9 rcu_nocbs=8-9 rcu_nocb_poll',
            'realtime_sysfs': '1',
        }
        with TemporaryDirectory() as temporary:
            mask = Path(temporary) / 'nohz_full'
            with (
                patch('host.kernel_evidence', return_value=evidence),
                patch('host.NOHZ_FULL_PATH', mask),
            ):
                self.assertEqual(
                    verification_status(kernel_requirements({8, 9}, True)), 'unverified'
                )
                for value, status in (('8-9', 'passed'), ('8', 'failed'), ('(null)', 'failed')):
                    mask.write_text(value, encoding='utf-8')
                    self.assertEqual(verification_status(kernel_requirements({8, 9}, True)), status)
                mask.write_text('8-9', encoding='utf-8')
                evidence['realtime_sysfs'] = '0'
                self.assertEqual(verification_status(kernel_requirements({8, 9}, True)), 'failed')
                self.assertEqual(verification_status(kernel_requirements({8, 9}, False)), 'passed')

    def test_af_xdp_kernel_support_is_required_only_on_the_controller(self):
        config = 'CONFIG_NO_HZ_FULL=y\nCONFIG_RCU_NOCB_CPU=y\nCONFIG_PREEMPT_RT=y\n'
        evidence = {
            'kernel_cmdline': 'nohz_full=8-9 rcu_nocbs=8-9 rcu_nocb_poll',
            'realtime_sysfs': '1',
        }
        with TemporaryDirectory() as temporary:
            mask = Path(temporary) / 'nohz_full'
            mask.write_text('8-9', encoding='utf-8')
            with (
                patch('host.kernel_evidence', return_value=evidence),
                patch('host.NOHZ_FULL_PATH', mask),
                patch('host.verify_isolation'),
                patch.object(Path, 'is_char_device', return_value=True),
            ):
                for option, status in (
                    ('CONFIG_XDP_SOCKETS=y', 'passed'),
                    ('# CONFIG_XDP_SOCKETS is not set', 'failed'),
                    ('', 'unverified'),
                ):
                    evidence['kernel_config'] = kernel_config_flags(config + option)
                    for controller in (True, False):
                        with self.subTest(option=option, controller=controller):
                            args = SimpleNamespace(
                                isolated_cpus='8-9',
                                housekeeping_cpus='0-7',
                                controller=controller,
                                require_preempt_rt=True,
                            )
                            report = endpoint_requirements(args)
                            self.assertEqual(report['require_af_xdp'], controller)
                            self.assertEqual(
                                verification_status(report), status if controller else 'passed'
                            )
                            if controller:
                                finding = report['checks']['CONFIG_XDP_SOCKETS']
                                self.assertEqual(finding['status'], status)
                                self.assertIn('CONFIG_XDP_SOCKETS=y', finding['reason'])
                            else:
                                self.assertNotIn('CONFIG_XDP_SOCKETS', report['checks'])

    def test_unreadable_kernel_configuration_does_not_mean_xdp_is_disabled(self):
        with (
            patch('host_preflight.gzip.open', side_effect=PermissionError('denied')),
            patch.object(Path, 'read_text', side_effect=PermissionError('denied')),
        ):
            source, config = read_kernel_config()
        self.assertIsNone(source)
        self.assertIsNone(kernel_config_flags(config)['CONFIG_XDP_SOCKETS'])
        with TemporaryDirectory() as temporary:
            mask = Path(temporary) / 'nohz_full'
            mask.write_text('8-9', encoding='utf-8')
            with (
                patch('host.kernel_evidence', side_effect=PermissionError('denied')),
                patch('host.NOHZ_FULL_PATH', mask),
            ):
                report = kernel_requirements({8, 9}, True, require_af_xdp=True)
        self.assertEqual(report['checks']['CONFIG_XDP_SOCKETS']['status'], 'unverified')
        self.assertEqual(verification_status(report), 'unverified')


class BuildVerificationTest(unittest.TestCase):
    def test_build_record_includes_shared_source_edits_and_detects_tampering(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / 'repo'
            repo.mkdir()

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=repo, stderr=subprocess.PIPE)

            git('init')
            shared = repo / 'common'
            shared.mkdir()
            tracked = shared / 'transport.cc'
            tracked.write_text('original\n', encoding='utf-8')
            git('add', '.')
            git(
                '-c',
                'user.name=Test',
                '-c',
                'user.email=test@example.invalid',
                'commit',
                '-m',
                'fixture',
            )
            commit = git('rev-parse', 'HEAD').decode().strip()
            tracked.write_text('edited\n', encoding='utf-8')
            (shared / 'workload.cc').write_text('untracked\n', encoding='utf-8')
            binary, artifacts = root / 'observer', root / 'record'
            build = (
                'printf "#!/bin/sh\\n" > "$1"; '
                'printf "echo endpoint=observer\\necho revision=%s\\n'
                'echo source_state=dirty\\n" "$2" '
                '>> "$1"; chmod +x "$1"; echo installed'
            )
            subprocess.run(
                [
                    sys.executable,
                    SCRIPTS / 'build_record.py',
                    '--role',
                    'observer',
                    '--binary',
                    binary,
                    '--output',
                    artifacts,
                    '--',
                    'sh',
                    '-ec',
                    build,
                    'test',
                    binary,
                    commit,
                ],
                cwd=repo,
                check=True,
                capture_output=True,
            )
            record = read_record(artifacts, 'observer')
            self.assertEqual(record['source_revision'], commit)
            self.assertEqual(record['binary_sha256'], sha256(binary))
            self.assertEqual(record['command'][2], build)
            source_patch = (artifacts / 'source.patch').read_text(encoding='utf-8')
            self.assertIn('+edited', source_patch)
            self.assertIn('+untracked', source_patch)
            with (artifacts / 'build.log').open('a', encoding='utf-8') as log:
                log.write('changed\n')
            with self.assertRaisesRegex(ValueError, 'build.log has changed'):
                read_record(artifacts, 'observer')

    def test_controller_record_requires_and_protects_runtime_artifact(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifacts = {}
            for name in artifact_names('controller'):
                path = directory / name
                path.write_text('{}', encoding='utf-8')
                artifacts[name] = sha256(path)
            record = {'schema': 2, 'role': 'controller', 'artifacts': artifacts}
            manifest = directory / 'manifest.json'
            manifest.write_text(json.dumps(record), encoding='utf-8')
            self.assertEqual(read_record(directory, 'controller'), record)
            (directory / 'runtime.json').write_text('{"changed": true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'runtime.json has changed'):
                read_record(directory, 'controller')
            del artifacts['runtime.json']
            manifest.write_text(json.dumps(record), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Rebuild and record the complete installation'):
                read_record(directory, 'controller')

    def test_replacement_after_start_marks_trial_failed(self):
        digest = '9' * 64
        roles = ('controller', 'observer')
        config = {role: {'binary_sha256': digest, 'binary': '/' + role} for role in roles}
        observed = [digest] * 3 + ['1' * 64]
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch('campaign.remote', side_effect=[f'{item}  /binary' for item in observed]):
                with self.assertRaisesRegex(RuntimeError, 'after the trial failed for observer'):
                    with verify_trial_builds(config, directory, roles):
                        self.assertTrue((directory / 'build-before.json').is_file())
            after = json.loads((directory / 'build-after.json').read_text(encoding='utf-8'))
            self.assertEqual(after['controller']['status'], 'passed')
            self.assertEqual(after['observer']['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
