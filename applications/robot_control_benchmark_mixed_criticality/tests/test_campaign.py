#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check CPU stress and endpoint cleanup without contacting a machine."""

from copy import deepcopy
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
# pylint: disable=wrong-import-position
from campaign import check_privileges
from campaign import main
from campaign import review_summary
from campaign import run_profile
from campaign import stop
from campaign import validate_stress_interval
from campaign import wait_for_observer
from host import restore_irq_scheduler
from launch import stop_group


class PrivilegePreflightTest(unittest.TestCase):
    """Fail before staging or tuning when either host denies access."""

    def config(self):
        return json.loads((Path(__file__).resolve().parents[1] / 'config/example.json').read_text())

    def test_checks_both_hosts_and_reports_denied_command(self):
        config = self.config()

        def probe(endpoint, _command):
            if endpoint is config['observer']:
                raise RuntimeError('sudo: a password is required')
            return ''

        with patch('campaign.remote', side_effect=probe) as remote:
            with self.assertRaisesRegex(RuntimeError, 'Observer.*sudo'):
                check_privileges(config)
        self.assertEqual(remote.call_count, 6)

    def test_denial_prevents_staging_setup_and_workloads(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / 'hosts.json'
            config.write_text(json.dumps(self.config()))
            output = Path(directory) / 'output'
            with (
                patch('sys.argv', ['campaign', '--config', str(config), '--output', str(output)]),
                patch('campaign.remote', side_effect=RuntimeError('sudo: a password is required')),
                patch('campaign.subprocess.run') as process,
                patch('campaign.host') as host,
                patch('campaign.profile_load') as profile,
            ):
                with self.assertRaisesRegex(RuntimeError, 'No benchmark host settings'):
                    main()
            process.assert_not_called()
            host.assert_not_called()
            profile.assert_not_called()
            self.assertFalse(output.exists())

    def test_config_only_does_not_contact_hosts(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / 'hosts.json'
            config.write_text(json.dumps(self.config()))
            with (
                patch(
                    'sys.argv',
                    ['campaign', '--config', str(config), '--output', directory, '--check-config'],
                ),
                patch('campaign.remote') as remote,
            ):
                main()
            remote.assert_not_called()


class ResultAcceptanceTest(unittest.TestCase):
    """Distinguish missing replies under contention from measurement failures."""

    def test_timestamp_and_completion_checks_can_fail_a_case_with_valid_samples(self):
        observer = {'tx_completion_errors': 0, 'pending_tx_completions': 0}
        summary = {
            'counters': {'controller': {}, 'observer': observer},
            'delivery': {'scheduled': 5000, 'unanswered': 12, 'missing_hw_pairs': 0},
            'latency': {'external': {'n': 4500}, 'controller': {'n': 4500}},
        }
        review_summary(summary, seconds=5)
        summary['delivery']['missing_hw_pairs'] = 1
        with self.assertRaisesRegex(RuntimeError, 'without paired hardware timestamps'):
            review_summary(summary, seconds=5)
        summary['delivery']['missing_hw_pairs'] = 0
        observer['tx_completion_errors'] = 1
        with self.assertRaisesRegex(RuntimeError, 'transmit completion errors'):
            review_summary(summary, seconds=5)
        observer['tx_completion_errors'] = 0
        observer['pending_tx_completions'] = 1
        with self.assertRaisesRegex(RuntimeError, r'pending transmit completions \(1\)'):
            review_summary(summary, seconds=5)
        del observer['pending_tx_completions']
        with self.assertRaisesRegex(RuntimeError, 'did not report'):
            review_summary(summary, seconds=5)

    def test_baseline_trim_fits_the_shortened_profile(self):
        config = {
            'experiment': {'seconds': 1000, 'execution_trim': 4000, 'load_cpu': 12, 'load_sms': 8},
            'controller': {
                'ssh': 'controller',
                'workdir': '/bench',
                'binary': '/bench/controller',
                'interface': 'eth1',
                'housekeeping_cpu': 0,
                'test_address': '198.18.0.1/24',
                'mac': '02:00:00:00:00:01',
            },
            'observer': {'test_address': '198.18.0.2/24', 'mac': '02:00:00:00:00:02'},
        }
        process = Mock(returncode=0)
        with (
            TemporaryDirectory() as directory,
            patch('campaign.remote'),
            patch('campaign.start', return_value=(None, process)),
            patch('campaign.stop'),
            patch('campaign.subprocess.run'),
        ):
            run_profile(config, Path(directory))
            record = json.loads((Path(directory) / 'config.json').read_text())
        self.assertEqual(record, {'seconds': 300, 'trim_each_end': 975})


class IrqCleanupTest(unittest.TestCase):
    def test_restore_requires_the_same_boot_and_thread_birth_time(self):
        prior = {'boot_id': 'boot', 'start_ticks': 200, 'policy': 0, 'priority': 0}
        with (
            patch('host.process_stat', return_value=('S', 0, 0, 201)) as stat,
            patch('host.os.sched_setscheduler') as restore,
        ):
            restore_irq_scheduler('123', prior, 'other-boot')
            stat.assert_not_called()
            restore_irq_scheduler('123', prior, 'boot')
            restore.assert_not_called()
            stat.return_value = ('S', 0, 0, 200)
            restore_irq_scheduler('123', prior, 'boot')
            restore.assert_called_once_with(123, 0, (0,))


class StressAcceptanceTest(unittest.TestCase):
    """Require stable worker identity, correct placement and measurable CPU progress."""

    def setUp(self):
        self.before = {
            'parent': 100,
            'clock_ticks_per_second': 100,
            'workers': [
                {
                    'cpu': 8,
                    'pid': 102,
                    'supervisor': 101,
                    'start_ticks': 1,
                    'cpu_ticks': 10,
                    'tid': 102,
                    'accounting_source': 'proc_task_schedstat',
                    'runtime_ns': 100_000_000,
                    'sample_monotonic_ns': 1_000_000_000,
                    'affinity': [8],
                    'policy': 0,
                    'nice': 0,
                }
            ],
        }
        self.after = deepcopy(self.before)
        self.after['workers'][0]['cpu_ticks'] = 30
        self.after['workers'][0]['runtime_ns'] = 300_000_000
        self.after['workers'][0]['sample_monotonic_ns'] = 2_000_000_000

    def test_healthy_workers_have_cpu_deltas(self):
        self.assertEqual(validate_stress_interval(self.before, self.after)[0]['cpu_seconds'], 0.2)

    def test_unhealthy_evidence_is_rejected(self):
        for key, value in [
            ('pid', 999),
            ('start_ticks', 999),
            ('runtime_ns', 100_000_000),
            ('runtime_ns', 99_000_000),
            ('runtime_ns', None),
            ('tid', 999),
            ('affinity', [9]),
            ('policy', 1),
            ('nice', 5),
        ]:
            with self.subTest(key=key):
                changed = deepcopy(self.after)
                changed['workers'][0][key] = value
                with self.assertRaises(RuntimeError):
                    validate_stress_interval(self.before, changed)
        for workers in [[], [{**self.after['workers'][0], 'cpu': 9}], self.after['workers'] * 2]:
            changed = {**self.after, 'workers': workers}
            with self.assertRaises(RuntimeError):
                validate_stress_interval(self.before, changed)

    def test_subtick_and_multisecond_runtime(self):
        for delta in (224_000, 286_000, 253_000, 4_336_000_000):
            with self.subTest(delta=delta):
                self.after['workers'][0]['cpu_ticks'] = 10
                self.after['workers'][0]['runtime_ns'] = 100_000_000 + delta
                row = validate_stress_interval(self.before, self.after)[0]
                self.assertEqual(row['runtime_delta_ns'], delta)
                self.assertTrue(row['valid'])
                self.assertEqual(row['cpu_utilization_percent'], delta / 10_000_000)

    def test_missing_runtime_is_a_measurement_error(self):
        for side in ('before', 'after'):
            for key in ('runtime_ns', 'accounting_source', 'tid'):
                with self.subTest(side=side, key=key):
                    before, after = deepcopy(self.before), deepcopy(self.after)
                    changed = before if side == 'before' else after
                    del changed['workers'][0][key]
                    rows = []
                    with self.assertRaisesRegex(RuntimeError, 'measurement is missing or invalid'):
                        validate_stress_interval(before, after, rows)
                    self.assertEqual(len(rows), 1)
                    self.assertFalse(rows[0]['valid'])
                    self.assertIsNone(rows[0]['runtime_delta_ns'])

    def test_one_zero_worker_fails_and_retains_diagnostics(self):
        for snapshot in (self.before, self.after):
            snapshot['workers'].append({**self.before['workers'][0], 'cpu': 13, 'affinity': [13]})
        rows = []
        with self.assertRaisesRegex(RuntimeError, 'CPU 13'):
            validate_stress_interval(self.before, self.after, rows)
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[1]['valid'])

    def test_invalid_worker_retains_diagnostics_and_checks_later_workers(self):
        for snapshot in (self.before, self.after):
            worker = snapshot['workers'][0]
            snapshot['workers'].extend(
                {**worker, 'cpu': cpu, 'affinity': [cpu], 'pid': pid, 'tid': pid}
                for cpu, pid in ((12, 103), (13, 104))
            )
        invalid_fields = [
            ('pid', 999, 'replaced'),
            ('supervisor', 999, 'replaced'),
            ('start_ticks', 999, 'replaced'),
            ('affinity', [9], 'placement or priority changed'),
            ('policy', 1, 'placement or priority changed'),
            ('nice', 5, 'placement or priority changed'),
            ('runtime_ns', None, 'measurement is missing or invalid'),
            ('runtime_ns', -1, 'measurement is missing or invalid'),
            ('runtime_ns', True, 'measurement is missing or invalid'),
            ('runtime_ns', '100', 'measurement is missing or invalid'),
            ('accounting_source', 'ticks', 'measurement is missing or invalid'),
            ('tid', 999, 'measurement is missing or invalid'),
        ]
        for side in ('before', 'after'):
            for key, value, error in invalid_fields:
                with self.subTest(side=side, key=key, value=value):
                    before, after = deepcopy(self.before), deepcopy(self.after)
                    changed = before if side == 'before' else after
                    changed['workers'][1][key] = value
                    rows = []
                    with self.assertRaisesRegex(RuntimeError, error):
                        validate_stress_interval(before, after, rows)
                    self.assertEqual([row['cpu'] for row in rows], [8, 12, 13])
                    self.assertEqual([row['valid'] for row in rows], [True, False, True])
                    self.assertIn(error, rows[1]['error'])
                    self.assertIsNone(rows[1]['runtime_delta_ns'])
                    self.assertIsNone(rows[1]['cpu_utilization_percent'])
                    self.assertEqual(rows[2]['runtime_delta_ns'], 200_000_000)

    def test_multiple_failed_workers_are_reported_together(self):
        self.after['workers'][0]['pid'] = 999
        for snapshot in (self.before, self.after):
            snapshot['workers'].append({**self.before['workers'][0], 'cpu': 13, 'affinity': [13]})
        rows = []
        with self.assertRaisesRegex(
            RuntimeError, 'CPU 8:.*replaced.*CPU 13:.*No CPU-time progress'
        ):
            validate_stress_interval(self.before, self.after, rows)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row['valid'] for row in rows))
        self.assertIsNone(rows[0]['runtime_delta_ns'])
        self.assertEqual(rows[1]['runtime_delta_ns'], 0)

    def test_early_supervisor_exit_rejects_case(self):
        for status in [0, 1]:
            with self.subTest(status=status):
                observer, stress = Mock(), Mock()
                stress.poll.return_value = status
                with self.assertRaisesRegex(RuntimeError, 'CPU stress stopped'):
                    wait_for_observer((None, observer), (None, stress), 10)
                observer.wait.assert_not_called()


class EndpointCleanupTest(unittest.TestCase):
    """Authenticate cleanup with the remote launcher even after SSH has exited."""

    def test_disconnected_ssh_still_checks_each_owned_remote_group(self):
        for role in ('controller', 'observer', 'stress'):
            with self.subTest(role=role), patch('campaign.remote') as remote:
                endpoint = {'workdir': '/benchmark'}
                process = Mock(spec=subprocess.Popen)
                # The SSH client has already exited with a transport failure.
                process.returncode = 255
                process.stdin = Mock()
                pidfile = f'/benchmark/trial/{role}.pid'
                log = Mock()
                stop((endpoint, process, log, pidfile))
                remote.assert_called_once_with(
                    endpoint,
                    [
                        'sudo',
                        '-n',
                        'python3',
                        '/benchmark/scripts/launch.py',
                        '--pid-file',
                        pidfile,
                        '--stop',
                    ],
                    timeout=35,
                )
                log.close.assert_called_once()
                self.assertNotIn('shutdown_unconfirmed', endpoint)

    def test_unreachable_endpoint_defers_restore(self):
        endpoint = {'workdir': '/benchmark'}
        process = Mock()
        with patch('campaign.remote', side_effect=RuntimeError('SSH connection lost')):
            with self.assertRaisesRegex(RuntimeError, 'Could not confirm remote shutdown'):
                stop((endpoint, process, Mock(), '/benchmark/trial/controller.pid'))
        self.assertTrue(endpoint['shutdown_unconfirmed'])

    def test_cooperative_stop_signals_supervisor_before_workers(self):
        owner = {'pid': 123, 'start_ticks': 200}
        with (
            patch('launch.group_active', side_effect=[True, False]),
            patch('launch.process_stat', return_value=('S', 123, 123, 200)),
            patch('launch.os.kill') as stop_leader,
            patch('launch.os.killpg') as stop_group_members,
        ):
            stop_group(owner)
        stop_leader.assert_called_once_with(123, signal.SIGINT)
        stop_group_members.assert_not_called()


if __name__ == '__main__':
    unittest.main()
