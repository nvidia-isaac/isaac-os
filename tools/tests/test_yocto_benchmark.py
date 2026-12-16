#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native benchmark supervision and evidence without target hardware."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# pylint: disable=wrong-import-position
from tools.benchmarks import robot_control_results as results
from tools.benchmarks import yocto_benchmark as bench

# pylint: enable=wrong-import-position


class YoctoBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    @staticmethod
    def robot_fixture(directory, samples=1000):
        """Write observations with exact known durations and a matching summary."""
        row = (
            f'BENCHCSV,cpu-clean-trial-1,clean,1000,137,{samples},3,3,3,'
            f'{samples},1,1,1,{samples - 1},503,503,503,{samples},2,2,2,'
            f'{samples - 1},1000,1000,1000,0,0,0,bench-latency/v6'
        )
        with (directory / 'observations.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(results.OBSERVATION_FIELDS)
            for index in range(samples):
                scheduled = 1000000000 + index * 1000000
                writer.writerow(
                    [
                        'bench-observations/v3',
                        index,
                        index,
                        scheduled,
                        scheduled + 1000,
                        scheduled + 3000,
                        2000,
                        1000,
                        3000,
                        '' if index == 0 else 1000000,
                        0,
                        0,
                        0,
                        scheduled - 500000,
                        scheduled + 1500,
                        index,
                        int(index != 0),
                        503000,
                    ]
                )
        (directory / 'application.log').write_text(row + '\n')
        return row

    def test_public_validator_checks_raw_observations(self):
        self.robot_fixture(self.root)
        results.validate_run(
            self.root / 'application.log',
            self.root / 'observations.csv',
            'cpu-clean-trial-1',
            1000,
            require_clean=True,
        )
        raw = (self.root / 'observations.csv').read_text()
        (self.root / 'observations.csv').write_text(
            raw.replace(',2000,1000,3000,', ',1999,1000,3000,', 1)
        )
        with self.assertRaises(ValueError):
            results.validate_run(
                self.root / 'application.log',
                self.root / 'observations.csv',
                'cpu-clean-trial-1',
                1000,
                require_clean=True,
            )

    def test_robot_validation_rejects_zero_target_responses(self):
        fields = next(csv.reader([self.robot_fixture(self.root)]))
        fields[13:17] = ['0', '', '', '']
        with (self.root / 'application.log').open('w', newline='') as handle:
            csv.writer(handle).writerow(fields)
        path = self.root / 'observations.csv'
        with path.open(newline='') as handle:
            rows = list(csv.reader(handle))
        for row in rows[1:]:
            row[13:18] = [''] * 5
        with path.open('w', newline='') as handle:
            csv.writer(handle).writerows(rows)
        with self.assertRaisesRegex(ValueError, 'no target-response samples'):
            bench.validate_robot(self.root, {'seconds': 1})
        self.assertFalse((self.root / 'validation.json').exists())
        self.assertFalse((self.root / 'result.benchcsv').exists())

    def test_robot_validation_prints_all_five_distributions(self):
        self.robot_fixture(self.root)
        output = io.StringIO()
        with redirect_stdout(output):
            bench.validate_robot(self.root, {'seconds': 1})
        lines = output.getvalue().splitlines()
        self.assertIn('P99.99 (us)', lines[0])
        expected = (
            ('Scheduled activation -> command completion', '1000', '3.00'),
            ('Scheduled activation -> joint-read callback', '1000', '1.00'),
            ('Target produced -> first command completion', '999', '503.00'),
            ('Joint-read callback -> command completion', '1000', '2.00'),
            ('Joint-read callback interval', '999', '1000.00'),
        )
        for line, (label, count, value) in zip(lines[1:6], expected):
            self.assertEqual(line.split(), [*label.split(), count, value, value, value])
        self.assertEqual(
            lines[6],
            'Validation passed: 1000 control samples; zero late, coalesced, or dropped ticks.',
        )

    def test_robot_table_prints_na_for_an_empty_distribution(self):
        row = next(csv.reader([self.robot_fixture(self.root)]))
        row[13:17] = ['0', '', '', '']
        output = io.StringIO()
        with redirect_stdout(output):
            bench.print_robot_results(results.parse_result(row, 'fixture'))
        target_line = output.getvalue().splitlines()[3]
        self.assertEqual(target_line.split()[-4:], ['0', 'N/A', 'N/A', 'N/A'])

    def test_robot_success_runs_real_commands_and_validates_raw_data(self):
        template = self.root / 'template'
        template.mkdir()
        row = self.robot_fixture(template)
        app = self.root / 'app'
        (app / 'bin').mkdir(parents=True)
        binary = app / 'bin/robot_control_benchmark'
        observation_path = template / 'observations.csv'
        binary.write_text(
            f'#!{sys.executable}\n'
            + 'import sys, shutil\n'
            + 'if "--samples=200" in sys.argv: raise SystemExit(0)\n'
            + 'out=next(a.split("=",1)[1] for a in sys.argv\n'
            + '    if a.startswith("--raw-observations-file="))\n'
            + f'shutil.copyfile({str(observation_path)!r},out)\n'
            + f'print({row!r})\n'
        )
        binary.chmod(0o755)
        preflight = self.root / 'preflight.py'
        preflight.write_text('print("Fixture preflight passed.")\n')
        outputs = self.root / 'results'
        options = bench.parser().parse_args(
            ['run', 'robot-control', '--seconds', '1', '--results-root', str(outputs)]
        )
        monitors = []

        def start_monitor(supervisor, directory):
            supervisor.monitor = supervisor.start(['sleep', '60'], directory / 'monitor.log', app)
            monitors.append(supervisor.monitor)

        with (
            mock.patch.object(bench, 'APP_ROOT', app),
            mock.patch.object(bench, 'check_target'),
            mock.patch.object(bench, 'collect_identity', return_value={}),
            mock.patch.object(bench, 'snapshot'),
            mock.patch.object(bench, 'support_file', return_value=preflight),
            mock.patch.object(bench.Supervisor, 'start_monitor', start_monitor),
        ):
            directory = bench.run_benchmark(options)
        state = json.loads((directory / 'status.json').read_text())
        self.assertEqual(state['state'], 'passed')
        self.assertEqual(state['validation_status'], 0)
        self.assertEqual(state['capture_status'], 0)
        self.assertEqual(json.loads((directory / 'validation.json').read_text())['samples'], 1000)
        self.assertIsNotNone(monitors[0].poll())

    def test_gr00t_capture_requires_later_analysis(self):
        options = bench.parser().parse_args(['run', 'gr00t-wbc', '--results-root', str(self.root)])

        def command(*args, **_kwargs):
            if args[1].name == 'application.log':
                (args[1].parent / 'profile.qdstrm').write_bytes(b'fixture capture')
            return 0

        with (
            mock.patch.object(bench, 'check_target'),
            mock.patch.object(bench, 'collect_identity', return_value={}),
            mock.patch.object(bench, 'snapshot'),
            mock.patch.object(bench.Supervisor, 'start_monitor'),
            mock.patch.object(bench.Supervisor, 'run', side_effect=command),
        ):
            directory = bench.run_benchmark(options)
        state = json.loads((directory / 'status.json').read_text())
        self.assertEqual(state['state'], 'captured')
        self.assertEqual(state['capture_status'], 0)
        self.assertIsNone(state['validation_status'])

    def test_gr00t_missing_capture_is_not_a_pass(self):
        options = bench.parser().parse_args(['run', 'gr00t-wbc', '--results-root', str(self.root)])
        with (
            mock.patch.object(bench, 'check_target'),
            mock.patch.object(bench, 'collect_identity', return_value={}),
            mock.patch.object(bench, 'snapshot'),
            mock.patch.object(bench.Supervisor, 'start_monitor'),
            mock.patch.object(bench.Supervisor, 'run', return_value=0),
        ):
            with self.assertRaises(ValueError):
                bench.run_benchmark(options)
        state = json.loads((next(self.root.iterdir()) / 'status.json').read_text())
        self.assertEqual(state['state'], 'failed')
        self.assertNotEqual(state['validation_status'], 0)

    def test_target_check_rejects_volatile_storage_and_low_disk(self):
        filesystem = json.dumps({'filesystems': [{'fstype': 'tmpfs'}]})
        with (
            mock.patch.object(bench.os, 'geteuid', return_value=0),
            mock.patch.object(bench.shutil, 'which', return_value='/fixture/tool'),
            mock.patch.object(bench.subprocess, 'check_output', return_value=filesystem),
        ):
            with self.assertRaisesRegex(ValueError, 'persistent'):
                bench.check_target(self.root, 900)
        with (
            mock.patch.object(bench.os, 'geteuid', return_value=0),
            mock.patch.object(bench.shutil, 'which', return_value='/fixture/tool'),
            mock.patch.object(
                bench.subprocess, 'check_output', return_value=filesystem.replace('tmpfs', 'ext4')
            ),
            mock.patch.object(bench.shutil, 'disk_usage', return_value=mock.Mock(free=0)),
        ):
            with self.assertRaisesRegex(ValueError, 'free'):
                bench.check_target(self.root, 900)

    def test_captured_tools_run_without_the_source_checkout(self):
        app = self.root / 'app'
        binary = app / 'bin/robot_control_benchmark'
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'fixture binary')
        configuration = app / bench.CONFIGS['robot-control'][0]
        configuration.parent.mkdir(parents=True)
        configuration.write_text('fixture: configuration\n')
        directory = self.root / 'result'
        directory.mkdir()
        original_copy = bench.shutil.copy2

        def copy(source, destination):
            if str(source) in ('/etc/os-release', '/proc/cmdline', '/etc/nvpmodel.conf'):
                Path(destination).write_text('fixture system identity\n', encoding='utf-8')
                return destination
            return original_copy(source, destination)

        with (
            mock.patch.object(bench, 'APP_ROOT', app),
            mock.patch.object(bench.shutil, 'which', return_value=None),
            mock.patch.object(bench.shutil, 'copy2', side_effect=copy),
        ):
            identity = bench.collect_identity('robot-control', directory, mock.Mock(), None)
        self.assertIn(str(binary), identity['files'])
        self.assertEqual(
            set(identity['helpers']),
            {
                'yocto_benchmark.py',
                'robot_control_results.py',
                'host_preflight.py',
                'data_flow_tracking.py',
            },
        )
        standalone = subprocess.run(
            [sys.executable, str(directory / 'analysis-tools/yocto_benchmark.py'), '--help'],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('run,analyze', standalone.stdout)

    def test_analysis_and_validation_failures_have_separate_status(self):
        (self.root / 'run.json').write_text(
            json.dumps({'profile': 'gr00t-wbc', 'seconds': 900, 'warmup_ns': 20000000000})
        )
        options = bench.parser().parse_args(
            ['analyze', 'gr00t-wbc', '--results-dir', str(self.root)]
        )
        for fail_analysis in (True, False):
            with self.subTest(fail_analysis=fail_analysis):
                (self.root / 'status.json').write_text(
                    json.dumps({'capture_status': 0, 'readiness_status': 0})
                )
                with (
                    mock.patch.object(
                        bench,
                        'analyze_gr00t',
                        side_effect=RuntimeError('Fixture analysis failed.')
                        if fail_analysis
                        else None,
                    ),
                    mock.patch.object(
                        bench,
                        'validate_report',
                        side_effect=ValueError('Fixture validation failed.'),
                    ),
                ):
                    with self.assertRaises((RuntimeError, ValueError)):
                        bench.analyze(options)
                state = json.loads((self.root / 'status.json').read_text())
                self.assertEqual(state['capture_status'], 0)
                self.assertEqual(state['analysis_status'], 1 if fail_analysis else 0)
                self.assertEqual(state['validation_status'], None if fail_analysis else 1)

    def test_analysis_rejects_a_different_nsight_release(self):
        (self.root / 'nsys-version.txt').write_text('NVIDIA Nsight Systems version 2026.3.1.157')
        supervisor = mock.Mock()

        def query(_argv, log, *_args):
            log.write_text('NVIDIA Nsight Systems version 2026.4.1.99')
            return 0

        supervisor.run.side_effect = query
        with self.assertRaisesRegex(ValueError, 'does not match'):
            bench.analyze_gr00t(
                self.root, {'seconds': 900, 'warmup_ns': 20000000000}, self.root, supervisor
            )

    def test_analysis_rejects_a_truncated_capture_before_reporting(self):
        (self.root / 'nsys-version.txt').write_text('NVIDIA Nsight Systems version 2026.3.1.157')
        (self.root / 'profile.nsys-rep').write_bytes(b'fixture report')
        supervisor = mock.Mock()

        def command(argv, log, *_args):
            if '--version' in argv:
                log.write_text('NVIDIA Nsight Systems version 2026.3.1.157')
            elif 'export' in argv:
                with sqlite3.connect(self.root / 'profile.sqlite') as database:
                    database.execute('CREATE TABLE NVTX_EVENTS (start INTEGER,end INTEGER)')
                    database.execute('INSERT INTO NVTX_EVENTS VALUES (0,100)')
            return 0

        supervisor.run.side_effect = command
        with self.assertRaisesRegex(ValueError, 'complete warmup'):
            bench.analyze_gr00t(
                self.root, {'seconds': 900, 'warmup_ns': 20000000000}, self.root, supervisor
            )

    def test_sigterm_returns_143_after_stopping_the_owned_worker(self):
        pidfile = self.root / 'worker.pid'
        worker_log = self.root / 'worker.log'
        code = (
            'import sys\nfrom pathlib import Path\n'
            f'sys.path.insert(0,{str(Path(__file__).resolve().parents[2])!r})\n'
            'from tools.benchmarks import yocto_benchmark as b\n'
            'def run(options):\n'
            '    with b.Supervisor() as owner:\n'
            '        worker=owner.start([sys.executable,"-c","import time; time.sleep(60)"],\n'
            f'            Path({str(worker_log)!r}),Path({str(self.root)!r}))\n'
            f'        Path({str(pidfile)!r}).write_text(str(worker.pid))\n'
            '        worker.wait()\n'
            'b.run_benchmark=run\n'
            'sys.exit(b.main(["run","robot-control"]))\n'
        )
        parent = subprocess.Popen(  # pylint: disable=consider-using-with
            [sys.executable, '-c', code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        try:
            deadline = time.monotonic() + 5
            while not pidfile.exists() and parent.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(pidfile.exists())
            parent.terminate()
            self.assertEqual(parent.wait(timeout=8), 143)
            stat = Path('/proc') / pidfile.read_text() / 'stat'
            if stat.exists():
                self.assertEqual(stat.read_text().split()[2], 'Z')
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait()

    def test_snapshot_rejects_changed_timer_settings(self):
        supervisor = mock.Mock()

        def capture(argv, log, *_args):
            log.write_text(
                'kernel.sched_rt_runtime_us = -1\nkernel.timer_migration = 1\n'
                if argv[0] == 'sysctl'
                else 'fixture\n'
            )
            return 0

        supervisor.run.side_effect = capture
        with mock.patch.object(bench.shutil, 'copyfile'):
            with self.assertRaisesRegex(ValueError, 'timer migration'):
                bench.snapshot(self.root, 'before', supervisor)

    def test_commands_preserve_documented_profiles(self):
        robot = bench.commands('robot-control', self.root, self.root, 900, None)
        self.assertIn('--samples=900000', robot['capture'])
        self.assertIn('--warmup=20000', robot['capture'])
        self.assertIn('--control-cpu=13', robot['capture'])
        self.assertIn('--control-fifo-priority=10', robot['capture'])
        gr00t = bench.commands('gr00t-wbc', self.root, self.root, 900, self.root)
        self.assertIn('--message-count=46100', gr00t['capture'])
        self.assertIn('--green-context-wbc-sms=2', gr00t['capture'])
        self.assertIn('--benchmark-gr00t-core=12', gr00t['capture'])
        self.assertIn('--benchmark-wbc-core=13', gr00t['capture'])

    def test_timeout_cleans_up_the_owned_process_group(self):
        pidfile = self.root / 'child.pid'
        script = (
            'import subprocess,time\n'
            'p=subprocess.Popen(["sleep","60"])\n'
            f'open({str(pidfile)!r},"w").write(str(p.pid))\n'
            'time.sleep(60)\n'
        )
        with bench.Supervisor() as supervisor:
            with self.assertRaises(subprocess.TimeoutExpired):
                supervisor.run(
                    [sys.executable, '-c', script], self.root / 'command.log', self.root, 0.3
                )
        self.assertTrue(pidfile.exists())
        stat = Path('/proc') / pidfile.read_text() / 'stat'
        if stat.exists():
            deadline = time.monotonic() + 2
            while (
                stat.exists() and stat.read_text().split()[2] != 'Z' and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            if stat.exists():
                self.assertEqual(stat.read_text().split()[2], 'Z')

    def test_normal_parent_exit_also_cleans_up_its_children(self):
        pidfile = self.root / 'child.pid'
        script = (
            'import subprocess\np=subprocess.Popen(["sleep","60"])\n'
            f'open({str(pidfile)!r},"w").write(str(p.pid))\n'
        )
        with bench.Supervisor() as supervisor:
            self.assertEqual(
                supervisor.run(
                    [sys.executable, '-c', script], self.root / 'command.log', self.root, 3
                ),
                0,
            )
        stat = Path('/proc') / pidfile.read_text() / 'stat'
        if stat.exists():
            deadline = time.monotonic() + 2
            while (
                stat.exists() and stat.read_text().split()[2] != 'Z' and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            if stat.exists():
                self.assertEqual(stat.read_text().split()[2], 'Z')

    def test_monitor_failure_stops_the_capture(self):
        with bench.Supervisor() as supervisor:
            supervisor.monitor = supervisor.start(['false'], self.root / 'monitor.log', self.root)
            time.sleep(0.05)
            with self.assertRaisesRegex(RuntimeError, 'monitor'):
                supervisor.run(['sleep', '60'], self.root / 'application.log', self.root, 3)

    def test_report_validation_rejects_missing_rows_counts_and_budgets(self):
        good = {
            'Port Path': bench.PATHS['wbc'],
            'Responses': '45000',
            'Eligible Sources': '45000',
            'Matched Sources': '45000',
            'Unmatched Sources': '0',
            'Source Callbacks': '45000',
            'Sink Completions': '45000',
            'Selected': '45000',
            'Sink Completion Hz': '50.0',
            'Source Callback Hz': '50.0',
            'Emit Hz': '50.0',
            'Latency Budget Exceedances': '0',
            'Avg (ms)': '0.25',
            'Min (ms)': '0.1',
            'Max (ms)': '0.4',
            'P50 (ms)': '0.2',
            'P90 (ms)': '0.3',
            'P99 (ms)': '0.35',
            'P99.9 (ms)': '0.39',
            'StdDev (ms)': '0.01',
        }
        path = self.root / 'wbc-summary.csv'
        for change in (
            {},
            {'Responses': '44999'},
            {'Latency Budget Exceedances': '1'},
            {'P50 (ms)': 'nan'},
            {'Port Path': 'wrong'},
            {'Selected': '0'},
            {'Source Callback Hz': 'nan'},
            {'Emit Hz': '0'},
        ):
            with self.subTest(change=change):
                with path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, good)
                    writer.writeheader()
                    writer.writerow(good | change)
                if change:
                    with self.assertRaises(ValueError):
                        bench.validate_report(path, 'wbc', 900)
                else:
                    self.assertEqual(bench.validate_report(path, 'wbc', 900)['Responses'], '45000')
        for count in (44998, 44999, 45000, 45001, 45002):
            with self.subTest(boundary_responses=count):
                row = good | {
                    name: str(count)
                    for name in (
                        'Responses',
                        'Matched Sources',
                        'Sink Completions',
                        'Selected',
                        'Eligible Sources',
                        'Source Callbacks',
                    )
                }
                with path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, row)
                    writer.writeheader()
                    writer.writerow(row)
                if abs(count - 45000) <= 1:
                    self.assertEqual(
                        bench.validate_report(path, 'wbc', 900)['Responses'], str(count)
                    )
                else:
                    with self.assertRaises(ValueError):
                        bench.validate_report(path, 'wbc', 900)
        path.write_text(','.join(good) + '\n')
        with self.assertRaises(ValueError):
            bench.validate_report(path, 'wbc', 900)

    def test_gr00t_unmatched_images_are_expected(self):
        row = {
            'Port Path': bench.PATHS['gr00t'],
            'Responses': '4500',
            'Eligible Sources': '27000',
            'Matched Sources': '4500',
            'Unmatched Sources': '22500',
            'Source Callbacks': '27000',
            'Sink Completions': '4500',
            'Selected': '4500',
            'Sink Completion Hz': '5',
            'Source Callback Hz': '30.0',
            'Emit Hz': '30.0',
            'Latency Budget Exceedances': '0',
            'Avg (ms)': '120',
            'Min (ms)': '119',
            'Max (ms)': '122',
            'P50 (ms)': '120',
            'P90 (ms)': '121',
            'P99 (ms)': '121',
            'P99.9 (ms)': '121',
            'StdDev (ms)': '0.1',
        }
        path = self.root / 'gr00t-summary.csv'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, row)
            writer.writeheader()
            writer.writerow(row)
        bench.validate_report(path, 'gr00t', 900)
        # A source-window boundary can change image counts without losing responses.
        row.update(
            {'Eligible Sources': '26999', 'Source Callbacks': '26999', 'Unmatched Sources': '22499'}
        )
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, row)
            writer.writeheader()
            writer.writerow(row)
        bench.validate_report(path, 'gr00t', 900)
        row['Unmatched Sources'] = '22500'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, row)
            writer.writeheader()
            writer.writerow(row)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            bench.validate_report(path, 'gr00t', 900)

    def test_results_table_prints_both_paths_and_latency_values(self):
        summaries = {}
        for kind, responses, hz, latency in (
            ('wbc', '45000', '50', '0.25'),
            ('gr00t', '4500', '5', '120'),
        ):
            summaries[kind] = {
                'Responses': responses,
                'Sink Completion Hz': hz,
                **{name + ' (ms)': latency for name in ('Avg', 'P50', 'P99.9', 'Max')},
                'Latency Budget Exceedances': '0',
            }
        output = io.StringIO()
        with redirect_stdout(output):
            bench.print_gr00t_results(summaries)
        lines = output.getvalue().splitlines()
        self.assertIn('P99.9 (ms)', lines[0])
        self.assertEqual(
            lines[1].split(),
            ['WBC', '45000', '50.0', '0.2500', '0.2500', '0.2500', '0.2500', '20', '0'],
        )
        self.assertEqual(
            lines[2].split(),
            ['GR00T', '4500', '5.0', '120.0000', '120.0000', '120.0000', '120.0000', '200', '0'],
        )
        self.assertEqual(lines[3], 'WBC and GR00T validation passed.')

    def test_failed_readiness_retains_status_and_skips_capture(self):
        options = bench.parser().parse_args(
            ['run', 'robot-control', '--results-root', str(self.root)]
        )
        with (
            mock.patch.object(bench, 'check_target'),
            mock.patch.object(bench, 'collect_identity', return_value={}),
            mock.patch.object(bench, 'snapshot'),
            mock.patch.object(bench.Supervisor, 'start_monitor'),
            mock.patch.object(bench.Supervisor, 'run', side_effect=[0, 37]) as run,
        ):
            with self.assertRaises(RuntimeError):
                bench.run_benchmark(options)
        directory = next(self.root.iterdir())
        state = json.loads((directory / 'status.json').read_text())
        self.assertEqual(state['readiness_status'], 37)
        self.assertIsNone(state['capture_status'])
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(run.call_count, 2)

    def test_capture_failure_retains_post_run_state(self):
        options = bench.parser().parse_args(['run', 'gr00t-wbc', '--results-root', str(self.root)])
        with (
            mock.patch.object(bench, 'check_target'),
            mock.patch.object(bench, 'collect_identity', return_value={}),
            mock.patch.object(bench, 'snapshot') as snapshot,
            mock.patch.object(bench.Supervisor, 'start_monitor'),
            mock.patch.object(bench.Supervisor, 'run', side_effect=[0, 0, 42]),
        ):
            with self.assertRaises(RuntimeError):
                bench.run_benchmark(options)
        directory = next(self.root.iterdir())
        state = json.loads((directory / 'status.json').read_text())
        self.assertEqual(state['capture_status'], 42)
        self.assertIsNone(state['validation_status'])
        self.assertEqual(snapshot.call_args_list[-1].args[1], 'after')

    def test_interruption_and_timeout_remain_failed_evidence(self):
        for failure in (bench.Interrupted(signal.SIGTERM), subprocess.TimeoutExpired(['test'], 1)):
            with self.subTest(failure=type(failure).__name__):
                options = bench.parser().parse_args(
                    ['run', 'robot-control', '--results-root', str(self.root)]
                )
                with (
                    mock.patch.object(bench, 'check_target'),
                    mock.patch.object(bench, 'collect_identity', return_value={}),
                    mock.patch.object(bench, 'snapshot'),
                    mock.patch.object(bench.Supervisor, 'start_monitor'),
                    mock.patch.object(bench.Supervisor, 'run', side_effect=failure),
                ):
                    with self.assertRaises(type(failure)):
                        bench.run_benchmark(options)
        for directory in self.root.iterdir():
            state = json.loads((directory / 'status.json').read_text())
            self.assertEqual(state['state'], 'failed')
            self.assertNotEqual(state['readiness_status'], 0)

    def test_analyzer_records_failure_for_wrong_capture_profile(self):
        (self.root / 'run.json').write_text(
            json.dumps({'profile': 'robot-control', 'seconds': 900})
        )
        (self.root / 'status.json').write_text(json.dumps({'capture_status': 0}))
        options = bench.parser().parse_args(
            ['analyze', 'gr00t-wbc', '--results-dir', str(self.root)]
        )
        with self.assertRaises(ValueError):
            bench.analyze(options)
        state = json.loads((self.root / 'status.json').read_text())
        self.assertNotEqual(state['validation_status'], 0)

    def test_parser_rejects_invalid_duration(self):
        for seconds in ('0', '-1', 'nan', '1.5'):
            with self.subTest(seconds=seconds), self.assertRaises(SystemExit):
                bench.parser().parse_args(['run', 'robot-control', '--seconds', seconds])


if __name__ == '__main__':
    unittest.main()
