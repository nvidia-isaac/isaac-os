#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run and validate the native Isaac OS Yocto benchmark profiles."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime
from datetime import timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import robot_control_results
else:
    import robot_control_results as standalone_results

    robot_control_results = standalone_results

APP_ROOT = Path('/opt/nvidia/isaac-os')
NSYS_VERSION = '2026.3.1'
PROFILES = ('robot-control', 'gr00t-wbc')
CONFIGS = {
    'robot-control': [
        'applications/robot_control_benchmark/config/robot_control_benchmark_config.yaml'
    ],
    'gr00t-wbc': [
        'applications/gr00t_n1_7_wbc_g1/config/control.yaml',
        'operators/gr00t_n1_7/config/n1_7_g1.yaml',
    ],
}
BINARIES = {'robot-control': 'robot_control_benchmark', 'gr00t-wbc': 'mock_gr00t_n1_7_wbc_g1'}
PATHS = {
    'wbc': 'mock_joint_state_source.out_wbc_joint_state -> agile_wbc.in_joint_state -> '
    'agile_wbc.out_joint_command -> gr00t_action_handler.in_control_command -> '
    'gr00t_action_handler.out_control_command -> '
    'joint_command_combiner.in_primary_joint_command -> '
    'joint_command_combiner.out_joint_command -> mock_joint_command_sink.in_joint_command',
    'gr00t': 'mock_image_source.out_image -> gr00t_n1_7.in_image -> gr00t_n1_7.out_action_chunk -> '
    'gr00t_action_handler.in_action_chunk -> gr00t_action_handler.out_action_command -> '
    'joint_command_combiner.in_overlay_joint_command -> '
    'joint_command_combiner.out_joint_command -> mock_joint_command_sink.in_joint_command',
}


class Interrupted(RuntimeError):
    """Retain the conventional shell exit status when a user stops a run."""

    def __init__(self, signum):
        super().__init__(f'The benchmark was interrupted by signal {signum}.')
        self.exit_code = 128 + signum


def write_json(path, value):
    """Replace a complete JSON record without exposing a partially written status."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def timestamp():
    """Return an unambiguous UTC timestamp for retained evidence."""
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    """Hash large executables without reading them into memory at once."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def support_file(name):
    """Use the captured helper beside this runner, or the checked-in source tool."""
    here = Path(__file__).resolve().parent
    candidates = [here / name, here.parent / name, here.parent / 'profiling' / name]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Required benchmark helper is missing: {name}.')


class Supervisor:
    """Own subprocess groups so interruption never leaves benchmark workers running."""

    def __init__(self):
        self.processes = []
        self.monitor = None

    def __enter__(self):
        return self

    @staticmethod
    def group_running(group):
        """Ignore dead orphan zombies when waiting for an owned Linux process group."""
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = path.read_text().rsplit(')', 1)[1].split()
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if int(fields[2]) == group and fields[0] not in ('Z', 'X'):
                return True
        return False

    @staticmethod
    def stop(process):
        """Stop the whole owned group, including children of an exited parent."""
        for signum, grace in ((signal.SIGINT, 2), (signal.SIGTERM, 2), (signal.SIGKILL, 2)):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + grace
            while Supervisor.group_running(process.pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            if not Supervisor.group_running(process.pid):
                break
        process.wait(timeout=2)

    def start(self, argv, log, cwd, stderr_log=None):
        """Start one command without a shell and keep its complete combined log."""
        with ExitStack() as stack:
            handle = stack.enter_context(log.open('w', encoding='utf-8'))
            error = (
                stack.enter_context(stderr_log.open('w', encoding='utf-8'))
                if stderr_log is not None
                else subprocess.STDOUT
            )
            # The supervisor owns the process until explicit cleanup.
            process = subprocess.Popen(  # pylint: disable=consider-using-with
                [str(a) for a in argv], cwd=cwd, stdout=handle, stderr=error, start_new_session=True
            )
        self.processes.append(process)
        return process

    def start_monitor(self, directory):
        """Keep monitoring on housekeeping CPUs and detect startup failures."""
        self.monitor = self.start(
            [
                'taskset',
                '-c',
                '0-7',
                'tegrastats',
                '--interval',
                '1000',
                '--logfile',
                directory / 'hardware-utilization.log',
            ],
            directory / 'tegrastats-console.log',
            APP_ROOT,
        )
        time.sleep(1)
        if self.monitor.poll() is not None:
            raise RuntimeError(
                f'The hardware monitor failed. Read {directory}/tegrastats-console.log.'
            )

    def run(self, argv, log, cwd, timeout, stderr_log=None):
        """Enforce a deadline and reject a run whose hardware monitor stops."""
        process = self.start(argv, log, cwd, stderr_log)
        deadline = time.monotonic() + timeout
        try:
            while True:
                if self.monitor is not None and self.monitor.poll() is not None:
                    raise RuntimeError('The hardware monitor stopped before capture completed.')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    return process.wait(timeout=min(0.2, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            self.stop(process)
            self.processes.remove(process)

    def __exit__(self, *_):
        for process in reversed(self.processes):
            self.stop(process)
        self.processes.clear()


def commands(profile, app_root, directory, seconds, nsys_root):
    """Keep the documented workload and timing boundaries in two fixed profiles."""
    binary = app_root / 'bin' / BINARIES[profile]
    if profile == 'robot-control':
        base = [
            str(binary),
            f'--config-path={CONFIGS[profile][0]}',
            '--motion-backend=cpu-ik',
            '--scenario=clean',
            '--rate=1000',
            '--target-rate=137',
            '--target-cpu=12',
            '--control-cpu=13',
            '--pump-cpu=11',
            '--load-cpu=10',
            '--control-fifo-priority=10',
        ]
        timeout = max(10880, seconds * 3 + 80)
        return {
            'readiness': base
            + ['--samples=200', '--warmup=20', '--timeout=15', '--label=cpu-clean-readiness'],
            'capture': base
            + [
                f'--samples={seconds * 1000}',
                '--warmup=20000',
                f'--timeout={timeout}',
                '--label=cpu-clean-trial-1',
                f'--raw-observations-file={directory}/observations.csv',
            ],
            'readiness_timeout': 75,
            'capture_timeout': timeout + 60,
        }
    base = [
        str(binary),
        f'--application-config-path={CONFIGS[profile][0]}',
        f'--model-config-path={CONFIGS[profile][1]}',
        '--benchmark-controller-core=1',
        '--benchmark-background-core=0',
        '--benchmark-gr00t-core=12',
        '--benchmark-wbc-core=13',
        '--green-context-wbc-sms=2',
    ]
    nsys = nsys_root / 'target-linux-sbsa-armv8/nsys'
    return {
        'readiness': base + ['--message-count=500'],
        'capture': [
            str(nsys),
            'profile',
            '--trace=nvtx',
            '--sample=none',
            '--backtrace=none',
            '--cpuctxsw=none',
            '--force-overwrite=true',
            f'--output={directory}/profile',
            *base,
            f'--message-count={(seconds + 22) * 50}',
        ],
        'readiness_timeout': 3600,
        'capture_timeout': seconds + 142,
    }


def check_target(root, seconds):
    """Require root and persistent storage with conservative evidence headroom."""
    if os.geteuid() != 0:
        raise PermissionError('Run the benchmark as root on the Yocto target.')
    for tool in (
        'findmnt',
        'taskset',
        'tegrastats',
        'nvpmodel',
        'jetson_clocks',
        'sysctl',
        'ps',
        'dmesg',
    ):
        if not shutil.which(tool):
            raise FileNotFoundError(f'Required target tool is missing: {tool}.')
    mount = subprocess.check_output(['findmnt', '--json', '-T', str(root)], text=True, timeout=15)
    filesystem = json.loads(mount)['filesystems'][0]
    filesystem_type = filesystem['fstype']
    if filesystem_type in ('tmpfs', 'ramfs', 'devtmpfs', 'overlay', 'overlayfs'):
        raise ValueError(f'Results require persistent disk storage, not {filesystem_type}.')
    # Raw observations and exact SQLite validation need more space than the final CSV.
    required = (200 + seconds) * 1024**2
    if shutil.disk_usage(root).free < required:
        raise ValueError(
            f'Result storage needs at least {required // 1024**2} MiB free for this run.'
        )


def collect_identity(profile, directory, supervisor, nsys_root):
    """Keep the exact binaries, configurations, and helper versions with the run."""
    files = [APP_ROOT / 'bin' / BINARIES[profile]]
    files += [APP_ROOT / path for path in CONFIGS[profile]]
    hashes = {str(path): file_hash(path) for path in files}
    for relative in CONFIGS[profile]:
        destination = directory / 'configuration' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(APP_ROOT / relative, destination)
    bundle = directory / 'analysis-tools'
    bundle.mkdir()
    for path in [
        Path(__file__).resolve(),
        support_file('robot_control_results.py'),
        support_file('host_preflight.py'),
        support_file('data_flow_tracking.py'),
    ]:
        shutil.copy2(path, bundle / path.name)
    for source in ('/etc/os-release', '/proc/cmdline', '/etc/nvpmodel.conf'):
        shutil.copy2(source, directory / Path(source).name)
    (directory / 'kernel.txt').write_text(os.uname().release + '\n', encoding='utf-8')
    for tool, argv in [
        ('rpm', ['rpm', '-q', 'isaac-os', 'holoscan-sdk', 'nsight-systems']),
        ('opkg', ['opkg', 'list-installed']),
        ('dpkg-query', ['dpkg-query', '-W', 'isaac-os', 'holoscan-sdk', 'nsight-systems']),
    ]:
        if shutil.which(tool):
            status = supervisor.run(argv, directory / 'packages.txt', APP_ROOT, 30)
            (directory / 'packages-status.txt').write_text(str(status) + '\n', encoding='utf-8')
            break
    else:
        (directory / 'packages.txt').write_text(
            'No package query tool is installed.\n', encoding='utf-8'
        )
    if profile == 'gr00t-wbc':
        status = supervisor.run(
            [nsys_root / 'target-linux-sbsa-armv8/nsys', '--version'],
            directory / 'nsys-version.txt',
            APP_ROOT,
            15,
        )
        if status:
            raise RuntimeError('Unable to read the target Nsight Systems version.')
    return {'files': hashes, 'helpers': {p.name: file_hash(p) for p in bundle.iterdir()}}


def snapshot(directory, phase, supervisor):
    """Retain before/after observations without changing system settings."""
    (directory / f'time-{phase}.txt').write_text(timestamp() + '\n', encoding='utf-8')
    for name, argv in [
        ('power-mode', ['nvpmodel', '-q']),
        ('clocks', ['jetson_clocks', '--show']),
        ('sysctl', ['sysctl', 'kernel.sched_rt_runtime_us', 'kernel.timer_migration']),
        ('threads', ['ps', '-eLo', 'pid,tid,psr,cls,rtprio,pcpu,comm']),
        ('dmesg', ['dmesg']),
        ('result-filesystem', ['findmnt', '-T', str(directory)]),
    ]:
        if supervisor.run(argv, directory / f'{name}-{phase}.txt', APP_ROOT, 30):
            raise RuntimeError(f'Unable to collect {name} evidence. Read the saved command log.')
    shutil.copyfile('/proc/interrupts', directory / f'interrupts-{phase}.txt')
    if phase == 'before':
        observed = dict(
            line.split(' = ', 1)
            for line in (directory / 'sysctl-before.txt').read_text().splitlines()
        )
        if observed != {'kernel.sched_rt_runtime_us': '-1', 'kernel.timer_migration': '0'}:
            raise ValueError(
                'The real-time CPU budget or timer migration differs from the benchmark profile. '
                'Read sysctl-before.txt.'
            )


def exit_status(error):
    """Distinguish interrupted and timed-out commands from ordinary failures."""
    if isinstance(error, Interrupted):
        return error.exit_code
    if isinstance(error, subprocess.TimeoutExpired):
        return 124
    return 1


def run_benchmark(options):
    """Execute readiness and capture, preserving available evidence after any failure."""
    root = options.results_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f'isaac-os-{options.profile}.', dir=root))
    print(f'Results: {directory}', flush=True)
    nsys_root = options.nsys_root or Path('/opt/nvidia/nsight-systems') / NSYS_VERSION
    plan = commands(options.profile, APP_ROOT, directory, options.seconds, nsys_root)
    config = {
        'profile': options.profile,
        'seconds': options.seconds,
        'warmup_ns': 20000000000,
        'created_utc': timestamp(),
        **plan,
    }
    write_json(directory / 'run.json', config)
    state = {
        'state': 'preparing',
        'readiness_status': None,
        'capture_status': None,
        'analysis_status': None,
        'validation_status': None,
    }
    write_json(directory / 'status.json', state)
    identity = None
    phase = 'setup_status'
    with Supervisor() as supervisor:
        try:
            check_target(directory, options.seconds)
            identity = collect_identity(options.profile, directory, supervisor, nsys_root)
            write_json(directory / 'provenance.json', identity)
            snapshot(directory, 'before', supervisor)
            state['setup_status'] = 0
            phase = 'preflight_status'
            print('Checking host settings.', flush=True)
            preflight = supervisor.run(
                [sys.executable, support_file('host_preflight.py'), '--verbose'],
                directory / 'host-preflight.txt',
                APP_ROOT,
                60,
            )
            state['preflight_status'] = preflight
            if preflight:
                raise RuntimeError(
                    f'The host preflight failed. Read {directory}/host-preflight.txt.'
                )
            phase = 'monitor_status'
            supervisor.start_monitor(directory)
            state['monitor_status'] = 0
            for phase, name in [('readiness_status', 'readiness'), ('capture_status', 'capture')]:
                state['state'] = name
                write_json(directory / 'status.json', state)
                (directory / f'{name}-command.txt').write_text(
                    shlex.join(plan[name]) + '\n', encoding='utf-8'
                )
                print(
                    'Running readiness checks.'
                    if name == 'readiness'
                    else f'Measuring for {options.seconds} seconds after warmup.',
                    flush=True,
                )
                status = supervisor.run(
                    plan[name],
                    directory / ('readiness.log' if name == 'readiness' else 'application.log'),
                    APP_ROOT,
                    plan[name + '_timeout'],
                )
                state[phase] = status if status >= 0 else 128 - status
                write_json(directory / 'status.json', state)
                if status:
                    raise RuntimeError(
                        f'The {name} command failed with status {state[phase]}. Read its saved log.'
                    )
                print(
                    'Readiness passed.' if name == 'readiness' else 'Capture completed.', flush=True
                )
            phase = 'validation_status'
            if options.profile == 'robot-control':
                validate_robot(directory, config)
                state['validation_status'] = 0
                state['analysis_status'] = 0
                state['state'] = 'passed'
            else:
                if not any(
                    (directory / f'profile.{suffix}').is_file()
                    and (directory / f'profile.{suffix}').stat().st_size
                    for suffix in ('qdstrm', 'nsys-rep')
                ):
                    raise ValueError('The profiler produced no nonempty capture artifact.')
                state['state'] = 'captured'
                print(
                    'Workstation analysis is required before this capture can pass validation.',
                    flush=True,
                )
        except BaseException as error:
            if state.get(phase) is None:
                state[phase] = exit_status(error)
            state.update(
                state='failed', failed_stage=phase.removesuffix('_status'), error=str(error)
            )
            raise
        finally:
            try:
                # Final snapshots must still work after stopping or losing the monitor.
                if supervisor.monitor is not None:
                    supervisor.stop(supervisor.monitor)
                    supervisor.processes.remove(supervisor.monitor)
                    supervisor.monitor = None
                if identity is not None:
                    snapshot(directory, 'after', supervisor)
                    if any(
                        file_hash(Path(path)) != digest
                        for path, digest in identity.get('files', {}).items()
                    ):
                        raise ValueError(
                            'A benchmark executable or configuration changed during the run.'
                        )
            # Preserve the original failure if final evidence collection also fails.
            except Exception as error:  # pylint: disable=broad-exception-caught
                already_failed = state['state'] == 'failed'
                state.update(state='failed', cleanup_error=str(error))
                if not already_failed:
                    state['failed_stage'] = 'final evidence'
                    raise
            finally:
                state['finished_utc'] = timestamp()
                write_json(directory / 'status.json', state)
    return directory


def validate_robot(directory, config):
    """Check all raw observations, then publish a schema-qualified summary."""
    row = robot_control_results.validate_run(
        directory / 'application.log',
        directory / 'observations.csv',
        'cpu-clean-trial-1',
        config['seconds'] * 1000,
        require_clean=True,
    )
    fields = next(csv.reader([row]))
    if fields[3:5] != ['1000', '137']:
        raise ValueError('The robot-control rates do not match the requested profile.')
    result = robot_control_results.parse_result(fields, str(directory / 'application.log'))
    if result.metrics['target_produced_to_first_command_completion'].count == 0:
        raise ValueError('The robot-control run measured no target-response samples.')
    (directory / 'result.benchcsv').write_text(row + '\n', encoding='utf-8')
    summary = {
        'samples': int(fields[5]),
        'control_p50_us': float(fields[6]),
        'control_p99_99_us': float(fields[7]),
        'control_max_us': float(fields[8]),
        'late_commands': int(fields[25]),
        'coalesced_ticks': int(fields[26]),
        'dropped_ticks': int(fields[27]),
    }
    write_json(directory / 'validation.json', summary)
    print_robot_results(result)
    print(
        f'Validation passed: {result.samples} control samples; '
        'zero late, coalesced, or dropped ticks.',
        flush=True,
    )


def print_robot_results(result):
    """Show all five measured distributions with latency values in microseconds."""
    labels = (
        'Scheduled activation -> command completion',
        'Scheduled activation -> joint-read callback',
        'Target produced -> first command completion',
        'Joint-read callback -> command completion',
        'Joint-read callback interval',
    )
    template = '{:<43} {:>9} {:>12} {:>12} {:>12}'
    print(template.format('Metric', 'Samples', 'P50 (us)', 'P99.99 (us)', 'Max (us)'), flush=True)
    for name, label in zip(robot_control_results.METRICS, labels):
        metric = result.metrics[name]
        values = [
            'N/A' if value is None else f'{value:.2f}'
            for value in (metric.p50_us, metric.p99_99_us, metric.max_us)
        ]
        print(template.format(label, metric.count, *values), flush=True)


def validate_report(path, kind, seconds):
    """Reject partial, malformed, wrong-path, or over-budget Nsight reports."""
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f'Expected one complete {kind} result row in {path}.')
    row = rows[0]
    if None in row or any(value is None for value in row.values()):
        raise ValueError(f'The {kind} report contains an incomplete or extra CSV field.')
    rate = 50 if kind == 'wbc' else 5
    source_rate = 50 if kind == 'wbc' else 30
    expected = seconds * rate
    try:
        if row['Port Path'].strip() != PATHS[kind]:
            raise ValueError('The report selected a different port path.')
        responses = int(row['Responses'])
        tolerance = 1 if kind == 'wbc' else 0
        if responses <= 0 or abs(responses - expected) > tolerance:
            raise ValueError(
                f'The {kind} report has {responses} responses; '
                f'expected {expected} with a tolerance of {tolerance}.'
            )
        for name in ('Matched Sources', 'Sink Completions', 'Selected'):
            if int(row[name]) != responses:
                raise ValueError(f'The {kind} report has {row[name]} {name}; expected {responses}.')
        eligible = int(row['Eligible Sources'])
        if eligible < responses or int(row['Source Callbacks']) < 0:
            raise ValueError(f'The {kind} source counts are inconsistent.')
        if int(row['Unmatched Sources']) != eligible - responses:
            raise ValueError(f'The {kind} source counts are inconsistent.')
        for name, expected_rate in (
            ('Source Callback Hz', source_rate),
            ('Emit Hz', source_rate),
            ('Sink Completion Hz', rate),
        ):
            hz = float(row[name])
            if not math.isfinite(hz) or abs(hz - expected_rate) > 0.05:
                raise ValueError(f'The {kind} report has an unexpected {name} value: {row[name]}.')
        if int(row['Latency Budget Exceedances']):
            raise ValueError(f'The {kind} report has latency-budget exceedances.')
        metrics = [
            float(row[name + ' (ms)']) for name in ('Min', 'P50', 'P90', 'P99', 'P99.9', 'Max')
        ]
        if any(not math.isfinite(value) or value < 0 for value in metrics) or metrics != sorted(
            metrics
        ):
            raise ValueError(f'The {kind} latency metrics are invalid.')
        average, deviation = float(row['Avg (ms)']), float(row['StdDev (ms)'])
        if (
            not math.isfinite(average)
            or not metrics[0] <= average <= metrics[-1]
            or not math.isfinite(deviation)
            or deviation < 0
            or metrics[-1] > 1000 / rate
        ):
            raise ValueError(f'The {kind} latency statistics exceed their limits.')
    except (KeyError, TypeError) as error:
        raise ValueError(f'The {kind} report is missing required fields: {error}.') from error
    return row


def print_gr00t_results(summaries):
    """Show both measured paths with latency values in milliseconds."""
    columns = (
        'Path',
        'Responses',
        'Hz',
        'Avg (ms)',
        'P50 (ms)',
        'P99.9 (ms)',
        'Max (ms)',
        'Budget (ms)',
        'Exceedances',
    )
    template = '{:<6} {:>9} {:>6} {:>10} {:>10} {:>11} {:>10} {:>11} {:>11}'
    print(template.format(*columns), flush=True)
    for kind, row in summaries.items():
        values = [
            format(float(row[name + ' (ms)']), '.4f') for name in ('Avg', 'P50', 'P99.9', 'Max')
        ]
        print(
            template.format(
                'WBC' if kind == 'wbc' else 'GR00T',
                row['Responses'],
                format(float(row['Sink Completion Hz']), '.1f'),
                *values,
                '20' if kind == 'wbc' else '200',
                row['Latency Budget Exceedances'],
            ),
            flush=True,
        )
    print('WBC and GR00T validation passed.', flush=True)


def tool_version(text):
    """Match the full numeric Nsight release without relying on installation names."""
    match = re.search(r'\b\d{4}\.\d+\.\d+\.\d+\b', text)
    if match is None:
        raise ValueError('Unable to identify the Nsight Systems release from its version output.')
    return match[0]


def analyze_gr00t(directory, config, nsys_root, supervisor):
    """Import retained NVTX payloads and validate both measured port paths."""
    nsys = nsys_root / 'target-linux-x64/nsys'
    importer = nsys_root / 'host-linux-x64/QdstrmImporter'
    captured_version = tool_version((directory / 'nsys-version.txt').read_text())
    for name, executable in [('nsys', nsys), ('importer', importer)]:
        version_log = directory / f'analysis-{name}-version.txt'
        if supervisor.run([executable, '--version'], version_log, directory, 30):
            raise RuntimeError(f'Unable to query the {name} version. Read {version_log}.')
        if tool_version(version_log.read_text()) != captured_version:
            raise ValueError(
                'The workstation Nsight release does not match the capture. '
                'Select its matching --nsys-root.'
            )

    def command(argv, name):
        log = directory / f'{name}.log'
        if supervisor.run(argv, log, directory, 600):
            raise RuntimeError(f'Nsight analysis failed. Read {log}.')

    if not (directory / 'profile.nsys-rep').is_file():
        if (
            not (directory / 'profile.qdstrm').is_file()
            or not (directory / 'profile.qdstrm').stat().st_size
        ):
            raise ValueError('The raw Nsight capture is missing or empty.')
        command(
            [importer, '--input-file=profile.qdstrm', '--output-file=profile.nsys-rep'], 'import'
        )
    command(
        [
            nsys,
            'export',
            '--type',
            'sqlite',
            '--include-blobs=true',
            '--force-overwrite=true',
            '--output=profile.sqlite',
            'profile.nsys-rep',
        ],
        'export',
    )
    with sqlite3.connect(directory / 'profile.sqlite') as database:
        span = database.execute(
            'SELECT MAX(COALESCE(end, start)) - MIN(start) FROM NVTX_EVENTS'
        ).fetchone()[0]
    if span is None or span < config['warmup_ns'] + config['seconds'] * 1000000000:
        raise ValueError('The capture does not span the complete warmup and measurement window.')
    report_script = directory / 'analysis-tools/data_flow_tracking.py'
    if not report_script.is_file():
        raise FileNotFoundError('The matching data-flow report script is missing from the capture.')
    for kind, path in PATHS.items():
        (directory / f'{kind}-path.txt').write_text(path + '\n', encoding='utf-8')
        period = 20000000 if kind == 'wbc' else 200000000
        warmup = config['warmup_ns']
        window = config['seconds'] * 1000000000
        report = (
            f'data_flow_tracking:port-path-file={kind}-path.txt:responses=first:window-unit=ns'
            f':warmup={warmup}:window={window}'
            f':expected-period-ns={period}:latency-budget-ns={period}'
        )
        # Keep stdout as machine-readable CSV and stderr as independent trace-health evidence.
        stderr = directory / f'{kind}-report.stderr'
        csv_path = directory / f'{kind}-summary.csv'
        status = supervisor.run(
            [
                nsys,
                'stats',
                '--quiet',
                '--report-dir',
                report_script.parent,
                '--report',
                report,
                '--format',
                'csv',
                '--timeunit',
                'msec',
                '--output',
                '-',
                'profile.sqlite',
            ],
            csv_path,
            directory,
            600,
            stderr_log=stderr,
        )
        if status or re.search(r'warning|error', stderr.read_text(), re.I):
            raise ValueError(
                f'The {kind} report failed or reported trace-health warnings. Read {stderr}.'
            )


def analyze(options):
    """Keep capture success distinct from complete, validated analysis."""
    directory = options.results_dir.expanduser().resolve()
    state = json.loads((directory / 'status.json').read_text())
    state.update(analysis_status=None, validation_status=None)
    write_json(directory / 'status.json', state)
    phase = 'analysis_status'
    try:
        config = json.loads((directory / 'run.json').read_text())
        if (
            not isinstance(config, dict)
            or config.get('profile') != options.profile
            or state.get('capture_status') != 0
            or state.get('readiness_status') != 0
            or state.get('cleanup_error')
        ):
            raise ValueError('Select a completed capture from the requested benchmark profile.')
        if (
            not isinstance(config.get('seconds'), int)
            or isinstance(config.get('seconds'), bool)
            or config['seconds'] <= 0
            or config.get('warmup_ns') != 20000000000
        ):
            raise ValueError('The capture has an invalid measurement duration or warmup.')
        with Supervisor() as supervisor:
            if options.profile == 'robot-control':
                state['analysis_status'] = 0
                phase = 'validation_status'
                validate_robot(directory, config)
                summaries = json.loads((directory / 'validation.json').read_text())
            else:
                nsys_root = (
                    options.nsys_root or Path('/opt/nvidia/nsight-systems-cli') / NSYS_VERSION
                )
                analyze_gr00t(directory, config, nsys_root, supervisor)
                state['analysis_status'] = 0
                phase = 'validation_status'
                summaries = {}
                for kind in PATHS:
                    summaries[kind] = validate_report(
                        directory / f'{kind}-summary.csv', kind, config['seconds']
                    )
                print_gr00t_results(summaries)
        state.update(state='passed', analysis_status=0, validation_status=0)
        state.pop('error', None)
        state.pop('failed_stage', None)
        write_json(directory / 'validation.json', summaries)
    except BaseException as error:
        state[phase] = exit_status(error)
        state.update(state='failed', failed_stage=phase.removesuffix('_status'), error=str(error))
        raise
    finally:
        write_json(directory / 'status.json', state)
    print(f'Results: {directory}', flush=True)


def positive_seconds(value):
    """Reject zero, negative, fractional, or nonnumeric measurement durations."""
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise argparse.ArgumentTypeError('Measurement seconds must be a positive integer.')
    return int(value)


def parser():
    """Expose only the two documented native workloads and their retained analysis."""
    result = argparse.ArgumentParser(description=__doc__)
    actions = result.add_subparsers(dest='action', required=True)
    for action in ('run', 'analyze'):
        sub = actions.add_parser(action)
        sub.add_argument('profile', choices=PROFILES)
        sub.add_argument(
            '--nsys-root', type=Path, help='Installation root for the matching Nsight release.'
        )
        if action == 'run':
            sub.add_argument(
                '--seconds',
                type=positive_seconds,
                default=900,
                help='Measured seconds after warmup (default: 900).',
            )
            sub.add_argument(
                '--results-root',
                type=Path,
                default=Path('/data/test-results'),
                help='Persistent parent directory for new runs (default: /data/test-results).',
            )
        else:
            sub.add_argument(
                '--results-dir',
                type=Path,
                required=True,
                help='Complete run directory retained from the target.',
            )
    return result


def main(argv=None):
    """Report failures while retaining the original interruption or timeout status."""
    options = parser().parse_args(argv)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def interrupted(signum, _frame):
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        raise Interrupted(signum)

    for sig in previous:
        signal.signal(sig, interrupted)
    try:
        if options.action == 'run':
            run_benchmark(options)
        else:
            analyze(options)
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        sqlite3.Error,
        csv.Error,
    ) as error:
        print(f'Benchmark failed: {error}', file=sys.stderr, flush=True)
        return exit_status(error)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    sys.exit(main())
