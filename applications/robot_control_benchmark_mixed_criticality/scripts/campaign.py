#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the CPU/GPU IK comparison over a separate SSH management connection."""

import argparse
from contextlib import contextmanager
from datetime import datetime
from datetime import timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

from build_record import artifact_names
from build_record import parse_build_info
from build_record import read_record
from build_record import sha256
from host import parse_cpu_list
from report import load_baseline
from report import summarize
from report import write_baseline_results
from report import write_results

HERE = Path(__file__).resolve().parent
ROLES = ('controller', 'observer')
LOAD_HZ = 13


class UnverifiedHost(RuntimeError):
    """A required host check could not be verified."""


def remote(endpoint, args, check=True, *, timeout=180):
    result = subprocess.run(
        [
            'ssh',
            '-x',
            '-o',
            'BatchMode=yes',
            '-o',
            'ConnectTimeout=10',
            endpoint['ssh'],
            shlex.join(map(str, args)),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode:
        host_name = endpoint['ssh']
        raise RuntimeError(f'Command failed on {host_name}: {result.stderr or result.stdout}')
    return result.stdout


def check_privileges(config):
    """Probe required command families on both hosts before staging or setup."""
    failures = []
    for role in ROLES:
        endpoint = config[role]
        host_name = endpoint['ssh']
        commands = [
            ['sudo', '-n', 'python3', '-c', 'import os; assert os.geteuid() == 0'],
            ['sudo', '-n', endpoint['binary'], '--build-info'],
            ['sudo', '-n', 'ldd', endpoint['binary']],
        ]
        for command in commands:
            try:
                remote(endpoint, command)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                failures.append(
                    f'{role.capitalize()} ({host_name}): {shlex.join(command)}: {error}'
                )
    if failures:
        raise RuntimeError(
            'Remote privilege or executable preflight failed. '
            'No benchmark host settings have been changed. '
            'Workstation sudo permissions do not apply to these SSH endpoints. '
            'Check the command errors below and ask the endpoint administrator to provision '
            'the access described in the README.\n' + '\n'.join(failures)
        )


def validate(config):
    for role in ROLES:
        endpoint = config[role]
        if ipaddress.ip_interface(endpoint['test_address']).version != 4:
            raise ValueError('Test endpoints must use IPv4.')
        if not re.fullmatch(r'(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}', endpoint['mac']):
            raise ValueError('Specify a six-byte MAC address for each endpoint.')
        if not isinstance(endpoint['housekeeping_cpu'], int):
            raise ValueError('Housekeeping CPU identifiers must be integers.')
        housekeeping = parse_cpu_list(endpoint['housekeeping_cpus'])
        isolated = parse_cpu_list(endpoint['isolated_cpus'])
        if endpoint['housekeeping_cpu'] not in housekeeping or housekeeping & isolated:
            raise ValueError('Select a housekeeping CPU outside the isolated CPU set.')
        if role == 'observer':
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', endpoint['rdma_device']):
                raise ValueError('Specify an observer RDMA device name.')
            if endpoint['cpu'] not in isolated:
                raise ValueError('The observer CPU must be in the observer isolated CPU set.')
            if not isinstance(endpoint.get('require_preempt_rt', False), bool):
                raise ValueError('The observer require_preempt_rt setting must be true or false.')
        for key in ('workdir', 'binary', 'build_record'):
            value = endpoint[key]
            if not value.startswith('/') or any(char.isspace() for char in value):
                raise ValueError(f'The {role} {key} must be an absolute path with no spaces.')
        if not endpoint['interface'] or '/' in endpoint['interface']:
            raise ValueError('Specify a network interface name.')
        if endpoint['ssh'].startswith('-'):
            raise ValueError('Specify an SSH host alias or user@host.')
    experiment = config['experiment']
    isolated = parse_cpu_list(config['controller']['isolated_cpus'])
    workers = {experiment['control_cpu'], experiment['target_cpu'], experiment['load_cpu']}
    requested_cpus = workers | set(experiment['stress_cpus'])
    if len(workers) != 3 or not requested_cpus <= isolated:
        raise ValueError(
            'Use distinct isolated CPUs for controller workers and isolate the stress CPUs.'
        )
    if not 5 <= experiment['seconds'] <= 86400:
        raise ValueError('Measurement duration must be between 5 and 86400 seconds.')
    if experiment['primary_trim'] * 2 >= experiment['seconds'] * 1000:
        raise ValueError('The primary trimming count exceeds the measurement window.')
    if not 0 <= experiment['execution_trim'] * 2 < experiment['seconds'] * LOAD_HZ:
        raise ValueError('The execution trimming count exceeds the GPU load window.')


def host(endpoint, action, state, controller=False):
    return remote(
        endpoint,
        [
            'sudo',
            '-n',
            'python3',
            endpoint['workdir'] + '/scripts/host.py',
            action,
            '--interface',
            endpoint['interface'],
            '--state',
            state,
            '--isolated-cpus',
            endpoint['isolated_cpus'],
            '--housekeeping-cpus',
            endpoint['housekeeping_cpus'],
        ]
        + (['--controller'] if controller else ['--rdma-device', endpoint['rdma_device']])
        + (['--require-preempt-rt'] if endpoint.get('require_preempt_rt') else []),
    )


def save_host_report(config, role, action, path):
    endpoint = config[role]
    try:
        output = host(endpoint, action, endpoint['state_file'], role == 'controller')
        report = json.loads(output)
        if not isinstance(report, dict) or report.get('status') not in (
            'passed',
            'failed',
            'unverified',
        ):
            raise ValueError('The host helper returned no valid verification status.')
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        report = {'status': 'unverified', 'reason': str(error)}
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return path, report


def require_host_reports(reports):
    problems = [
        (path, report['status']) for path, report in reports if report['status'] != 'passed'
    ]
    if problems:
        reason = 'Required host checks: ' + ', '.join(
            f'{path.name} ({status})' for path, status in problems
        )
        error_type = (
            RuntimeError if any(status == 'failed' for _, status in problems) else UnverifiedHost
        )
        raise error_type(reason)


def start(endpoint, args, output, ready, pidfile, *, cuda_connections=None):
    launch = [
        'sudo',
        '-n',
        'python3',
        '-u',
        endpoint['workdir'] + '/scripts/launch.py',
        '--housekeeping-cpu',
        str(endpoint['housekeeping_cpu']),
        '--pid-file',
        pidfile,
        '--watch-stdin',
    ]
    benchmark = args[0] == endpoint['binary']
    if benchmark:
        launch += ['--expected-sha256', endpoint['binary_sha256']]
    if cuda_connections is not None:
        launch += ['--cuda-connections', str(cuda_connections)]
    log = output.open('w', encoding='utf-8')  # pylint: disable=consider-using-with
    # Returned handles retain the process and log until stop() performs cleanup.
    process = subprocess.Popen(  # pylint: disable=consider-using-with
        [
            'ssh',
            '-x',
            '-o',
            'BatchMode=yes',
            endpoint['ssh'],
            shlex.join([*launch, '--', *args]),
        ],
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    handle = (endpoint, process, log, pidfile)
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Startup failed. See {output}.')
            evidence = output.read_text(encoding='utf-8')
            if ready in evidence and (not benchmark or 'Endpoint executable verified.' in evidence):
                return handle
            time.sleep(0.2)
        raise TimeoutError(f'Startup timed out. See {output}.')
    except BaseException:
        stop(handle)
        raise


def stop(handle):
    endpoint, process, log, pidfile = handle
    try:
        # The remote process, rather than the local SSH client, owns the workload.
        remote(
            endpoint,
            [
                'sudo',
                '-n',
                'python3',
                endpoint['workdir'] + '/scripts/launch.py',
                '--pid-file',
                pidfile,
                '--stop',
            ],
            timeout=35,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        endpoint['shutdown_unconfirmed'] = True
        raise RuntimeError(f'Could not confirm remote shutdown for {pidfile}: {error}') from error
    finally:
        try:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        finally:
            log.close()


def placement(endpoint, pidfile, expected):
    code = """import json,os
from pathlib import Path
pid=int(Path(PIDFILE).read_text());rows=[]
for task in Path('/proc',str(pid),'task').iterdir():
 tid=int(task.name)
 rows.append({'name':(task/'comm').read_text().strip(),'cpu':sorted(os.sched_getaffinity(tid)),
              'policy':os.sched_getscheduler(tid),'priority':os.sched_getparam(tid).sched_priority})
for cpu,priority in EXPECTED:
 assert any(r['cpu']==[cpu] and r['priority']==priority and r['policy']==(os.SCHED_FIFO if priority else os.SCHED_OTHER) for r in rows),(cpu,priority,rows)
print(json.dumps(rows,indent=2))
""".replace('PIDFILE', repr(pidfile)).replace('EXPECTED', repr(expected))
    return remote(endpoint, ['sudo', '-n', 'python3', '-c', code])


def stress_snapshot(handle, cpus, ready_file):
    """Require a running supervisor and capture the actual stress workers over SSH."""
    endpoint, process, _, pidfile = handle
    if process.poll() is not None:
        raise RuntimeError(
            'CPU stress exited before the measurement checks completed. Discard this case.'
        )
    parent = int(remote(endpoint, ['cat', pidfile]).strip())
    result = remote(
        endpoint,
        [
            'sudo',
            '-n',
            'python3',
            endpoint['workdir'] + '/scripts/cpu_contention_load.py',
            '--check-ready',
            '--snapshot',
            '--cpus',
            ','.join(map(str, cpus)),
            '--housekeeping-cpu',
            str(endpoint['housekeeping_cpu']),
            '--ready-file',
            ready_file,
            '--parent-pid',
            str(parent),
        ],
    )
    return json.loads(result)


def validate_stress_interval(before, after, deltas=None):
    """Reject replaced workers, changed placement, or workers with no CPU-time progress."""
    if before['parent'] != after['parent']:
        raise RuntimeError('The CPU stress supervisor changed during measurement.')
    first = {row['cpu']: row for row in before['workers']}
    last = {row['cpu']: row for row in after['workers']}
    if not first or first.keys() != last.keys():
        raise RuntimeError('CPU stress evidence is incomplete.')
    if len(first) != len(before['workers']) or len(last) != len(after['workers']):
        raise RuntimeError('CPU stress evidence contains duplicate CPUs.')
    if deltas is None:
        deltas = []
    for cpu, prior in first.items():
        current = last[cpu]
        diagnostic = {
            'cpu': cpu,
            'pid': current['pid'],
            'tid': current.get('tid'),
            'accounting_source': current.get('accounting_source'),
            'cpu_ticks': None,
            'cpu_seconds': None,
            'runtime_before_ns': prior.get('runtime_ns'),
            'runtime_after_ns': current.get('runtime_ns'),
            'runtime_delta_ns': None,
            'runtime_ms': None,
            'elapsed_ns': None,
            'cpu_utilization_percent': None,
            'valid': False,
            'error': None,
        }
        deltas.append(diagnostic)
        reason = None
        if any(prior[k] != current[k] for k in ['pid', 'supervisor', 'start_ticks']):
            reason = f'The CPU stress worker on CPU {cpu} was replaced.'
        elif any(
            row['affinity'] != [cpu] or row['policy'] != 0 or row['nice'] != 0
            for row in [prior, current]
        ):
            reason = f'CPU stress placement or priority changed on CPU {cpu}.'
        elif any(
            row.get('accounting_source') != 'proc_task_schedstat'
            or not isinstance(row.get('runtime_ns'), int)
            or isinstance(row.get('runtime_ns'), bool)
            or row['runtime_ns'] < 0
            or row.get('tid') != row['pid']
            for row in (prior, current)
        ):
            reason = f'CPU runtime measurement is missing or invalid on CPU {cpu}.'
        if reason:
            diagnostic['error'] = reason
            continue
        delta = current['runtime_ns'] - prior['runtime_ns']
        elapsed = current.get('sample_monotonic_ns', 0) - prior.get('sample_monotonic_ns', 0)
        reason = (
            'CPU runtime counter decreased.'
            if delta < 0
            else 'No CPU-time progress.'
            if delta == 0
            else None
        )
        diagnostic.update(
            {
                'cpu_ticks': current['cpu_ticks'] - prior['cpu_ticks'],
                'cpu_seconds': delta / 1_000_000_000,
                'runtime_delta_ns': delta,
                'runtime_ms': delta / 1_000_000,
                'elapsed_ns': elapsed if elapsed > 0 else None,
                'cpu_utilization_percent': 100 * delta / elapsed
                if elapsed > 0 and delta >= 0
                else None,
                'valid': reason is None,
                'error': reason,
            }
        )
    failures = []
    for row in deltas:
        if not row['valid']:
            cpu, error = row['cpu'], row['error']
            failures.append(f'CPU {cpu}: {error}')
    if failures:
        raise RuntimeError('CPU stress validation failed. ' + '; '.join(failures))
    return deltas


def wait_for_observer(observer, stress, timeout, *, controller=None):
    """Watch local SSH process status without polling either endpoint over the network."""
    deadline = time.monotonic() + timeout
    while True:
        if stress and stress[1].poll() is not None:
            raise RuntimeError('CPU stress stopped during measurement. Discard this case.')
        if controller and controller[1].poll() not in (0, None):
            raise RuntimeError('The controller or its SSH connection failed during measurement.')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('The observer did not finish within the measurement timeout.')
        try:
            observer[1].wait(timeout=min(1, remaining))
            return
        except subprocess.TimeoutExpired:
            continue


def save_validation(directory, status, reason):
    record = {'status': status, 'reason': reason}
    temporary = directory / 'validation.tmp'
    temporary.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    temporary.replace(directory / 'validation.json')


def review_summary(summary, seconds):
    if any(summary['counters'][role].get('invalid', 0) for role in ('controller', 'observer')):
        raise RuntimeError('Invalid packets were observed.')
    if summary['counters']['controller'].get('tx_reuse_violations', 0):
        raise RuntimeError('A transmit buffer ownership violation was observed.')
    observer = summary['counters']['observer']
    completion_errors = observer.get('tx_completion_errors', 0)
    if completion_errors:
        raise RuntimeError(f'The observer recorded {completion_errors} transmit completion errors.')
    pending = observer.get('pending_tx_completions')
    if pending is None:
        raise RuntimeError('The observer did not report its pending transmit completion count.')
    if pending:
        raise RuntimeError(f'The observer still had pending transmit completions ({pending}).')
    missing_pairs = summary['delivery']['missing_hw_pairs']
    if missing_pairs:
        raise RuntimeError(
            f'The observer received {missing_pairs} commands without paired hardware timestamps.'
        )
    if summary['delivery']['scheduled'] != seconds * 1000:
        raise RuntimeError('The measurement window is incomplete.')
    if any(not metric['n'] for metric in summary['latency'].values()):
        raise RuntimeError('No valid retained samples are available for a primary latency metric.')


def trial(config, root, backend, scenario):
    directory = root / backend.replace('-', '_') / scenario
    directory.mkdir(parents=True)
    save_validation(directory, 'unverified', 'The campaign has not completed this case.')
    summary = None
    collected = False
    try:
        with verify_trial_builds(config, directory, ROLES):
            run_case(config, directory, backend, scenario)
        collected = True
        summary = summarize(directory)
        review_summary(summary, config['experiment']['seconds'])
    except BaseException as error:
        status = 'unverified' if isinstance(error, UnverifiedHost) else 'failed'
        save_validation(directory, status, str(error) or type(error).__name__)
        if not collected and isinstance(error, Exception):
            # A failed endpoint can still have complete raw files worth inspecting.
            try:
                summary = summarize(directory)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if summary is None:
            (directory / 'RESULTS.txt').write_text(
                f'Validation: {status}. {error}\nNo latency summary was validated.\n',
                encoding='utf-8',
            )
        else:
            write_results(directory, summary)
        raise
    save_validation(directory, 'passed', 'The required trial checks passed.')
    write_results(directory, summary)


def run_case(config, directory, backend, scenario):
    experiment = config['experiment']
    run = time.time_ns()
    (directory / 'config.json').write_text(
        json.dumps(
            {
                **experiment,
                'backend': backend,
                'scenario': scenario,
                'run_id': run,
                'warmup_slots': 1000,
                'trim_primary_each_end': experiment['primary_trim'],
                'trim_execution_each_end': experiment['execution_trim'],
                'wake_mode': 'sleeping-waitset',
            },
            indent=2,
        )
        + '\n'
    )
    paths = {role: config[role]['workdir'] + f'/run-{run}' for role in ['controller', 'observer']}
    for role, path in paths.items():
        remote(config[role], ['mkdir', '-p', path])
    network = [
        '--run-id',
        str(run),
        '--seconds',
        str(experiment['seconds']),
        '--udp-port',
        str(experiment['udp_port']),
    ]
    for role in ['controller', 'observer']:
        network += [
            '--' + role + '-ip',
            str(ipaddress.ip_interface(config[role]['test_address']).ip),
            '--' + role + '-mac',
            config[role]['mac'],
        ]
    handles = []
    stress_handle = None
    stress_status = {'required': scenario != 'alone', 'valid': scenario == 'alone'}
    before_stress = None
    try:
        if scenario != 'alone':
            endpoint = config['controller']
            stress = endpoint['workdir'] + '/scripts/cpu_contention_load.py'
            handles.append(
                start(
                    endpoint,
                    [
                        'python3',
                        '-u',
                        stress,
                        '--cpus',
                        ','.join(map(str, experiment['stress_cpus'])),
                        '--housekeeping-cpu',
                        str(endpoint['housekeeping_cpu']),
                        '--ready-file',
                        paths['controller'] + '/stress-ready.json',
                        '--inherit-process-group',
                    ],
                    directory / 'stress.log',
                    'CPU contention is ready',
                    paths['controller'] + '/stress.pid',
                )
            )
        if scenario != 'alone':
            stress_handle = handles[0]
        endpoint = config['observer']
        observer_pid = paths['observer'] + '/observer.pid'
        observer = start(
            endpoint,
            [
                endpoint['binary'],
                *network,
                '--output',
                paths['observer'],
                '--rdma-device',
                endpoint['rdma_device'],
                '--rdma-port',
                str(endpoint['rdma_port']),
                '--observer-cpu',
                str(endpoint['cpu']),
                '--observer-priority',
                str(endpoint['priority']),
                '--housekeeping-cpu',
                str(endpoint['housekeeping_cpu']),
            ],
            directory / 'observer.log',
            'The observer is ready.',
            observer_pid,
        )
        handles.append(observer)
        endpoint = config['controller']
        controller_pid = paths['controller'] + '/controller.pid'
        command = [
            endpoint['binary'],
            *network,
            '--output',
            paths['controller'],
            '--interface',
            endpoint['interface'],
            '--rx-queue',
            str(experiment['rx_queue']),
            '--backend',
            backend,
            '--scenario',
            scenario,
            '--housekeeping-cpu',
            str(endpoint['housekeeping_cpu']),
        ]
        for name in [
            'control_cpu',
            'target_cpu',
            'load_cpu',
            'control_priority',
            'control_sms',
            'load_sms',
        ]:
            command += ['--' + name.replace('_', '-'), str(experiment[name])]
        command += ['--support-cpus', ','.join(map(str, experiment['support_cpus']))]
        handles.append(
            start(
                endpoint,
                command,
                directory / 'controller.log',
                'CONTROLLER_READY',
                controller_pid,
                cuda_connections=32,
            )
        )
        (directory / 'controller-placement.json').write_text(
            placement(
                endpoint,
                controller_pid,
                [
                    (experiment['control_cpu'], experiment['control_priority']),
                    (experiment['target_cpu'], 0),
                    (experiment['load_cpu'], 0),
                ],
            )
        )
        (directory / 'observer-placement.json').write_text(
            placement(
                config['observer'],
                observer_pid,
                [(config['observer']['cpu'], config['observer']['priority'])],
            )
        )
        # XSK bind can recreate MGBE IRQ threads. Configure and inspect after binding.
        require_host_reports(
            [
                save_host_report(config, role, 'refresh-irqs', directory / (role + '-host.json'))
                for role in ROLES
            ]
        )
        if stress_handle:
            before_stress = stress_snapshot(
                stress_handle, experiment['stress_cpus'], paths['controller'] + '/stress-ready.json'
            )
            (directory / 'stress-before.json').write_text(
                json.dumps(before_stress, indent=2) + '\n'
            )
        remote(config['observer'], ['touch', paths['observer'] + '/start-observer'])
        wait_for_observer(
            observer, stress_handle, experiment['seconds'] + 90, controller=handles[-1]
        )
        if observer[1].returncode:
            raise RuntimeError('The observer did not complete successfully.')
        if stress_handle:
            after_stress = stress_snapshot(
                stress_handle, experiment['stress_cpus'], paths['controller'] + '/stress-ready.json'
            )
            (directory / 'stress-after.json').write_text(json.dumps(after_stress, indent=2) + '\n')
            stress_status['worker_deltas'] = []
            validate_stress_interval(before_stress, after_stress, stress_status['worker_deltas'])
            stress_status['valid'] = True
    except BaseException as error:
        stress_status['error'] = str(error)
        raise
    finally:
        cleanup_errors = []
        for handle in reversed(handles):
            try:
                stop(handle)
            except Exception as error:  # pylint: disable=broad-exception-caught
                # Attempt the remaining cleanup steps even after an unexpected error.
                cleanup_errors.append(str(error))
        if stress_handle:
            stress_status['supervisor_exit_status'] = stress_handle[1].returncode
            if stress_handle[1].returncode != 0:
                stress_status['valid'] = False
                cleanup_errors.append('CPU stress supervisor failed. Discard this case.')
        (directory / 'stress-status.json').write_text(json.dumps(stress_status, indent=2) + '\n')
        # Longer runs generate more data, so allow proportionally more time for collection.
        timeout = max(180, experiment['seconds'])
        for role in ROLES:
            try:
                subprocess.run(
                    [
                        'scp',
                        '-q',
                        '-r',
                        config[role]['ssh'] + ':' + paths[role] + '/.',
                        str(directory),
                    ],
                    timeout=timeout,
                    check=True,
                )
            except subprocess.TimeoutExpired:
                cleanup_errors.append(f'Collection of {role} records timed out after {timeout} s.')
            except (OSError, subprocess.CalledProcessError) as error:
                cleanup_errors.append(f'Unable to collect {role} records ({error}).')
        if cleanup_errors:
            (directory / 'cleanup-errors.json').write_text(
                json.dumps(cleanup_errors, indent=2) + '\n'
            )
            raise RuntimeError('Trial cleanup was incomplete. See cleanup-errors.json.')
    if handles[-1][1].returncode:
        raise RuntimeError(
            'The controller did not complete successfully. Raw records were retained.'
        )


def profile_load(config, root):
    directory = root / 'load_baseline'
    directory.mkdir()
    save_validation(directory, 'unverified', 'The standalone profile has not completed.')
    try:
        with verify_trial_builds(config, directory, ('controller',)):
            run_profile(config, directory)
        summary = load_baseline(directory)
        if not summary['execution']['n']:
            raise RuntimeError('The standalone profile produced no retained GPU callbacks.')
    except BaseException as error:
        save_validation(directory, 'failed', str(error) or type(error).__name__)
        (directory / 'RESULTS.txt').write_text(f'Validation: failed. {error}\n', encoding='utf-8')
        raise
    save_validation(directory, 'passed', 'The GPU profile exited successfully with valid samples.')
    write_baseline_results(directory, summary)


def run_profile(config, directory):
    endpoint = config['controller']
    experiment = config['experiment']
    run = time.time_ns()
    output = endpoint['workdir'] + f'/profile-{run}'
    remote(endpoint, ['mkdir', '-p', output])
    seconds = min(300, experiment['seconds'])
    # Leave headroom for fewer callbacks than the nominal count in the shortened profile.
    trim = min(experiment['execution_trim'], seconds * LOAD_HZ // 4)
    (directory / 'config.json').write_text(
        json.dumps({'seconds': seconds, 'trim_each_end': trim}) + '\n'
    )
    args = [
        endpoint['binary'],
        '--profile-load',
        '--run-id',
        str(run),
        '--seconds',
        str(seconds),
        '--output',
        output,
        '--interface',
        endpoint['interface'],
        '--load-cpu',
        str(experiment['load_cpu']),
        '--load-sms',
        str(experiment['load_sms']),
        '--housekeeping-cpu',
        str(endpoint['housekeeping_cpu']),
    ]
    for role in ['controller', 'observer']:
        args += [
            '--' + role + '-ip',
            str(ipaddress.ip_interface(config[role]['test_address']).ip),
            '--' + role + '-mac',
            config[role]['mac'],
        ]
    process = None
    try:
        process = start(
            endpoint,
            args,
            directory / 'controller.log',
            'LOAD_PROFILE_READY',
            output + '/profile.pid',
            cuda_connections=32,
        )
        process[1].wait(timeout=seconds + 90)
        if process[1].returncode:
            raise RuntimeError('The standalone GPU load profile failed.')
    finally:
        try:
            if process is not None:
                stop(process)
        finally:
            subprocess.run(
                ['scp', '-q', '-r', endpoint['ssh'] + ':' + output + '/.', str(directory)],
                timeout=180,
                check=True,
            )


def record_build(endpoint, role, revision, directory):
    """Record the expected binary and linked libraries before starting the campaign."""
    binary = endpoint['binary']
    artifacts = directory / 'build-records' / role
    artifacts.mkdir(parents=True, mode=0o700)
    source = endpoint['ssh'] + ':' + endpoint['build_record'].rstrip('/') + '/'
    subprocess.run(
        [
            'scp',
            '-q',
            *(source + name for name in (*artifact_names(role), 'manifest.json')),
            str(artifacts),
        ],
        check=True,
    )
    manifest = read_record(artifacts, role)
    dependencies = remote(endpoint, ['sudo', '-n', 'ldd', binary])
    if 'not found' in dependencies:
        (directory / (role + '-binary.txt')).write_text(dependencies, encoding='utf-8')
        raise RuntimeError(f'Missing runtime libraries on the {role}. See its binary record.')
    digest = remote(endpoint, ['sha256sum', endpoint['binary']]).split()[0]
    info = parse_build_info(remote(endpoint, ['sudo', '-n', binary, '--build-info']))
    if info.get('endpoint') != role or not info.get('revision'):
        raise RuntimeError(f'The {role} binary does not report its build identity. Rebuild it.')
    (directory / (role + '-binary.txt')).write_text(
        f'{digest}  {binary}\n{dependencies}', encoding='utf-8'
    )
    # These are the libraries resolved in the launch environment before a trial.
    library_prefixes = (
        'libholoscan',
        'libholomq.',
        'libiceoryx2',
        'libcuda.',
        'libcudart.',
        'libcublas.',
        'libethernet_',
        'libibverbs.',
        'libxdp.',
        'libbpf.',
    )
    libraries = {}
    for line in dependencies.splitlines():
        library = line.split('=>', 1)
        if len(library) == 2 and library[0].strip().startswith(library_prefixes):
            path = library[1].strip().rsplit(' (', 1)[0]
            libraries[library[0].strip()] = {
                'path': path,
                'sha256': remote(endpoint, ['sha256sum', path]).split()[0],
            }
    runtime = None
    if role == 'controller':
        runtime = json.loads(
            remote(
                endpoint,
                [
                    'sudo',
                    '-n',
                    'python3',
                    endpoint['workdir'] + '/scripts/runtime_record.py',
                    '--binary',
                    binary,
                    '--record',
                    endpoint['build_record'].rstrip('/') + '/runtime.json',
                    '--record-sha256',
                    sha256(artifacts / 'runtime.json'),
                ],
            )
        )
    record = {
        'sha256': digest,
        'build': info,
        'matches_runner_revision': info['revision'] == revision,
        'preflight_libraries': libraries,
        'verified_runtime': runtime,
    }
    (directory / (role + '-build.json')).write_text(
        json.dumps(record, indent=2) + '\n', encoding='utf-8'
    )
    if (binary, digest, info) != (
        manifest['installed_binary'],
        manifest['binary_sha256'],
        manifest['build_info'],
    ):
        raise RuntimeError(f'The installed {role} binary differs from its build record.')
    return digest


def check_trial_builds(config, directory, phase, roles):
    evidence = {}
    for role in roles:
        endpoint = config[role]
        expected = endpoint['binary_sha256']
        record = {'binary': endpoint['binary'], 'expected_sha256': expected}
        try:
            output = remote(endpoint, ['sha256sum', endpoint['binary']])
            match = re.match(r'^([0-9a-f]{64})\s', output)
            observed = match[1] if match else None
            if observed is None:
                raise ValueError('No executable SHA-256 was returned.')
            record.update(
                observed_sha256=observed, status='passed' if observed == expected else 'failed'
            )
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            record.update(status='unverified', reason=str(error))
        evidence[role] = record
    path = directory / f'build-{phase}.json'
    path.write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    problems = [role for role, record in evidence.items() if record['status'] != 'passed']
    if problems:
        raise RuntimeError(
            f'Executable identity check {phase} the trial failed for '
            + ', '.join(problems)
            + f'. See {path.name}.'
        )


@contextmanager
def verify_trial_builds(config, directory, roles):
    check_trial_builds(config, directory, 'before', roles)
    try:
        yield
    finally:
        check_trial_builds(config, directory, 'after', roles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int)
    parser.add_argument('--check-config', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.seconds:
        config['experiment']['seconds'] = args.seconds
        if args.seconds < 60:
            config['experiment']['execution_trim'] = 10
    validate(config)
    if args.check_config:
        print('The configuration is valid. No host was contacted or changed.')
        return
    check_privileges(config)
    args.output.mkdir(parents=True, exist_ok=False)
    identity = subprocess.run(
        ['git', '-C', str(HERE.parents[2]), 'rev-parse', 'HEAD'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    sources = {
        str(p.relative_to(HERE.parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in HERE.parent.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts
    }
    (args.output / 'source-manifest.json').write_text(
        json.dumps({'isaac_os_commit': identity, 'application_sha256': sources}, indent=2) + '\n'
    )
    for role in ['controller', 'observer']:
        config[role]['state_file'] = (
            config[role]['workdir'] + '/campaign-' + str(time.time_ns()) + '.json'
        )
    (args.output / 'campaign.json').write_text(json.dumps(config, indent=2) + '\n')
    # Keep the upstream CPU stress helper as the single implementation.
    stress = HERE.parents[2] / 'common/benchmark_tools/cpu_contention_load.py'
    host_checker = HERE.parents[2] / 'tools/host_preflight.py'
    prepared = []
    try:
        for role in ROLES:
            endpoint = config[role]
            remote(endpoint, ['mkdir', '-p', endpoint['workdir'] + '/scripts'])
            subprocess.run(
                [
                    'scp',
                    '-q',
                    str(HERE / 'host.py'),
                    str(HERE / 'launch.py'),
                    str(HERE / 'runtime_record.py'),
                    str(host_checker),
                    str(stress),
                    endpoint['ssh'] + ':' + endpoint['workdir'] + '/scripts/',
                ],
                check=True,
            )
        require_host_reports(
            [
                save_host_report(
                    config, role, 'preflight', args.output / (role + '-preflight.json')
                )
                for role in ROLES
            ]
        )
        for role in ROLES:
            endpoint = config[role]
            endpoint['binary_sha256'] = record_build(endpoint, role, identity, args.output)
        for role in ROLES:
            endpoint = config[role]
            prepared.append(role)
            require_host_reports(
                [save_host_report(config, role, 'apply', args.output / (role + '-setup.json'))]
            )
        profile_load(config, args.output)
        for backend in ['cpu-ik', 'gpu-ik']:
            for scenario in ['alone', 'shared', 'isolated']:
                status = {
                    'backend': backend,
                    'scenario': scenario,
                    'started_utc': datetime.now(timezone.utc).isoformat(),
                }
                (args.output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
                trial(config, args.output, backend, scenario)
        (args.output / 'status.json').write_text(json.dumps({'complete': True}) + '\n')
    except BaseException as error:
        (args.output / 'status.json').write_text(
            json.dumps({'complete': False, 'error': str(error)}, indent=2) + '\n'
        )
        raise
    finally:
        errors = []
        for role in reversed(prepared):
            endpoint = config[role]
            if endpoint.get('shutdown_unconfirmed'):
                errors.append(
                    {
                        'host': role,
                        'error': 'Host restoration deferred. Remote shutdown is unconfirmed.',
                    }
                )
                continue
            try:
                host(endpoint, 'restore', endpoint['state_file'], role == 'controller')
            except Exception as error:  # pylint: disable=broad-exception-caught
                # Attempt the remaining cleanup steps even after an unexpected error.
                errors.append({'host': role, 'error': str(error)})
        (args.output / 'restoration.json').write_text(
            json.dumps({'errors': errors}, indent=2) + '\n'
        )
        if errors:
            raise RuntimeError('Host restoration was incomplete. See restoration.json.')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('The campaign was stopped. Restoring hosts.'))
    main()
