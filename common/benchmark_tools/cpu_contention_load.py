#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Supervise one stress-ng CPU worker per requested CPU on a Linux host."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

LOGGER = logging.getLogger(__name__)


def parse_cpus(value: str) -> tuple[int, ...]:
    """Parse a non-empty, duplicate-free comma-separated CPU list."""
    try:
        cpus = tuple(int(item) for item in value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('CPUs must be comma-separated integers.') from error
    if not cpus or min(cpus) < 0 or len(set(cpus)) != len(cpus):
        raise argparse.ArgumentTypeError('CPUs must be unique non-negative integers.')
    return cpus


def child_pids(parent: int) -> list[int]:
    """Find children, including on kernels without CONFIG_CHECKPOINT_RESTORE."""
    children = Path(f'/proc/{parent}/task/{parent}/children')
    try:
        return [int(pid) for pid in children.read_text(encoding='utf-8').split()]
    except FileNotFoundError:
        pass
    result = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / 'stat').read_text(encoding='utf-8')
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = stat[stat.rindex(')') + 2 :].split()
        if int(fields[1]) == parent:
            result.append(int(entry.name))
    return result


def active_worker(parent: int, cpu: int) -> int | None:
    """Find a live CPU stressor that has consumed CPU time with the required affinity."""
    try:
        for pid in child_pids(parent):
            stat = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8')
            # The comm field can contain spaces; fields after it begin at field 3 (state).
            fields = stat[stat.rindex(')') + 2 :].split()
            if (
                Path(f'/proc/{pid}/comm').read_text(encoding='utf-8').strip() == 'stress-ng-cpu'
                and fields[0] not in ('Z', 'X', 'T', 't')
                and int(fields[11]) + int(fields[12]) > 0
                and os.sched_getaffinity(pid) == {cpu}
                and os.sched_getscheduler(pid) == os.SCHED_OTHER
                and os.getpriority(os.PRIO_PROCESS, pid) == 0
            ):
                return pid
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def worker_exited(worker: subprocess.Popen) -> bool:
    """Observe exit without releasing the PID used to own the stressor process group."""
    # WNOHANG returns None for a running child; WNOWAIT preserves exited children for cleanup.
    return bool(os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))


def stop_workers(workers: list[subprocess.Popen], *, own_groups: bool = True) -> None:
    """Stop owned groups before reaping their supervisors, preventing PID reuse races."""
    send_signal = os.killpg if own_groups else os.kill
    for worker in workers:
        try:
            send_signal(worker.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not all(worker_exited(worker) for worker in workers):
        time.sleep(0.05)
    for worker in workers:
        try:
            send_signal(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.wait()


def wait_for_workers(
    cpus: tuple[int, ...], workers: list[subprocess.Popen], stopping: Callable[[], bool]
) -> list[int | None] | None:
    """Wait for pinned workers and warmup; interruption returns without publishing readiness."""
    deadline = time.monotonic() + 10.0
    stable_since = None
    while not stopping():
        if any(worker_exited(worker) for worker in workers):
            raise RuntimeError('CPU contention exited before becoming ready. Check the load log.')
        pids = [active_worker(worker.pid, cpu) for cpu, worker in zip(cpus, workers)]
        if all(pid is not None for pid in pids):
            if stable_since is None:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= 1.0:
                return pids
        else:
            stable_since = None
        if time.monotonic() >= deadline:
            raise RuntimeError('CPU contention did not become active on every requested CPU.')
        time.sleep(0.05)
    return None


def validate_requested_cpus(cpus: set[int]) -> None:
    """Ask the kernel to validate placement, then restore inherited affinity."""
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != cpus:
            raise RuntimeError('The kernel does not permit every requested contention CPU.')
    finally:
        os.sched_setaffinity(0, original)


def check_ready_workers(path: Path, cpus: tuple[int, ...], parent: int) -> None:
    """Check actual workers synchronously instead of trusting a stale ready marker."""
    lines = path.read_text(encoding='utf-8').splitlines()
    if parent <= 0 or f'parent={parent}' not in lines:
        raise RuntimeError('CPU contention readiness does not match the running supervisor.')
    os.kill(parent, 0)
    placements = [
        dict(item.split('=') for item in row.split(',')) for row in lines if row.startswith('cpu=')
    ]
    if sorted(int(row['cpu']) for row in placements) != sorted(cpus):
        raise RuntimeError('CPU contention evidence does not cover every requested CPU.')
    supervisors = set(child_pids(parent))
    for row in placements:
        cpu, pid, supervisor = (int(row[key]) for key in ('cpu', 'pid', 'supervisor'))
        if supervisor not in supervisors or active_worker(supervisor, cpu) != pid:
            raise RuntimeError(f'CPU contention on CPU {cpu} is no longer healthy.')


def worker_runtime(pid: int) -> dict:
    """Read the worker's main thread through an open task directory to prevent reuse."""
    task = f'/proc/{pid}/task/{pid}'
    try:
        descriptor = os.open(task, os.O_RDONLY | os.O_DIRECTORY)
        try:

            def read(name):
                with os.fdopen(os.open(name, os.O_RDONLY, dir_fd=descriptor)) as stream:
                    return stream.read()

            stat = read('stat')
            fields = stat[stat.rindex(')') + 2 :].split()
            values = read('schedstat').split()
            if len(values) != 3 or any(not value.isdecimal() for value in values):
                raise ValueError('Expected three non-negative scheduler counters.')
            runtime, wait, events = map(int, values)
            final = read('stat')
            final_fields = final[final.rindex(')') + 2 :].split()
            if fields[19] != final_fields[19] or final_fields[0] in ('Z', 'X'):
                raise ValueError('The worker exited or changed identity during sampling.')
            return {
                'tid': pid,
                'accounting_source': 'proc_task_schedstat',
                'runtime_ns': runtime,
                'runqueue_wait_ns': wait,
                'scheduling_events': events,
                'sample_monotonic_ns': time.monotonic_ns(),
                'start_ticks': int(fields[19]),
                'cpu_ticks': int(fields[11]) + int(fields[12]),
            }
        finally:
            os.close(descriptor)
    except (OSError, ValueError, IndexError) as error:
        raise RuntimeError(
            f'CPU runtime measurement failed for PID/TID {pid} at {task}: {error}'
        ) from error


def snapshot_workers(path: Path, cpus: tuple[int, ...], parent: int) -> dict:
    """Capture live worker identities, placement and CPU usage outside the timed window."""
    check_ready_workers(path, cpus, parent)
    workers = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.startswith('cpu='):
            continue
        row = dict(item.split('=') for item in line.split(','))
        pid = int(row['pid'])
        runtime = worker_runtime(pid)
        workers.append(
            {
                **{key: int(value) for key, value in row.items()},
                **runtime,
                'affinity': sorted(os.sched_getaffinity(pid)),
                'policy': os.sched_getscheduler(pid),
                'nice': os.getpriority(os.PRIO_PROCESS, pid),
            }
        )
    check_ready_workers(path, cpus, parent)
    return {
        'parent': parent,
        'clock_ticks_per_second': os.sysconf('SC_CLK_TCK'),
        'monotonic_ns': time.monotonic_ns(),
        'workers': workers,
    }


def main() -> int:
    """Run or validate the pinned stress workload and clean up owned processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=parse_cpus, required=True)
    parser.add_argument('--housekeeping-cpu', type=int, required=True)
    parser.add_argument('--ready-file', type=Path, required=True)
    parser.add_argument('--check-ready', action='store_true')
    parser.add_argument(
        '--snapshot', action='store_true', help='Print worker evidence as JSON with --check-ready.'
    )
    parser.add_argument(
        '--inherit-process-group',
        action='store_true',
        help='Keep stressors in the campaign-owned supervisor process group.',
    )
    parser.add_argument('--parent-pid', type=int, default=0)
    args = parser.parse_args()
    if args.check_ready:
        if args.snapshot:
            print(json.dumps(snapshot_workers(args.ready_file, args.cpus, args.parent_pid)))
        else:
            check_ready_workers(args.ready_file, args.cpus, args.parent_pid)
        return 0
    args.ready_file.unlink(missing_ok=True)
    if args.housekeeping_cpu < 0 or args.housekeeping_cpu in args.cpus:
        parser.error('The housekeeping CPU must be non-negative and separate from load CPUs.')
    executable = shutil.which('stress-ng')
    if executable is None:
        parser.error('stress-ng is missing. Install the Ubuntu stress-ng package on the host.')
    validate_requested_cpus({*args.cpus, args.housekeeping_cpu})
    os.sched_setaffinity(0, {args.housekeeping_cpu})
    # Stressors inherit this policy and priority; readiness verifies each actual worker.
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.setpriority(os.PRIO_PROCESS, 0, 0)
    subprocess.run([executable, '--version'], check=True, timeout=5)
    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        """Request cooperative shutdown without interrupting worker cleanup."""
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    workers: list[subprocess.Popen] = []
    try:
        for cpu in args.cpus:
            if stopping:
                return 1
            command = [
                executable,
                '--cpu',
                '1',
                '--cpu-method',
                'int64',
                '--cpu-load',
                '100',
                '--taskset',
                str(cpu),
                '--timeout',
                '0',
                '--metrics-brief',
            ]
            LOGGER.info('Starting CPU contention on CPU %s using %s.', cpu, executable)
            # All processes are waited on in stop_workers, including partial startup failures.
            # pylint: disable=consider-using-with
            workers.append(
                subprocess.Popen(command, start_new_session=not args.inherit_process_group)
            )
            # pylint: enable=consider-using-with
        pids = wait_for_workers(args.cpus, workers, lambda: stopping)
        if pids is None or stopping:
            return 1
        evidence = (
            f'parent={os.getpid()}\n'
            + 'backend=stress-ng\nmethod=int64\nload_percent=100\nscheduler=SCHED_OTHER\nnice=0\n'
            + '\n'.join(
                f'cpu={cpu},pid={pid},supervisor={worker.pid}'
                for cpu, pid, worker in zip(args.cpus, pids, workers)
            )
            + '\n'
        )
        LOGGER.info('CPU contention is ready on CPUs %s after a one-second warmup.', args.cpus)
        args.ready_file.write_text(evidence, encoding='utf-8')
        while not stopping:
            if any(
                worker_exited(worker) or active_worker(worker.pid, cpu) != pid
                for cpu, pid, worker in zip(args.cpus, pids, workers)
            ):
                raise RuntimeError('CPU contention stopped during the campaign. Discard this run.')
            time.sleep(0.1)
    finally:
        # Repeated interrupts must not abandon stress-ng descendants during cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            args.ready_file.unlink(missing_ok=True)
        finally:
            stop_workers(workers, own_groups=not args.inherit_process_group)
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        LOGGER.exception('CPU contention failed: %s', error)
        raise SystemExit(1) from error
