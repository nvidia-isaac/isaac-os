#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch an endpoint with a CPU idle-latency request and verify its executable."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import struct
import subprocess
import sys
import time


def process_stat(path):
    """Read state, process group, session and birth time from Linux procfs."""
    try:
        fields = path.read_text(encoding='utf-8', errors='replace').rpartition(') ')[2].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[0], int(fields[2]), int(fields[3]), int(fields[19])


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='utf-8').strip()


def owner_file(pid_file):
    return pid_file.with_suffix('.owner.json')


def group_active(owner):
    """Identify a still-running process in the session created by this launch."""
    pid = owner['pid']
    if owner['boot_id'] != boot_id():
        return False
    leader = process_stat(Path(f'/proc/{pid}/stat'))
    if leader and leader[3] != owner['start_ticks']:
        return False  # A recycled leader PID can only occur after the old group is gone.
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    for path in Path('/proc').glob('[0-9]*/stat'):
        stat = process_stat(path)
        if stat and stat[1:3] == (pid, pid) and stat[0] not in ('Z', 'X'):
            return True
    return False


def stop_group(owner):
    """Stop the owned session and confirm that it has no live processes."""
    for sig, timeout in ((signal.SIGINT, 10), (signal.SIGKILL, 5)):
        if not group_active(owner):
            return
        pid = owner['pid']
        try:
            leader = process_stat(Path(f'/proc/{pid}/stat'))
            if leader and leader[3] != owner['start_ticks']:
                return
            if sig == signal.SIGINT and leader and leader[0] not in ('Z', 'X'):
                # Let the stress supervisor acknowledge shutdown before its workers exit.
                os.kill(pid, sig)
            else:
                os.killpg(pid, sig)
        except ProcessLookupError:
            if not group_active(owner):
                return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not group_active(owner):
                return
            time.sleep(0.1)
    if group_active(owner):
        raise RuntimeError('The benchmark process group did not exit within the cleanup timeout.')


def wait_for_child(child, signal_fd, watch_stdin):
    """Wait for exit, launcher signals or an SSH channel close."""
    pid_fd = None
    with selectors.DefaultSelector() as selector:
        selector.register(signal_fd, selectors.EVENT_READ, 'stop')
        if watch_stdin:
            selector.register(sys.stdin.fileno(), selectors.EVENT_READ, 'stop')
        try:
            try:
                pid_fd = os.pidfd_open(child.pid)
            except OSError:
                pass  # Older kernels can still check the local child periodically.
            if pid_fd is not None:
                selector.register(pid_fd, selectors.EVENT_READ, 'exited')
            while child.poll() is None:
                events = selector.select(timeout=None if pid_fd is not None else 0.2)
                if any(key.data == 'stop' for key, _ in events):
                    break
        finally:
            if pid_fd is not None:
                os.close(pid_fd)


def executable_identity(pid):
    """Hash the running executable through an open procfs file, including a deleted image."""
    executable = Path('/proc') / str(pid) / 'exe'
    with executable.open('rb') as binary:
        digest = hashlib.sha256()
        for chunk in iter(lambda: binary.read(1024 * 1024), b''):
            digest.update(chunk)
        path = os.readlink(f'/proc/self/fd/{binary.fileno()}')
    return {'pid': pid, 'path': path, 'sha256': digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--housekeeping-cpu', type=int)
    parser.add_argument('--pid-file', type=Path, required=True)
    parser.add_argument('--stop', action='store_true')
    parser.add_argument('--watch-stdin', action='store_true')
    parser.add_argument('--expected-sha256')
    parser.add_argument('--cuda-connections')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.stop:
        stop_group(json.loads(owner_file(args.pid_file).read_text(encoding='utf-8')))
        return 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.housekeeping_cpu is None:
        parser.error('Specify the endpoint command and housekeeping CPU.')
    os.sched_setaffinity(0, {args.housekeeping_cpu})
    environment = os.environ.copy()
    if args.cuda_connections:
        environment['CUDA_DEVICE_MAX_CONNECTIONS'] = args.cuda_connections
    read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    signal.set_wakeup_fd(write_fd)
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: None)
        with open('/dev/cpu_dma_latency', 'wb', buffering=0) as latency:
            latency.write(struct.pack('i', 0))
            # Reap explicitly so a failed shutdown never waits indefinitely.
            child = subprocess.Popen(  # pylint: disable=consider-using-with
                command, env=environment, start_new_session=True, stdin=subprocess.DEVNULL
            )
            owner = None
            try:
                stat = process_stat(Path(f'/proc/{child.pid}/stat'))
                if stat is None:
                    raise RuntimeError('The endpoint exited before its process could be recorded.')
                owner = {'pid': child.pid, 'start_ticks': stat[3], 'boot_id': boot_id()}
                record = owner_file(args.pid_file)
                temporary = record.with_suffix('.tmp')
                temporary.write_text(json.dumps(owner) + '\n', encoding='utf-8')
                temporary.replace(record)
                args.pid_file.write_text(str(child.pid), encoding='utf-8')
                if args.expected_sha256:
                    identity = executable_identity(child.pid)
                    identity['matches_preflight'] = identity['sha256'] == args.expected_sha256
                    args.pid_file.with_name(args.pid_file.stem + '-executed.json').write_text(
                        json.dumps(identity, indent=2) + '\n', encoding='utf-8'
                    )
                    if not identity['matches_preflight']:
                        raise RuntimeError(
                            'The running executable differs from the preflight record.'
                        )
                    print('Endpoint executable verified.', flush=True)
                wait_for_child(child, read_fd, args.watch_stdin)
            finally:
                if owner is not None:
                    stop_group(owner)
                else:
                    # Until reaped, the child PID still belongs to this launcher.
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                child.wait(timeout=5)
            return child.returncode
    finally:
        signal.set_wakeup_fd(-1)
        os.close(read_fd)
        os.close(write_fd)


if __name__ == '__main__':
    raise SystemExit(main())
