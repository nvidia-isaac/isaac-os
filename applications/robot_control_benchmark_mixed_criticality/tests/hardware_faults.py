#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise interrupted measurements and SSH disconnects on prepared benchmark hosts."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from threading import Timer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
# pylint: disable=wrong-import-position
import campaign


def run_fault(config, output, mode):
    kind, role = mode.split('-', 1)
    profile = role == 'profile'
    scenario = 'shared' if role == 'stress' else 'alone'
    case = output / ('load_baseline' if profile else f'cpu_ik/{scenario}')
    handles = {}
    evidence = {'fault': mode, 'injected': False, 'confirmed_shutdown': []}
    timer = None
    original_start, original_stop, original_remote = campaign.start, campaign.stop, campaign.remote
    original_trial = campaign.trial

    def inject_fault(handle):
        endpoint, ssh, _, pidfile = handle
        try:
            if kind == 'disconnect':
                if ssh.poll() is not None:
                    raise RuntimeError('The SSH connection exited before fault injection.')
                ssh.kill()
            else:
                signum = signal.SIGTERM if profile else signal.SIGINT
                pid = int(original_remote(endpoint, ['cat', pidfile], timeout=7))
                original_remote(
                    endpoint, ['sudo', '-n', 'kill', f'-{signum.name}', str(pid)], timeout=7
                )
            evidence['injected'] = True
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            evidence['injection_error'] = str(error)

    def schedule(handle):
        nonlocal timer
        timer = Timer(4, inject_fault, args=(handle,))
        timer.start()

    def start(*args, **kwargs):
        handle = original_start(*args, **kwargs)
        name = Path(handle[3]).stem
        handles[name] = handle
        if profile and name == 'profile':
            schedule(handle)
        return handle

    def remote(endpoint, args, *options, **kwargs):
        result = original_remote(endpoint, args, *options, **kwargs)
        if not profile and args[0] == 'touch' and str(args[-1]).endswith('/start-observer'):
            schedule(handles[role])
        return result

    def stop(handle):
        endpoint, _, _, pidfile = handle
        name = Path(pidfile).stem
        if kind == 'disconnect' and name == role:
            # Observe the launcher's own hangup cleanup before the runner sends a stop.
            probe = """
import json, runpy, sys, time
from pathlib import Path
helpers = runpy.run_path(sys.argv[1])
owner = json.loads(helpers['owner_file'](Path(sys.argv[2])).read_text())
deadline = time.monotonic() + 16
while helpers['group_active'](owner):
    if time.monotonic() >= deadline:
        sys.exit('The workload survived the SSH disconnect.')
    time.sleep(0.1)
"""
            try:
                original_remote(
                    endpoint,
                    [
                        'sudo',
                        '-n',
                        'python3',
                        '-c',
                        probe,
                        endpoint['workdir'] + '/scripts/launch.py',
                        pidfile,
                    ],
                    timeout=25,
                )
                evidence['launcher_shutdown_confirmed'] = True
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                evidence['launcher_shutdown_error'] = str(error)
        original_stop(handle)
        evidence['confirmed_shutdown'].append(name)

    def trial(config, root, backend, requested_scenario):
        if not profile and (backend, requested_scenario) == ('cpu-ik', scenario):
            original_trial(config, root, backend, requested_scenario)

    argv = ['campaign.py', '--config', str(config), '--output', str(output), '--seconds', '12']
    try:
        with (
            patch.object(campaign, 'start', start),
            patch.object(campaign, 'stop', stop),
            patch.object(campaign, 'remote', remote),
            patch.object(campaign, 'trial', trial),
            patch.object(sys, 'argv', argv),
        ):
            campaign.main()
    except RuntimeError as error:
        evidence['campaign_error'] = str(error)
    finally:
        if timer is not None:
            timer.join()
        if output.exists():
            (output / 'fault-evidence.json').write_text(
                json.dumps(evidence, indent=2) + '\n', encoding='utf-8'
            )
    validate_fault(case, output, evidence, kind=kind, profile=profile, scenario=scenario)


def validate_fault(case, output, evidence, *, kind, profile, scenario):
    if not evidence['injected'] or 'campaign_error' not in evidence:
        raise RuntimeError(f'The fault did not produce a failed campaign. See {output}.')
    if json.loads((case / 'validation.json').read_text(encoding='utf-8'))['status'] != 'failed':
        raise RuntimeError(f'The interrupted case was not marked failed. See {case}.')
    expected = {'profile'} if profile else {'controller', 'observer'}
    if scenario == 'shared':
        expected.add('stress')
    if not expected <= set(evidence['confirmed_shutdown']):
        raise RuntimeError(f'Endpoint shutdown was not confirmed. See {output}.')
    if kind == 'disconnect' and not evidence.get('launcher_shutdown_confirmed'):
        raise RuntimeError(f'Launcher hangup cleanup was not confirmed. See {output}.')
    if json.loads((output / 'restoration.json').read_text(encoding='utf-8'))['errors']:
        raise RuntimeError(f'Host restoration was incomplete. See {output}.')
    if kind == 'signal':
        trace = 'load.csv' if profile else 'controller.csv'
        log = (case / 'controller.log').read_text(encoding='utf-8')
        if not (case / trace).is_file() or 'before the measurement window completed' not in log:
            raise RuntimeError(f'The early exit did not preserve a partial trace. See {case}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        'mode',
        choices=(
            'signal-controller',
            'signal-profile',
            'disconnect-controller',
            'disconnect-observer',
            'disconnect-stress',
        ),
    )
    args = parser.parse_args()
    run_fault(args.config, args.output, args.mode)
    print(f'{args.mode}: failed the interrupted run, confirmed shutdown, and restored the hosts.')


if __name__ == '__main__':
    main()
