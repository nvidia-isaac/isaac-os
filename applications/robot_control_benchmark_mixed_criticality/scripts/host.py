#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect a Linux endpoint and save/restore the benchmark's temporary host settings."""

import argparse
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

# The campaign copies the shared checker beside this script on each endpoint.
sys.path.append(str(Path(__file__).resolve().parents[3] / 'tools'))
# pylint: disable=wrong-import-position
from host_preflight import NOHZ_FULL_PATH
from host_preflight import collect_report
from host_preflight import kernel_evidence
from host_preflight import parse_cmdline_cpu_option
from host_preflight import parse_cpu_list
from launch import boot_id
from launch import process_stat


def command(*args, check=True):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if check and result.returncode:
        raise RuntimeError(f'{args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def irq_numbers(interface):
    root = Path('/sys/class/net') / interface / 'device/msi_irqs'
    numbers = {int(p.name) for p in root.glob('*')}
    for line in Path('/proc/interrupts').read_text(encoding='utf-8').splitlines():
        if interface in line or ('mgbe' in interface and interface.split('_')[0] in line):
            number = line.split(':')[0].strip()
            if number.isdecimal():
                numbers.add(int(number))
    return sorted(numbers)


def restore_irq_scheduler(tid, prior, current_boot):
    if prior.get('boot_id') != current_boot:
        return
    tid = int(tid)
    stat = process_stat(Path(f'/proc/{tid}/stat'))
    if stat and stat[3] == prior.get('start_ticks'):
        try:
            os.sched_setscheduler(tid, prior['policy'], os.sched_param(prior['priority']))
        except ProcessLookupError:
            pass  # The IRQ thread exited during restoration.


def inspect(interface):
    return {
        'kernel': command('uname', '-r'),
        'architecture': command('uname', '-m'),
        'boot_arguments': Path('/proc/cmdline').read_text(encoding='utf-8').strip(),
        'isolated_cpus': Path('/sys/devices/system/cpu/isolated')
        .read_text(encoding='utf-8')
        .strip(),
        'link': json.loads(command('ip', '-j', 'address', 'show', 'dev', interface)),
        'ethtool': command('ethtool', interface, check=False),
        'driver': command('ethtool', '-i', interface, check=False),
        'coalescing': command('ethtool', '-c', interface, check=False),
        'fec': command('ethtool', '--show-fec', interface, check=False),
        'timestamp_capabilities': command('ethtool', '-T', interface, check=False),
        'default_irq_mask': Path('/proc/irq/default_smp_affinity')
        .read_text(encoding='utf-8')
        .strip(),
        'workqueue_masks': {
            p: Path(p).read_text(encoding='utf-8').strip()
            for p in glob.glob('/sys/devices/virtual/workqueue/*/cpumask')
            + ['/sys/devices/virtual/workqueue/cpumask']
        },
        'irqs': {
            str(i): Path(f'/proc/irq/{i}/effective_affinity_list')
            .read_text(encoding='utf-8')
            .strip()
            for i in irq_numbers(interface)
        },
        'cpu_frequencies': {
            p: Path(p).read_text(encoding='utf-8').strip()
            for p in glob.glob('/sys/devices/system/cpu/cpufreq/policy*/scaling_*freq')
        },
        'power': command('nvpmodel', '-q', check=False) if shutil.which('nvpmodel') else None,
        'clock_readback': command('jetson_clocks', '--show', check=False)
        if shutil.which('jetson_clocks')
        else None,
    }


def verify_isolation(isolated, housekeeping):
    online = parse_cpu_list(Path('/sys/devices/system/cpu/online').read_text(encoding='utf-8'))
    observed = parse_cpu_list(Path('/sys/devices/system/cpu/isolated').read_text(encoding='utf-8'))
    if not isolated or not housekeeping or not (isolated | housekeeping) <= online:
        raise RuntimeError('The configured worker and housekeeping CPUs must be online.')
    if not isolated <= observed or housekeeping & observed:
        raise RuntimeError(
            'The configured worker and housekeeping CPUs do not match CPU isolation.'
        )


def kernel_requirements(isolated, require_rt, *, require_af_xdp=False):
    """Check kernel support, boot parameters, and the effective tickless CPU mask."""
    checks = {}

    def record(name, ok, reason):
        status = 'unverified' if ok is None else ('passed' if ok else 'failed')
        checks[name] = {'status': status, 'reason': reason}

    try:
        evidence = kernel_evidence(require_rt=False)
    except (OSError, ValueError) as error:
        record('kernel_evidence', None, str(error))
        evidence = None
    if evidence:
        flags = evidence['kernel_config']
        for option in ('CONFIG_NO_HZ_FULL', 'CONFIG_RCU_NOCB_CPU'):
            flag = flags[option]
            record(option, None if flag is None else flag == 'y', f'Running kernel config: {flag}')
        if require_rt:
            realtime = evidence['realtime_sysfs']
            ok = realtime == '1' if realtime in ('0', '1') else None
            if ok is None and flags['CONFIG_PREEMPT_RT'] == 'n':
                ok = False
            record('preempt_rt', ok, f'/sys/kernel/realtime: {realtime}')
        boot = evidence['kernel_cmdline']
        for option in ('nohz_full', 'rcu_nocbs'):
            try:
                cpus = parse_cmdline_cpu_option(boot, option)
                record(option, isolated <= cpus, f'CPUs requested at boot: {sorted(cpus)}')
            except (RuntimeError, ValueError) as error:
                record(option, False, str(error))
        record('rcu_nocb_poll', 'rcu_nocb_poll' in boot.split(), 'Boot parameter required')
    if require_af_xdp:
        flag = evidence['kernel_config'].get('CONFIG_XDP_SOCKETS') if evidence else None
        if flag is None:
            reason = (
                'AF_XDP socket support is unverified. Make the running kernel configuration '
                'readable and confirm CONFIG_XDP_SOCKETS=y before running the controller.'
            )
        elif flag != 'y':
            reason = (
                'The running kernel does not enable AF_XDP sockets. '
                'Boot a kernel built with CONFIG_XDP_SOCKETS=y before running the controller.'
            )
        else:
            reason = 'The running kernel enables AF_XDP sockets (CONFIG_XDP_SOCKETS=y).'
        record('CONFIG_XDP_SOCKETS', None if flag is None else flag == 'y', reason)
    effective = None
    try:
        raw = NOHZ_FULL_PATH.read_text(encoding='utf-8').strip()
        effective = set() if raw == '(null)' else parse_cpu_list(raw)
        record('effective_nohz_full', isolated <= effective, f'CPUs in sysfs: {sorted(effective)}')
    except (OSError, ValueError) as error:
        record('effective_nohz_full', None, str(error))
    return {
        'required_isolated_cpus': sorted(isolated),
        'effective_nohz_full_cpus': None if effective is None else sorted(effective),
        'require_preempt_rt': require_rt,
        'require_af_xdp': require_af_xdp,
        'kernel_evidence': evidence,
        'checks': checks,
    }


def endpoint_requirements(args):
    isolated = parse_cpu_list(args.isolated_cpus)
    housekeeping = parse_cpu_list(args.housekeeping_cpus)
    report = kernel_requirements(
        isolated, args.controller or args.require_preempt_rt, require_af_xdp=args.controller
    )
    checks = report['checks']
    try:
        verify_isolation(isolated, housekeeping)
        checks['cpu_isolation'] = {'status': 'passed'}
    except (OSError, ValueError) as error:
        checks['cpu_isolation'] = {'status': 'unverified', 'reason': str(error)}
    except RuntimeError as error:
        checks['cpu_isolation'] = {'status': 'failed', 'reason': str(error)}
    idle_device = Path('/dev/cpu_dma_latency').is_char_device()
    checks['cpu_dma_latency'] = {
        'status': 'passed' if idle_device else 'unverified',
        'reason': '/dev/cpu_dma_latency is required',
    }
    return report


def verification_status(report):
    statuses = {check['status'] for check in report['checks'].values()}
    return next((status for status in ('failed', 'unverified') if status in statuses), 'passed')


def record_inspection(report, interface):
    try:
        report.update(inspect(interface))
    except (OSError, ValueError, RuntimeError) as error:
        report['checks']['host_inspection'] = {'status': 'unverified', 'reason': str(error)}


def preflight(args):
    """Record applicable read-only checks before the campaign changes either host."""
    observed = endpoint_requirements(args)
    record_inspection(observed, args.interface)
    if args.controller:
        observed['thor_reference'] = collect_report()
        observed['platform_releases'] = {}
        for name, keys in (

            ('/etc/nv_tegra_release', ('# R',)),
        ):
            path = Path(name)
            if path.exists():
                observed['platform_releases'][name] = [
                    line
                    for line in path.read_text(encoding='utf-8').splitlines()
                    if line.startswith(keys)
                ]
        if shutil.which('nvidia-smi'):
            observed['gpu'] = command(
                'nvidia-smi',
                '--query-gpu=name,driver_version',
                '--format=csv,noheader',
                check=False,
            )
    else:
        rdma_networks = Path('/sys/class/infiniband') / args.rdma_device / 'device' / 'net'
        observed['rdma_device'] = args.rdma_device
        observed['rdma_netdevices'] = sorted(p.name for p in rdma_networks.glob('*'))
        if observed['rdma_netdevices'] and args.interface not in observed['rdma_netdevices']:
            observed['checks']['rdma_device'] = {
                'status': 'failed',
                'reason': 'The observer interface does not belong to its configured RDMA device.',
            }
    observed['status'] = verification_status(observed)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action', choices=['inspect', 'preflight', 'apply', 'refresh-irqs', 'restore']
    )
    parser.add_argument('--interface', required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--isolated-cpus', default='8-13')
    parser.add_argument('--housekeeping-cpus', default='0-7')
    parser.add_argument('--controller', action='store_true')
    parser.add_argument('--require-preempt-rt', action='store_true')
    parser.add_argument('--rdma-device', default='')
    parser.add_argument('--irq-priority', type=int, default=95)
    args = parser.parse_args()
    if args.action == 'inspect':
        report = inspect(args.interface)
        report['kernel_evidence'] = kernel_evidence(require_rt=False)
        print(json.dumps(report, indent=2))
        return
    if args.action == 'preflight':
        print(json.dumps(preflight(args), indent=2))
        return
    if os.geteuid():
        raise RuntimeError('Run host configuration as root.')
    state = (
        json.loads(args.state.read_text(encoding='utf-8'))
        if args.state.exists()
        else {'writes': {}, 'services': {}, 'irq_threads': {}}
    )

    def save():
        args.state.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.state.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.state)

    def write(path, value):
        file = Path(path)
        if path not in state['writes']:
            state['writes'][path] = file.read_text(encoding='utf-8').strip()
            save()
        file.write_text(str(value), encoding='utf-8')

    if args.action == 'restore':
        errors = []
        for path, value in reversed(list(state['writes'].items())):
            try:
                if path.startswith('/proc/irq/') and not Path(path).exists():
                    continue
                Path(path).write_text(value, encoding='utf-8')
            except OSError as error:
                errors.append(str(error))
        if state['irq_threads']:
            current_boot = boot_id()
            for tid, prior in state['irq_threads'].items():
                try:
                    restore_irq_scheduler(tid, prior, current_boot)
                except OSError as error:
                    errors.append(str(error))
        if state.get('clock_store'):
            try:
                command('jetson_clocks', '--restore', state['clock_store'])
            except (OSError, RuntimeError) as error:
                errors.append(str(error))
        for service, active in state['services'].items():
            if active:
                try:
                    command('systemctl', 'start', service)
                except (OSError, RuntimeError) as error:
                    errors.append(str(error))
        if errors:
            raise RuntimeError('Some settings could not be restored: ' + '; '.join(errors))
        state['restored'] = True
        save()
        return
    if state.get('restored'):
        raise RuntimeError('Use a new state file for a new campaign.')
    housekeeping = parse_cpu_list(args.housekeeping_cpus)
    verification = endpoint_requirements(args)
    verification['status'] = verification_status(verification)
    if verification['status'] != 'passed':
        print(json.dumps(verification, indent=2))
        return
    if args.action == 'apply':
        if args.state.exists():
            raise RuntimeError(
                'A state file already exists. Restore it or choose a new campaign directory.'
            )
        save()
        for service in ['irqbalance'] + (['display-manager'] if args.controller else []):
            active = command('systemctl', 'is-active', service, check=False) == 'active'
            state['services'][service] = active
            save()
            if active:
                command('systemctl', 'stop', service)
        if args.controller and shutil.which('jetson_clocks'):
            state['clock_store'] = str(args.state) + '.clocks'
            save()
            command('jetson_clocks', '--store', state['clock_store'])
            result = subprocess.run(['jetson_clocks'], capture_output=True, text=True, check=False)
            state['clock_apply_log'] = result.stdout + result.stderr
            save()
            if result.returncode:
                raise RuntimeError('Unable to apply controller clocks: ' + state['clock_apply_log'])
        for policy in sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*')):
            maximum = (policy / 'scaling_max_freq').read_text(encoding='utf-8').strip()
            write(str(policy / 'scaling_governor'), 'performance')
            write(str(policy / 'scaling_min_freq'), maximum)
        write('/proc/sys/kernel/sched_rt_runtime_us', -1)
        mask = format(sum(1 << c for c in housekeeping), 'x')
        write('/proc/irq/default_smp_affinity', mask)
        for path in glob.glob('/sys/devices/virtual/workqueue/*/cpumask'):
            write(path, mask)
        write('/sys/devices/virtual/workqueue/cpumask', mask)
        if args.controller:
            for name in ['napi_defer_hard_irqs', 'gro_flush_timeout']:
                path = f'/sys/class/net/{args.interface}/{name}'
                if Path(path).exists():
                    write(path, 0)
    current_boot = boot_id() if args.controller else None
    for irq in irq_numbers(args.interface):
        path = f'/proc/irq/{irq}/smp_affinity_list'
        write(path, args.housekeeping_cpus)
        effective = parse_cpu_list(
            Path(f'/proc/irq/{irq}/effective_affinity_list').read_text(encoding='utf-8')
        )
        if not effective or not effective <= housekeeping:
            verification['checks'][f'irq_{irq}'] = {
                'status': 'failed',
                'reason': f'Effective CPUs {sorted(effective)} are outside housekeeping '
                f'{sorted(housekeeping)} or the effective mask is empty.',
            }
            break
        if args.controller:
            for task in Path('/proc').glob('[0-9]*/comm'):
                stat_path = task.with_name('stat')
                stat = process_stat(stat_path)
                if stat is None:
                    continue
                try:
                    name = task.read_text(encoding='utf-8').strip()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if name.startswith(f'irq/{irq}-'):
                    tid = int(task.parent.name)
                    saved = state['irq_threads'].get(str(tid), {})
                    try:
                        if (
                            saved.get('boot_id') != current_boot
                            or saved.get('start_ticks') != stat[3]
                        ):
                            state['irq_threads'][str(tid)] = {
                                'boot_id': current_boot,
                                'start_ticks': stat[3],
                                'policy': os.sched_getscheduler(tid),
                                'priority': os.sched_getparam(tid).sched_priority,
                            }
                            save()
                        current = process_stat(stat_path)
                        if current and current[3] == stat[3]:
                            os.sched_setscheduler(
                                tid, os.SCHED_FIFO, os.sched_param(args.irq_priority)
                            )
                    except ProcessLookupError:
                        continue  # The IRQ thread exited during configuration.
    save()
    record_inspection(verification, args.interface)
    verification['status'] = verification_status(verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
