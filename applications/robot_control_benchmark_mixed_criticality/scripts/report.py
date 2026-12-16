#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute all report distributions from integer raw events after timing."""

import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import re
import statistics

EXTERNAL_RTT = 'External HW RTT (Hrx − Htx)'
CONTROLLER_LATENCY = 'Controller latency (T − I)'


def records(path, columns=None):
    """Read numeric CSV rows, optionally keeping only the fields a plot needs."""
    with path.open(encoding='utf-8') as file:
        reader = csv.DictReader(file)
        keys = reader.fieldnames if columns is None else columns
        for row in reader:
            yield {
                k: (float(row[k]) if k == 'deviation' else int(row[k])) if row[k] else None
                for k in keys
            }


def quantile(values, p):
    rank = p * (len(values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def distribution(values):
    values = sorted(v / 1000 for v in values)
    if not values:
        return {
            'n': 0,
            **{k: None for k in ['p50', 'p99', 'p99.9', 'p99.99', 'max', 'mean', 'stddev']},
        }
    return {
        'n': len(values),
        'p50': quantile(values, 0.5),
        'p99': quantile(values, 0.99),
        'p99.9': quantile(values, 0.999),
        'p99.99': quantile(values, 0.9999),
        'max': values[-1],
        'mean': statistics.fmean(values),
        'stddev': statistics.pstdev(values),
    }


def table(headers, rows):
    display = [[str(v) for v in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in display) for i in range(len(headers))]
    lines = ['  '.join(v.ljust(widths[i]) for i, v in enumerate(row)) for row in display]
    lines.insert(1, '  '.join('-' * w for w in widths))
    return '\n'.join(lines)


def trim(rows, count, key):
    """Remove valid samples in event order, never sort or filter by latency."""
    rows = sorted(rows, key=lambda r: r[key])
    if count and len(rows) <= 2 * count:
        raise ValueError(f'Insufficient {key} samples for {count} exclusions at each end')
    kept = rows[count : len(rows) - count] if count else rows
    return kept, {
        'eligible': len(rows),
        'warmup_removed': count,
        'cooldown_removed': count,
        'retained': len(kept),
        'first_retained_id': kept[0][key] if kept else None,
        'last_retained_id': kept[-1][key] if kept else None,
    }


def read_config(directory):
    path = directory / 'config.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def measured_ticks(peer):
    measured = [r for r in peer if r['measured']]
    if len({r['tick'] for r in measured}) != len(measured):
        raise ValueError('The observer trace contains duplicate measured tick IDs.')
    return measured


def delivery_rows(measured):
    sent = [r for r in measured if r['sent']]
    return sent, [r for r in sent if r['returned']]


def delivery_stats(measured, sent, returned):
    return {
        'scheduled': len(measured),
        'sent': len(sent),
        'returned': len(returned),
        'unanswered': len(sent) - len(returned),
        'unsent': len(measured) - len(sent),
        'percent': 100 * len(returned) / len(sent) if sent else None,
        'scheduled_coverage_percent': 100 * len(returned) / len(measured) if measured else None,
        'missing_hw_pairs': sum(r['rtt_ns'] is None for r in returned),
    }


def controller_ticks(rows, measured):
    ticks = {r['tick'] for r in measured}
    matched = {}
    for row in rows:
        tick = row['tick']
        if tick in ticks:
            if tick in matched:
                raise ValueError(f'The controller trace contains duplicate tick {tick}.')
            matched[tick] = row
    return matched


def primary_rows(metric, rows, count):
    if metric == EXTERNAL_RTT:
        return trim((r for r in rows if r['rtt_ns'] is not None), count, 'tick')
    if metric == CONTROLLER_LATENCY:
        return trim((r for r in rows if r['I'] and r['T']), count, 'tick')
    raise ValueError(f'Unknown latency metric {metric}.')


def latency_ns(metric, rows):
    if metric == EXTERNAL_RTT:
        return (r['rtt_ns'] for r in rows)
    return (r['T'] - r['I'] for r in rows)


def primary_plot_samples(directory, metric):
    """Use the report's measured tick IDs and event-order trimming."""
    columns = ['tick', 'measured', 'sent', 'returned', 'rtt_ns']
    measured = measured_ticks(records(directory / 'observer.csv', columns))
    if metric == EXTERNAL_RTT:
        _, rows = delivery_rows(measured)
    else:
        rows = controller_ticks(
            records(directory / 'controller.csv', ['tick', 'I', 'T']), measured
        ).values()
    count = read_config(directory).get('trim_primary_each_end', 0)
    kept, _ = primary_rows(metric, rows, count)
    return latency_ns(metric, kept)


def phase_window(directory):
    phase = json.loads((directory / 'phase-and-workload.json').read_text(encoding='utf-8'))
    start = phase['measurement_start_ns']
    end = phase['measurement_end_ns'] if phase['anchor_ns'] else start
    return phase, start, end


def execution_rows(rows, start, end, count, *, gpu_only=False):
    eligible = [
        r for r in rows if start <= r['start'] < end and (not gpu_only or r['gpu_complete'])
    ]
    kept, exclusions = trim(eligible, count, 'version')
    return eligible, distribution(r['end'] - r['start'] for r in kept), exclusions


def load_baseline(directory):
    _, start, end = phase_window(directory)
    count = read_config(directory).get('trim_each_end', 0)
    rows = records(directory / 'load.csv', ['version', 'start', 'end', 'gpu_complete'])
    eligible, stats, exclusions = execution_rows(rows, start, end, count, gpu_only=True)
    return {'execution': stats, 'sample_exclusions': exclusions, 'completed': len(eligible)}


def validation(directory):
    path = directory / 'validation.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {'status': 'unverified', 'reason': 'No campaign validation record is available.'}


def summarize(directory):
    measured = measured_ticks(records(directory / 'observer.csv'))
    sent, returned = delivery_rows(measured)
    targets = list(records(directory / 'target.csv'))
    supervisors = list(records(directory / 'load.csv'))
    controller = controller_ticks(records(directory / 'controller.csv'), measured)
    c = controller.values()
    config = read_config(directory)
    primary_trim = config.get('trim_primary_each_end', 0)
    execution_trim = config.get('trim_execution_each_end', 0)
    hw, hw_exclusions = primary_rows(EXTERNAL_RTT, returned, primary_trim)
    controlled, controller_exclusions = primary_rows(CONTROLLER_LATENCY, c, primary_trim)
    primary = {
        EXTERNAL_RTT: distribution(latency_ns(EXTERNAL_RTT, hw)),
        CONTROLLER_LATENCY: distribution(latency_ns(CONTROLLER_LATENCY, controlled)),
    }
    exclusions = {EXTERNAL_RTT: hw_exclusions, CONTROLLER_LATENCY: controller_exclusions}
    phase, start, end = phase_window(directory)
    execution = {}
    execution_counts = {}
    for name, rows, period in [('target', targets, 7299270), ('load', supervisors, 76923076)]:
        metric = name + ' latency'
        eligible, execution[metric], exclusions[metric] = execution_rows(
            rows, start, end, execution_trim
        )
        execution_counts[name] = {
            'completed': len(eligible),
            'skipped': sum(r['skipped'] for r in eligible),
            'period_overruns': sum(r['end'] - r['start'] > period for r in eligible),
        }
    supporting = {}
    for label, a, b in [
        ('Dispatch B-N', 'B', 'N'),
        ('IK K-M', 'K', 'M'),
        ('Control C-B', 'C', 'B'),
        ('TX submission T-C', 'T', 'C'),
        ('Buffer return Q-T', 'Q', 'T'),
    ]:
        supporting[label] = distribution([r[a] - r[b] for r in controlled if r[a] and r[b]])
    terminal = {
        'no_ingress': 0,
        'mailbox_rejected': 0,
        'replaced_before_selection': 0,
        'received_not_selected': 0,
        'receive_to_motion_loss': 0,
        'motion_incomplete': 0,
        'motion_to_limiter_loss': 0,
        'limiter_to_write_loss': 0,
        'command_not_submitted': 0,
        'submitted': 0,
    }
    for row in sent:
        tick = row['tick']
        r = controller.get(tick)
        if r is None:
            raise ValueError(f'The controller trace is missing tick {tick}.')
        if r['T']:
            terminal['submitted'] += 1
        elif r['C']:
            terminal['command_not_submitted'] += 1
        elif r['S']:
            terminal['limiter_to_write_loss'] += 1
        elif r['K']:
            terminal['motion_to_limiter_loss'] += 1
        elif r['M']:
            terminal['motion_incomplete'] += 1
        elif r['B']:
            terminal['receive_to_motion_loss'] += 1
        elif r['status'] == 3:
            terminal['replaced_before_selection'] += 1
        elif r['status'] == 1:
            terminal['mailbox_rejected'] += 1
        elif r['I']:
            terminal['received_not_selected'] += 1
        else:
            terminal['no_ingress'] += 1
    assert sum(terminal.values()) == len(sent)
    counters = {
        name: {
            k: int(v)
            for k, v in re.findall(
                r'(\w+)=(\d+)', (directory / (name + '-counters.txt')).read_text()
            )
        }
        for name in ['observer', 'controller']
    }
    delivery = delivery_stats(measured, sent, returned)
    unused = {
        name: {
            'published': sum(bool(r['published']) for r in rows),
            'rejected_publications': sum(not r['published'] for r in rows),
            'never_used': sum(bool(r['published']) and not r['first_tx'] for r in rows),
            'first_used_in_warmup': sum(
                bool(r['first_tx']) and r['first_tick'] <= 1000 for r in rows
            ),
        }
        for name, rows in [('target', targets), ('load', supervisors)]
    }
    age_flags = {
        'target_older_than_two_periods': sum(
            bool(r.get('target_published'))
            and bool(r['B'])
            and r['B'] - r['target_published'] > 14598540
            for r in c
        ),
        'supervisor_older_than_two_periods': sum(
            bool(r.get('supervisor_published'))
            and bool(r['B'])
            and r['B'] - r['supervisor_published'] > 153846152
            for r in c
        ),
    }
    jobs = [r for r in supervisors if r.get('gpu_complete')]
    starts = [r['start'] for r in jobs]
    overlap = 0
    for r in c:
        if not r.get('M') or not r['K']:
            continue
        i = bisect.bisect_left(starts, r['K']) - 1
        if i >= 0 and jobs[i]['gpu_complete'] > r['M']:
            overlap += 1
    return {
        'schema': 'robot-control-summary/v3',
        'units': 'microseconds',
        'latency': primary,
        'sample_exclusions': exclusions,
        'execution': execution,
        'execution_counts': execution_counts,
        'delivery': delivery,
        'terminal_outcomes': terminal,
        'counters': counters,
        'version_outcomes': unused,
        'supporting': supporting,
        'age_flags': age_flags,
        'software_job_overlap': {
            'ik_intervals_overlapping_load_job': overlap,
            'definition': (
                'IK M..K intersects load start..GPU-complete; '
                'software interval evidence, not concurrent GPU kernel execution'
            ),
        },
        'execution_window': phase,
    }


def write_results(directory, summary):
    evidence = validation(directory)
    status, reason = evidence['status'], evidence['reason']
    summary = {**summary, 'validation': evidence}
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    config = read_config(directory)
    primary_trim = config.get('trim_primary_each_end', 0)
    execution_trim = config.get('trim_execution_each_end', 0)
    primary, execution = summary['latency'], summary['execution']
    delivery, exclusions = summary['delivery'], summary['sample_exclusions']

    def fmt(value):
        return 'N/A' if value is None else f'{value:.1f}'

    latency = table(
        ['Metric', 'N', 'p50', 'p99', 'p99.9', 'p99.99', 'max', 'mean ± stddev'],
        [
            [name, d['n']]
            + [fmt(d[k]) for k in ['p50', 'p99', 'p99.9', 'p99.99', 'max']]
            + [fmt(d['mean']) + ' ± ' + fmt(d['stddev'])]
            for name, d in primary.items()
        ],
    )
    execution_table = table(
        ['Metric', 'mean', 'median', 'N'],
        [[name, fmt(d['mean']), fmt(d['p50']), d['n']] for name, d in execution.items()],
    )
    display_delivery = {('missed' if k == 'unanswered' else k): v for k, v in delivery.items()}
    for key in ('percent', 'scheduled_coverage_percent'):
        if display_delivery[key] is not None:
            display_delivery[key] = round(display_delivery[key], 1)
    seconds = config.get('seconds', 'unknown')
    text = (
        f'Validation: {status}. {reason}\n\n'
        'All timings in microseconds, displayed to one decimal place; '
        f'summary.json retains full precision. {seconds}s measurement; '
        '1,000 startup slots excluded. Valid-sample trimming at each end: '
        f'primary={primary_trim}, target/load={execution_trim}.\n\n'
        + latency
        + '\n\n'
        + execution_table
        + '\n\n'
        + json.dumps(display_delivery, indent=2)
        + '\n\nMissed: sent ticks without a matching command by the end of the drain. '
        'See summary.json terminal_outcomes for their recorded causes.\n\nSample exclusions: '
        + json.dumps(exclusions, indent=2)
        + '\n'
    )
    (directory / 'RESULTS.txt').write_text(text, encoding='utf-8')
    print(text)
    return summary


def write_baseline_results(directory, summary):
    evidence = validation(directory)
    status, reason = evidence['status'], evidence['reason']
    summary = {**summary, 'validation': evidence}
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    stats = summary['execution']
    mean_value = stats['mean']
    mean = 'N/A' if mean_value is None else f'{mean_value:.1f} µs'
    retained, completed = stats['n'], summary['completed']
    (directory / 'RESULTS.txt').write_text(
        f'Validation: {status}. {reason}\n'
        f'GPU load mean: {mean}. Retained callbacks: {retained} of {completed}.\n',
        encoding='utf-8',
    )
    return summary


def main(directory):
    if directory.name == 'load_baseline':
        return write_baseline_results(directory, load_baseline(directory))
    return write_results(directory, summarize(directory))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    main(args.directory)
