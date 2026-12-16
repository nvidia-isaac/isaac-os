#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot the six mechanisms directly from a collected campaign directory."""

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use('Agg')
# The backend must be selected before pyplot is imported.
# pylint: disable=wrong-import-position
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from report import CONTROLLER_LATENCY
from report import EXTERNAL_RTT
from report import distribution
from report import load_baseline
from report import primary_plot_samples
from report import validation

CASES = [(b, s) for b in ['cpu_ik', 'gpu_ik'] for s in ['alone', 'shared', 'isolated']]
COLORS = ['#3366a8', '#924400', '#54308a', '#008b7d', '#d99100', '#a477c4']
NAMES = {
    'alone': 'Alone',
    'shared': 'Contended (Shared GPU)',
    'isolated': 'Contended (GC-Isolated)',
}
LABELS = [f'{NAMES[s]} · {b[:3].upper()} IK' for b, s in CASES]


def case_summary(directory, evidence):
    path = directory / 'summary.json'
    if path.exists():
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            if not is_diagnostic(evidence):
                raise
    return {}


def case_validation(directory):
    return validation(directory) if directory.exists() else {'status': 'not run', 'reason': ''}


def is_diagnostic(evidence):
    return evidence['status'] in ('failed', 'unverified')


def add_validation_notes(figure, labels, validations, *, left):
    notes = []
    for label, evidence in zip(labels, validations):
        if is_diagnostic(evidence):
            reason = ' '.join(evidence['reason'].split())
            status = evidence['status'].capitalize()
            notes.append(fill(f'{label} · {status}: {reason}', width=110, subsequent_indent='    '))
    if notes:
        # The tight export bounds include the notes below the existing footer.
        figure.text(
            left, -0.027, '\n'.join(notes), va='top', fontsize=9, linespacing=1.4, parse_math=False
        )


def delivery_counts(summary):
    delivery = summary.get('delivery', {})
    if not delivery:
        return 'N/A'
    return ' / '.join(f'{delivery[field]:,}' for field in ('returned', 'sent', 'scheduled'))


def format_number(value):
    return 'N/A' if value is None else f'{value:.1f}'


def save(figure, directory, name):
    figure.savefig(directory / (name + '.png'), dpi=180, bbox_inches='tight')
    figure.savefig(directory / (name + '.svg'), bbox_inches='tight')
    figure.savefig(directory / (name + '.pdf'), bbox_inches='tight')
    plt.close(figure)


def cdf(root, output, metric, title, *, summaries, validations):
    figure, ax = plt.subplots(figsize=(16, 8))
    figure.subplots_adjust(bottom=0.34, top=0.82)
    rows = []
    handles = []
    for (backend, scenario), label, color, summary, evidence in zip(
        CASES, LABELS, COLORS, summaries, validations
    ):
        directory = root / backend / scenario
        samples = np.array([], dtype=np.int64)
        if (directory / 'observer.csv').exists() and (
            metric == EXTERNAL_RTT or (directory / 'controller.csv').exists()
        ):
            try:
                samples = np.fromiter(primary_plot_samples(directory, metric), dtype=np.int64)
            except (OSError, ValueError, KeyError, TypeError):
                # Incomplete or invalid runs can have no recoverable distribution.
                if not is_diagnostic(evidence):
                    raise
        style = '--' if backend == 'cpu_ik' else '-'
        if samples.size:
            x, counts = np.unique(samples, return_counts=True)
            ax.step(
                x / 1000,
                np.cumsum(counts) / len(samples),
                where='post',
                color=color,
                linestyle=style,
            )
        stats = distribution(samples.tolist())
        mean, stddev = format_number(stats['mean']), format_number(stats['stddev'])
        rows.append(
            [label, evidence['status'], format(stats['n'], ','), delivery_counts(summary)]
            + [format_number(stats[k]) for k in ('p50', 'p99', 'p99.9', 'p99.99', 'max')]
            + [f'{mean} ± {stddev}']
        )
        legend_label = (
            f'{label} (diagnostic only)' if samples.size and is_diagnostic(evidence) else label
        )
        handles.append(Line2D([], [], color=color, linestyle=style, label=legend_label))

    epsilon = 1e-6
    low = -np.log10(0.05 + epsilon)
    span = -np.log10(epsilon) - low

    def forward(y):
        return np.where(
            y <= 0.95,
            y * 0.2 / 0.95,
            0.2 + 0.8 * (-np.log10(np.maximum(1 - y + epsilon, 1e-12)) - low) / span,
        )

    def inverse(y):
        return np.where(
            y <= 0.2, y * 0.95 / 0.2, 1 + epsilon - 10 ** (-(low + (y - 0.2) * span / 0.8))
        )

    ax.set_yscale('function', functions=(forward, inverse))
    ax.set_yticks(
        [0, 0.5, 0.95, 0.99, 0.999, 0.9999, 1],
        ['0%', '50%', '95%', '99%', '99.9%', '99.99%', '100%'],
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel('Latency (µs)')
    ax.set_ylabel('CDF (expanded tail)')
    ax.set_title(title + '\nController: sleeping waitset', pad=55)
    ax.legend(
        handles=[handles[i] for i in [0, 3, 1, 4, 2, 5]],
        loc='lower center',
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    ax.grid(alpha=0.2)
    table = figure.add_axes([0.06, 0.06, 0.90, 0.20])
    table.axis('off')
    table.table(
        cellText=rows,
        colLabels=[
            'Mechanism',
            'Validation',
            'N',
            'Returned / sent / scheduled',
            'p50',
            'p99',
            'p99.9',
            'p99.99',
            'max',
            'mean ± stddev',
        ],
        colWidths=[0.21, 0.075, 0.07, 0.18, 0.067, 0.067, 0.067, 0.067, 0.067, 0.13],
        bbox=[0, 0, 1, 1],
    ).set_fontsize(8)
    experiment = json.loads((root / 'campaign.json').read_text())['experiment']
    control_sms, load_sms = experiment['control_sms'], experiment['load_sms']
    population = (
        'CDF includes returned commands with paired hardware timestamps.'
        if metric == EXTERNAL_RTT
        else 'CDF includes controller operations with paired receive and submit timestamps.'
    )
    figure.text(
        0.06,
        0.01,
        f'{population} Requested GC split: {control_sms} controller SMs / {load_sms} load SMs.',
        fontsize=8,
    )
    add_validation_notes(figure, LABELS, validations, left=0.06)
    name = 'external' if metric == EXTERNAL_RTT else 'controller'
    save(figure, output, name + '_cdf')


def sample_annotation(stats):
    count = stats.get('n', 0)
    return f'N={count:,}'


def bars(output, name, labels, numbers, colors, *, annotations, validations, xlabel, footer=''):
    figure, ax = plt.subplots(figsize=(12, 5))
    ax.barh(labels, [v if v is not None else 0 for v in numbers], color=colors)
    if name == 'delivery':
        ax.set_xlim(0, 100)
    ax.invert_yaxis()
    for i, (value, annotation, evidence) in enumerate(zip(numbers, annotations, validations)):
        status = evidence['status']
        if value is not None and is_diagnostic(evidence):
            status += ' · diagnostic only'
        ax.text(
            1.02,
            i,
            f'{format_number(value)} · {annotation} · {status}',
            transform=ax.get_yaxis_transform(),
            va='center',
            fontsize=9,
        )
    ax.set_xlabel(xlabel)
    ax.set_title(name.replace('_', ' '))
    ax.grid(axis='x', alpha=0.2)
    if footer:
        figure.subplots_adjust(bottom=0.24)
        figure.text(0.02, 0.02, footer, fontsize=9)
    add_validation_notes(figure, labels, validations, left=0.02)
    save(figure, output, name)


def main(root):
    output = root / 'figures'
    output.mkdir(exist_ok=True)
    directories = [root / b / s for b, s in CASES]
    validations = [case_validation(directory) for directory in directories]
    summaries = [
        case_summary(directory, evidence) for directory, evidence in zip(directories, validations)
    ]
    cdf(
        root,
        output,
        EXTERNAL_RTT,
        'External Hardware Sense-to-actuate RTT (Hrx − Htx)',
        summaries=summaries,
        validations=validations,
    )
    cdf(
        root,
        output,
        CONTROLLER_LATENCY,
        'Real-time Primary Controller Latency (T − I)',
        summaries=summaries,
        validations=validations,
    )

    bars(
        output,
        'delivery',
        LABELS,
        [s.get('delivery', {}).get('percent') for s in summaries],
        COLORS,
        annotations=[delivery_counts(summary) for summary in summaries],
        validations=validations,
        xlabel='Returned commands / sent states (%)',
        footer='Counts show returned commands / sent states / scheduled ticks.',
    )
    targets = [s.get('execution', {}).get('target latency', {}) for s in summaries]
    bars(
        output,
        'target_mean',
        LABELS,
        [s.get('mean') for s in targets],
        COLORS,
        annotations=[sample_annotation(stats) for stats in targets],
        validations=validations,
        xlabel='Mean own execution latency (µs)',
    )
    profile = root / 'load_baseline'
    profile_validation = case_validation(profile)
    baseline = {}
    if (profile / 'load.csv').exists() and (profile / 'phase-and-workload.json').exists():
        try:
            baseline = load_baseline(profile)
        except (OSError, ValueError, KeyError, TypeError):
            if not is_diagnostic(profile_validation):
                raise
    campaign = json.loads((root / 'campaign.json').read_text())
    load_sms = campaign['experiment']['load_sms']
    labels = [f'Standalone GPU load ({load_sms} SMs)', LABELS[4], LABELS[5]]
    loads = [baseline.get('execution', {})] + [
        summaries[i].get('execution', {}).get('load latency', {}) for i in (4, 5)
    ]
    completed = [baseline.get('completed', 0)] + [
        summaries[i].get('execution_counts', {}).get('load', {}).get('completed', 0) for i in (4, 5)
    ]
    bars(
        output,
        'gpu_load_mean',
        labels,
        [s.get('mean') for s in loads],
        ['#497a62', COLORS[4], COLORS[5]],
        annotations=[sample_annotation(stats) for stats in loads],
        validations=[profile_validation, validations[4], validations[5]],
        xlabel='Mean own execution latency (µs)',
        footer='Full callback includes result checking and publication. '
        f'Standalone uses an {load_sms}-SM Green Context.\n'
        'Completed bursts / GEMMs before trimming: '
        + ', '.join(
            f'{label} {n:,} / {n * 30:,}'
            for label, n in zip(('Standalone', 'Shared', 'GC-Isolated'), completed)
        ),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
