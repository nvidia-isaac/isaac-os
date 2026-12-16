#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate robot-control result rows against their integer-timestamp observations."""

from __future__ import annotations

from contextlib import ExitStack
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
import tempfile

SCHEMA = 'bench-latency/v6'


# Metric order is part of the v6 schema.
METRICS = {
    'scheduled_activation_to_command_completion': (
        'scheduled activation -> joint-command completion'
    ),
    'scheduled_activation_to_joint_read_callback_entry': (
        'scheduled activation -> joint-read callback entry'
    ),
    'target_produced_to_first_command_completion': (
        'target produced -> first completed joint-command using that target'
    ),
    'joint_read_callback_entry_to_command_completion': (
        'joint-read callback entry -> joint-command completion'
    ),
    'joint_read_callback_interval': 'interval between successive joint-read callback entries',
}


METRIC_NAMES = tuple(METRICS)


FIELDS = 5 + 4 * len(METRICS) + 4


OBSERVATION_FIELDS = (
    'schema',
    'index',
    'sequence',
    'scheduled_ns',
    'callback_start_ns',
    'completion_ns',
    'callback_to_completion_ns',
    'scheduled_to_callback_ns',
    'scheduled_to_completion_ns',
    'callback_period_ns',
    'late_command',
    'coalesced_ticks',
    'dropped_ticks',
    'target_produced_ns',
    'target_use_ns',
    'target_version',
    'first_command_for_target',
    'target_produced_to_completion_ns',
)


@dataclass(frozen=True)
class Distribution:
    """One measured distribution; empty distributions have no percentile values."""

    count: int
    p50_us: float | None
    p99_99_us: float | None
    max_us: float | None


@dataclass(frozen=True)
class Result:
    """Metrics parsed from one benchmark scenario run."""

    scenario: str
    metrics: dict[str, Distribution]
    late_commands: int
    coalesced_ticks: int
    dropped_ticks: int

    @property
    def samples(self) -> int:
        return self.metrics['scheduled_activation_to_command_completion'].count

    @property
    def periods(self) -> int:
        return self.metrics['joint_read_callback_interval'].count


def _parse_distribution(fields: list[str], source: str, name: str) -> Distribution:
    count = int(fields[0])
    values = fields[1:]
    if count < 0:
        raise ValueError(f'{source}: {name} sample count must be non-negative')
    if count == 0:
        if values != ['', '', '']:
            raise ValueError(f'{source}: {name} must have empty values when no samples exist')
        return Distribution(0, None, None, None)
    percentiles = tuple(float(value) for value in values)
    if not all(math.isfinite(value) and value >= 0.0 for value in percentiles):
        raise ValueError(f'{source}: metrics must be finite and non-negative')
    if tuple(sorted(percentiles)) != percentiles:
        raise ValueError(f'{source}: {name} percentiles must be ordered')
    return Distribution(count, *percentiles)


def _validate_result_counts(result: Result, source: str) -> None:
    if (
        result.samples <= 0
        or min(result.late_commands, result.coalesced_ticks, result.dropped_ticks) < 0
    ):
        raise ValueError(f'{source}: counts must be non-negative and samples must be positive')
    if any(
        result.metrics[name].count != result.samples for name in (METRIC_NAMES[1], METRIC_NAMES[3])
    ):
        raise ValueError(f'{source}: control distributions must have equal sample counts')
    if result.metrics[METRIC_NAMES[2]].count > result.samples:
        raise ValueError(f'{source}: target responses cannot outnumber completed commands')


def parse_result(row: list[str], source: str) -> Result:
    """Parse and validate one stable BENCHCSV result row."""
    if len(row) != FIELDS or row[0] != 'BENCHCSV' or row[-1] != SCHEMA:
        raise ValueError(f'{source}: malformed {SCHEMA} row')
    metrics = {
        name: _parse_distribution(row[5 + 4 * index : 9 + 4 * index], source, name)
        for index, name in enumerate(METRICS)
    }
    result = Result(row[2], metrics, *(int(value) for value in row[-4:-1]))
    _validate_result_counts(result, source)
    return result


def validate_run(
    log: Path,
    observations: Path,
    label: str,
    samples: int,
    *,
    require_clean: bool,
    scenario: str = 'clean',
) -> str:
    """Return the sole result row after validating complete campaign evidence."""
    rows = [
        line
        for line in log.read_text(encoding='utf-8').splitlines()
        if line.startswith('BENCHCSV,')
    ]
    if len(rows) != 1:
        raise ValueError(f'{log}: expected exactly one BENCHCSV result row.')
    fields = next(csv.reader(rows))
    result = parse_result(fields, str(log))
    if fields[1] != label or result.scenario != scenario:
        raise ValueError(f'{log}: the result label or scenario does not match the requested run.')
    if result.samples != samples or result.periods != samples - 1:
        raise ValueError(f'{log}: the result does not contain the requested samples and periods.')
    if require_clean and any((result.late_commands, result.coalesced_ticks, result.dropped_ticks)):
        raise ValueError(f'{log}: a clean run must have zero late, coalesced, and dropped ticks.')
    validate_observations(observations, rows[0])
    return rows[0]


def percentile(sorted_samples: list[float], percent: float) -> float:
    """Match the benchmark's linearly interpolated percentile calculation."""
    if not sorted_samples:
        return 0.0
    rank = (percent / 100.0) * (len(sorted_samples) - 1)
    lower = math.floor(rank)
    upper = min(lower + 1, len(sorted_samples) - 1)
    return sorted_samples[lower] + (sorted_samples[upper] - sorted_samples[lower]) * (rank - lower)


def distribution(samples: list[float]) -> tuple[float, float, float]:
    """Return P50, P99.99, and maximum using the benchmark algorithm."""
    ordered = sorted(samples)
    if not samples:
        return 0.0, 0.0, 0.0
    return percentile(ordered, 50.0), percentile(ordered, 99.99), ordered[-1]


class ExactDistribution:
    """Keep integer nanoseconds on disk and calculate exact interpolated percentiles."""

    def __init__(self, path: Path):
        """Bound SQLite's page cache and use disk for sorting temporary data."""
        self.connection = sqlite3.connect(path)
        self.connection.execute('PRAGMA cache_size=-4096')
        self.connection.execute('PRAGMA temp_store=FILE')
        self.connection.execute('CREATE TABLE samples (ns INTEGER NOT NULL)')
        self.pending: list[tuple[int]] = []
        self.count = 0

    def append(self, nanoseconds: int) -> None:
        """Batch compact integer values without retaining the source CSV rows."""
        if not 0 <= nanoseconds <= 2**63 - 1:
            raise ValueError('Duration exceeds the supported signed 64-bit nanosecond range.')
        self.pending.append((nanoseconds,))
        self.count += 1
        if len(self.pending) >= 4096:
            self.flush()

    def flush(self) -> None:
        """Write the bounded pending batch into the current transaction."""
        self.connection.executemany('INSERT INTO samples VALUES (?)', self.pending)
        self.pending.clear()

    def percentile(self, percent: float) -> float:
        """Match the existing float-microsecond interpolation, including endpoint conversion."""
        rank = (percent / 100.0) * (self.count - 1)
        lower = math.floor(rank)
        values = [
            row[0] * 1e-3
            for row in self.connection.execute(
                'SELECT ns FROM samples ORDER BY ns LIMIT 2 OFFSET ?', (lower,)
            )
        ]
        upper = values[-1]
        return values[0] + (upper - values[0]) * (rank - lower)

    def distribution(self) -> tuple[float, float, float]:
        """Index on disk and retrieve exact order statistics without sampling or histograms."""
        if self.count == 0:
            return 0.0, 0.0, 0.0
        self.flush()
        self.connection.execute('CREATE INDEX IF NOT EXISTS ordered_samples ON samples(ns)')
        maximum = self.connection.execute(
            'SELECT ns FROM samples ORDER BY ns DESC LIMIT 1'
        ).fetchone()
        return self.percentile(50.0), self.percentile(99.99), maximum[0] * 1e-3

    def close(self) -> None:
        """Release database handles before temporary validation files are removed."""
        self.connection.close()


def _parse_observation(row: dict[str, str], index: int, source: str) -> dict[str, int]:
    if None in row or any(value is None for value in row.values()):
        raise ValueError(f'{source}: malformed observation row')
    target_fields = (
        'target_produced_ns',
        'target_use_ns',
        'target_version',
        'first_command_for_target',
        'target_produced_to_completion_ns',
    )
    missing_target = all(row[key] == '' for key in target_fields)
    numeric_fields = tuple(
        key for key in OBSERVATION_FIELDS if key not in ('schema', 'callback_period_ns')
    )
    try:
        values = {
            key: (0 if missing_target and key in target_fields else int(row[key]))
            for key in numeric_fields
        }
    except (TypeError, ValueError) as error:
        raise ValueError(f'{source}: non-integer observation field') from error
    if row['schema'] != 'bench-observations/v3' or values['index'] != index:
        raise ValueError(f'{source}: invalid schema or observation index')
    if not missing_target:
        _validate_target_timing(values, source)
    return values


def _validate_target_timing(values: dict[str, int], source: str) -> None:
    if (
        values['target_produced_ns'] <= 0
        or values['target_use_ns'] < values['target_produced_ns']
        or values['completion_ns'] < values['target_use_ns']
        or values['target_produced_to_completion_ns']
        != values['completion_ns'] - values['target_produced_ns']
        or values['first_command_for_target'] not in (0, 1)
    ):
        raise ValueError(f'{source}: invalid target timing')


def _validate_observation_timing(
    values: dict[str, int], control_period_ns: int, source: str
) -> None:
    if (
        values['late_command'] not in (0, 1)
        or min(values['coalesced_ticks'], values['dropped_ticks']) < 0
    ):
        raise ValueError(f'{source}: invalid correctness counter')
    for name, start, end in (
        ('callback_to_completion', 'callback_start_ns', 'completion_ns'),
        ('scheduled_to_callback', 'scheduled_ns', 'callback_start_ns'),
        ('scheduled_to_completion', 'scheduled_ns', 'completion_ns'),
    ):
        expected = values[end] - values[start]
        if expected < 0 or values[name + '_ns'] != expected:
            duration_name = name.replace('_', '-')
            raise ValueError(f'{source}: invalid {duration_name} duration')
    expected_late = int(values['completion_ns'] > values['scheduled_ns'] + control_period_ns)
    if values['late_command'] != expected_late:
        raise ValueError(f'{source}: invalid late-command flag')


def _validate_target_transition(
    values: dict[str, int], previous: dict[str, int] | None, source: str
) -> None:
    if previous is None:
        return
    if values['target_produced_ns'] == 0 and previous['target_produced_ns']:
        raise ValueError(f'{source}: target timing disappeared after a real target.')
    if values['target_version'] < previous['target_version']:
        raise ValueError(f'{source}: target version moved backwards')
    target_changed = values['target_version'] != previous['target_version'] or (
        previous['target_produced_ns'] == 0 and values['target_produced_ns'] > 0
    )
    if values['first_command_for_target'] != int(target_changed):
        raise ValueError(f'{source}: invalid first-command-for-target flag')
    if not target_changed and values['target_produced_ns'] != previous['target_produced_ns']:
        raise ValueError(f'{source}: target timestamp changed without a new version')


def _validate_interval(
    row: dict[str, str],
    values: dict[str, int],
    previous: dict[str, int] | None,
    control_period_ns: int,
    source: str,
) -> int | None:
    if previous is None:
        if row['callback_period_ns'] or values['coalesced_ticks'] or values['dropped_ticks']:
            raise ValueError(f'{source}: invalid first-observation interval')
        return None
    sequence_advance = values['sequence'] - previous['sequence']
    schedule_advance = values['scheduled_ns'] - previous['scheduled_ns']
    callback_period = values['callback_start_ns'] - previous['callback_start_ns']
    if sequence_advance <= 0 or schedule_advance < control_period_ns:
        raise ValueError(f'{source}: observations are not ordered')
    if schedule_advance % control_period_ns:
        raise ValueError(f'{source}: scheduled time is off the control grid')
    schedule_ticks = schedule_advance // control_period_ns
    if schedule_ticks < sequence_advance:
        raise ValueError(f'{source}: invalid schedule and sequence advance')
    if row['callback_period_ns'] != str(callback_period) or callback_period <= 0:
        raise ValueError(f'{source}: invalid callback period')
    if values['coalesced_ticks'] != schedule_ticks - sequence_advance:
        raise ValueError(f'{source}: invalid coalesced-tick count')
    if values['dropped_ticks'] != sequence_advance - 1:
        raise ValueError(f'{source}: invalid dropped-tick count')
    return callback_period


def _record_observation(
    measured: dict[str, ExactDistribution], values: dict[str, int], callback_period: int | None
) -> None:
    measured[METRIC_NAMES[0]].append(values['scheduled_to_completion_ns'])
    measured[METRIC_NAMES[1]].append(values['scheduled_to_callback_ns'])
    if values['first_command_for_target']:
        measured[METRIC_NAMES[2]].append(values['target_produced_to_completion_ns'])
    measured[METRIC_NAMES[3]].append(values['callback_to_completion_ns'])
    if callback_period is not None:
        measured['joint_read_callback_interval'].append(callback_period)


def _validate_reported_metrics(
    result: Result, measured: dict[str, ExactDistribution], source: str
) -> None:
    for name, samples_us in measured.items():
        reported = result.metrics[name]
        if reported.count != samples_us.count:
            raise ValueError(f'{source}: {name} sample count does not match observations')
        if samples_us.count and any(
            actual is None or abs(actual - expected) > 0.011
            for actual, expected in zip(
                (reported.p50_us, reported.p99_99_us, reported.max_us), samples_us.distribution()
            )
        ):
            raise ValueError(f'{source}: {name} metrics do not match observations')


def validate_observations(path: Path, bench_row: str) -> None:
    """Stream raw evidence and validate every v6 metric with exact disk-backed statistics."""
    fields = next(csv.reader([bench_row]))
    result = parse_result(fields, 'BENCHCSV')
    control_rate = float(fields[3])
    if not math.isfinite(control_rate) or control_rate <= 0.0:
        raise ValueError('BENCHCSV: control rate must be finite and positive')
    control_period_ns = int(1e9 / control_rate)
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent))
        measured = {}
        for name in METRICS:
            measured[name] = ExactDistribution(Path(scratch) / f'{name}.sqlite')
            stack.callback(measured[name].close)
        handle = stack.enter_context(path.open(newline='', encoding='utf-8'))
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != OBSERVATION_FIELDS:
            raise ValueError(f'{path}: malformed observation header')
        validate_observation_rows(path, result, reader, measured, control_period_ns)


def validate_observation_rows(
    path: Path, result: Result, rows, measured: dict[str, ExactDistribution], control_period_ns: int
) -> None:
    """Validate a stream of observations without retaining CSV rows or sample arrays."""
    counters = [0, 0, 0]
    previous = None
    count = 0
    for index, row in enumerate(rows):
        count += 1
        if count > result.samples:
            raise ValueError(f'{path}: more observations than requested')
        source = f'{path}:{index + 2}'
        values = _parse_observation(row, index, source)
        _validate_observation_timing(values, control_period_ns, source)
        _validate_target_transition(values, previous, source)
        callback_period = _validate_interval(row, values, previous, control_period_ns, source)
        _record_observation(measured, values, callback_period)
        counters[0] += values['late_command']
        counters[1] += values['coalesced_ticks']
        counters[2] += values['dropped_ticks']
        previous = values

    if count != result.samples:
        raise ValueError(f'{path}: expected {result.samples} observations, found {count}')
    _validate_reported_metrics(result, measured, str(path))
    if counters != [result.late_commands, result.coalesced_ticks, result.dropped_ticks]:
        raise ValueError(f'{path}: BENCHCSV counters do not match observations')
