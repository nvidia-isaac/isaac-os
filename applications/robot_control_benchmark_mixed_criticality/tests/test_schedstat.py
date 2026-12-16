#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise scheduler accounting against a synthetic proc task directory."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# pylint: disable=wrong-import-position
from common.benchmark_tools import cpu_contention_load as load  # noqa: E402


class SchedulerRuntimeTest(unittest.TestCase):
    def test_runtime_and_errors(self):
        with TemporaryDirectory() as directory:
            task = Path(directory)
            fields = ['S'] + ['0'] * 19
            fields[11], fields[12], fields[19] = '2', '3', '42'
            (task / 'stat').write_text('123 (worker name) ' + ' '.join(fields))
            original_open = os.open

            def open_task(path, flags, **kwargs):
                return original_open(
                    directory if path == '/proc/123/task/123' else path, flags, **kwargs
                )

            with patch.object(load.os, 'open', side_effect=open_task):
                for value in (224_000, 286_000, 253_000, 4_336_000_000, 0):
                    (task / 'schedstat').write_text(f'{value} 999 3\n')
                    row = load.worker_runtime(123)
                    self.assertEqual(row['runtime_ns'], value)
                    self.assertEqual(row['start_ticks'], 42)
                    self.assertEqual(row['cpu_ticks'], 5)
                for malformed in ('', '1 2', '-1 2 3', 'x 2 3', '1.2 2 3'):
                    (task / 'schedstat').write_text(malformed)
                    with self.assertRaisesRegex(RuntimeError, 'measurement failed'):
                        load.worker_runtime(123)
                (task / 'schedstat').unlink()
                with self.assertRaisesRegex(RuntimeError, 'schedstat'):
                    load.worker_runtime(123)
                (task / 'schedstat').write_text('1 2 3')
                fields[0] = 'Z'
                (task / 'stat').write_text('123 (worker) ' + ' '.join(fields))
                with self.assertRaisesRegex(RuntimeError, 'exited'):
                    load.worker_runtime(123)

    def test_identity_change_during_sample(self):
        with TemporaryDirectory() as directory:
            task = Path(directory)
            fields = ['S'] + ['0'] * 19
            (task / 'stat').write_text('123 (worker) ' + ' '.join(fields))
            (task / 'schedstat').write_text('224000 0 1')
            original_open = os.open

            def open_task(path, flags, **kwargs):
                if path == 'schedstat':
                    fields[19] = '99'
                    (task / 'stat').write_text('123 (worker) ' + ' '.join(fields))
                return original_open(
                    directory if path == '/proc/123/task/123' else path, flags, **kwargs
                )

            with patch.object(load.os, 'open', side_effect=open_task):
                with self.assertRaisesRegex(RuntimeError, 'changed identity'):
                    load.worker_runtime(123)

    def test_missing_or_inaccessible_task(self):
        for error in (FileNotFoundError('terminated'), PermissionError('denied')):
            with patch.object(load.os, 'open', side_effect=error):
                with self.assertRaisesRegex(RuntimeError, 'PID/TID 123'):
                    load.worker_runtime(123)

    def test_live_task(self):
        pid = os.getpid()
        try:
            Path(f'/proc/{pid}/task/{pid}/schedstat').read_text(encoding='utf-8')
        except OSError as error:
            self.skipTest(f'Per-task scheduler accounting is unavailable: {error}')
        row = load.worker_runtime(pid)
        self.assertGreater(row['runtime_ns'], 0)
        self.assertEqual(row['tid'], pid)
