#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise result coverage, event-order trimming and failure records offline."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
# pylint: disable=wrong-import-position
from campaign import save_validation
from campaign import trial
from launch import executable_identity
from report import CONTROLLER_LATENCY
from report import EXTERNAL_RTT
from report import distribution
from report import primary_plot_samples
from report import summarize
from report import validation
from report import write_results


class SampleSelectionTest(unittest.TestCase):
    """Use measured tick IDs even when rows arrive out of order and replies are missing."""

    def test_report_and_plot_share_event_order_selection(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fixture = {
                'observer.csv': 'tick,measured,sent,returned,rtt_ns\n'
                '8,1,1,1,8000\n2,1,1,1,4000\n5,1,1,1,3000\n'
                '6,1,0,0,\n7,1,1,1,\n9,1,1,0,\n1,0,1,1,1000\n',
                'controller.csv': 'tick,I,T,N,B,M,K,C,S,Q,status\n'
                '8,1000,8000,0,0,0,0,0,0,0,0\n2,1000,4000,0,0,0,0,0,0,0,0\n'
                '5,1000,3000,0,0,0,0,0,0,0,0\n7,0,0,0,0,0,0,0,0,0,0\n'
                '9,0,0,0,0,0,0,0,0,0,0\n1,1000,9000,0,0,0,0,0,0,0,0\n',
                'target.csv': 'version,start,end,skipped\n',
                'load.csv': 'version,start,end,skipped\n',
                'observer-counters.txt': 'invalid=0\n',
                'controller-counters.txt': 'invalid=0\n',
                'config.json': '{"seconds": 5, "trim_primary_each_end": 1}',
                'phase-and-workload.json': (
                    '{"measurement_start_ns": 1, "measurement_end_ns": 2, "anchor_ns": 1}'
                ),
            }
            for name, value in fixture.items():
                (directory / name).write_text(value, encoding='utf-8')

            summary = summarize(directory)
            for metric, expected in ((EXTERNAL_RTT, 3000), (CONTROLLER_LATENCY, 2000)):
                values = list(primary_plot_samples(directory, metric))
                self.assertEqual(values, [expected])
                self.assertEqual(summary['latency'][metric], distribution(values))
            coverage = summary['delivery']
            self.assertEqual(
                (coverage['returned'], coverage['sent'], coverage['scheduled']), (4, 5, 6)
            )
            self.assertEqual(coverage['missing_hw_pairs'], 1)
            self.assertAlmostEqual(coverage['scheduled_coverage_percent'], 100 * 4 / 6)
            self.assertEqual(validation(directory)['status'], 'unverified')
            save_validation(directory, 'failed', 'Fixture failed a transport check.')
            with redirect_stdout(io.StringIO()):
                write_results(directory, summary)
            self.assertEqual(
                json.loads((directory / 'summary.json').read_text(encoding='utf-8'))['validation'],
                validation(directory),
            )
            self.assertIn(
                'Validation: failed', (directory / 'RESULTS.txt').read_text(encoding='utf-8')
            )

    def test_startup_failure_still_writes_validation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch('campaign.verify_trial_builds'),
                patch('campaign.run_case', side_effect=RuntimeError('Endpoint startup failed.')),
            ):
                with self.assertRaisesRegex(RuntimeError, 'Endpoint startup failed'):
                    trial({}, root, 'cpu-ik', 'alone')
            case = root / 'cpu_ik' / 'alone'
            self.assertEqual(validation(case)['status'], 'failed')
            self.assertIn(
                'Endpoint startup failed', (case / 'RESULTS.txt').read_text(encoding='utf-8')
            )


class ExecutableIdentityTest(unittest.TestCase):
    """Fingerprint the executable from procfs rather than from the configured pathname."""

    def test_running_executable_identity(self):
        identity = executable_identity(os.getpid())
        digest = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
        self.assertEqual(identity['pid'], os.getpid())
        self.assertEqual(identity['sha256'], digest)


if __name__ == '__main__':
    unittest.main()
