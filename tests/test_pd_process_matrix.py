"""Run with PD_MODEL=/model on the two-device Ascend runner."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.getenv('PD_MODEL'), 'requires two NPUs and PD_MODEL')
class ProcessMatrix(unittest.TestCase):
    def test_process_exit_and_fault_order(self):
        stages = ('before_ready_prefill', 'before_ready_decode', 'before_cancel',
                  'cancel_sent', 'prefill_cancel_ack', 'duplicate_fault', 'after_finished',
                  'after_prefill_export', 'after_import_before_ack', 'parent_death_after_import')
        cases = [(stage, ['--fault-stage', stage]) for stage in stages]
        cases.extend([('corrupt', ['--corrupt-state']), ('normal', []),
                      ('cancel', ['--cancel', 'B']),
                      ('capacity', ['--capacity-stress', '--max-inflight', '4'])])
        with tempfile.TemporaryDirectory() as tmp:
            for name, args in cases:
                with self.subTest(name=name):
                    output = Path(os.getenv('PD_REPORT_DIR', tmp)) / (name + '.json')
                    command = [sys.executable, '-B', '-m', 'minideepinfer.verify_pd_process',
                               '--model', os.environ['PD_MODEL'], '--output', str(output), *args]
                    run = subprocess.run(command, timeout=75, capture_output=True, text=True)
                    healthy = name in ('normal', 'cancel', 'capacity')
                    self.assertEqual(run.returncode, 0 if healthy else 1, run.stderr)
                    report = json.loads(output.read_text())
                    self.assertFalse(report['orphan_risk'])
                    self.assertIs(report['passed'], healthy)
                    if healthy:
                        self.assertEqual((report['p_exitcode'], report['d_exitcode']), (0, 0))
                        self.assertEqual(set(report['resource_confidence'].values()), {'confirmed'})
                    else:
                        self.assertTrue(report['fault_control_ok'])
                    if name == 'capacity':
                        self.assertGreater(report['reserve_rejections'], 0)
                    if name in ('cancel_sent', 'duplicate_fault', 'prefill_cancel_ack', 'before_cancel'):
                        a = report['requests']['A']
                        self.assertEqual(a['status'], 'failed')
                        expected = {'cancel_sent': ['decode', 'prefill'], 'duplicate_fault': ['decode', 'prefill'],
                                    'prefill_cancel_ack': ['decode'], 'before_cancel': []}[name]
                        self.assertEqual(a['missing_cancel_acks'], expected)
                        self.assertEqual(a['cancel_unconfirmed'], bool(expected))
                        self.assertEqual(report['worker_health']['decode'], 'failed')
                    if name == 'duplicate_fault':
                        self.assertGreaterEqual(report['faults']['decode']['duplicate_notifications'], 1)
                    if name == 'after_finished':
                        row = report['requests'][report['fault_injection']['request_id']]
                        self.assertEqual(row['status'], 'finished')
                        self.assertTrue(row['output_match'])
                    if name == 'after_import_before_ack':
                        row = report['requests'][report['fault_injection']['request_id']]
                        self.assertFalse(row['release_ack'])
                        self.assertEqual(row['delivered_tokens'], 0)
