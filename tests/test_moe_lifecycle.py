import importlib.util
import json
import os
import time
import unittest
from pathlib import Path

AVAILABLE = importlib.util.find_spec('torch') is not None
if AVAILABLE:
    from minideepinfer.verify_moe_ep import run_case


@unittest.skipUnless(AVAILABLE, 'requires torch')
class Lifecycle(unittest.TestCase):
    def test_faults(self):
        rows = {}
        for fault, reason in [('load', 'injected load failure'), ('partial_start', 'partial_start'),
                              ('exit', 'exited before result'), ('timeout', 'TimeoutError'),
                              ('combine', 'injected combine'), ('reference', 'injected reference'),
                              ('duplicate', 'duplicate'), ('wrong_batch', 'mismatched')]:
            with self.subTest(fault=fault):
                start = time.monotonic()
                row = run_case(42, ('cpu', 'cpu'), {0: (0,), 1: (1,)}, fault=fault,
                               timeout=.25 if fault == 'timeout' else 10)
                row['elapsed_seconds'] = time.monotonic()-start
                rows[fault] = row
                self.assertLess(row['elapsed_seconds'], 30)
                self.assertFalse(row['execution_passed'])
                self.assertIn(reason, row['worker_error'])
                self.assertTrue(row['pipes_closed'])
                self.assertFalse(any(row['alive_final']))
                if fault == 'timeout':
                    self.assertTrue(row['forced'])
                for pid in row['pids']:
                    if os.name == "nt":
                        # os.kill(pid, 0) terminates a process on Windows.
                        import _winapi
                        try:
                            handle = _winapi.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
                        except OSError as exc:
                            self.assertEqual(exc.winerror, 87)  # no such PID
                        else:
                            try:
                                self.assertEqual(_winapi.WaitForSingleObject(handle, 0), 0)
                            finally:
                                _winapi.CloseHandle(handle)
                    else:
                        with self.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)
        if os.getenv('EP_FAULT_REPORT'):
            Path(os.environ['EP_FAULT_REPORT']).write_text(json.dumps(rows, indent=2)+'\n')
