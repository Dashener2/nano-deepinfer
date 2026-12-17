import unittest
from types import SimpleNamespace

from benchmarks.prof_baseline import compare, execute, metrics, summarize


class BaselineTests(unittest.TestCase):
    def test_synchronous_batch_clock(self):
        class Fake:
            def __init__(self):
                self.ids = []
                self.phase = 'prefill'

            def submit(self, prompt, count):
                self.ids.append(len(self.ids))
                return SimpleNamespace(request_id=self.ids[-1])

            def step(self):
                rows = [SimpleNamespace(request_id=i, token_id=0, phase=self.phase) for i in self.ids]
                self.phase = 'decode'
                return rows

        clock = iter([0, 100000000, 110000000, 140000000]).__next__
        _, rounds, m = execute(Fake(), [(1,), (2,)], 3, clock)
        self.assertEqual([r['batch'] for r in rounds], [2]*3)
        self.assertEqual(m['ttft_ms'], 100)
        self.assertEqual(m['tpot_ms'], 20)
        self.assertEqual(m['itl_median_ms'], 20)
        self.assertEqual(m['itl_p95_ms'], 30)
        self.assertEqual(m['decode_tps'], 100)
        self.assertAlmostEqual(m['e2e_tps'], 6/.14)

    def test_single_output(self):
        m = metrics(10, [[1000000010]])
        self.assertEqual(m['e2e_tps'], 1)
        for key in ('decode_tps', 'tpot_ms', 'itl_p95_ms', 'itl_median_ms'):
            self.assertIsNone(m[key])

    def test_actual_counts_and_common_window(self):
        m = metrics(0, [[1, 3, 5], [2, 7]])
        self.assertEqual(m['decode_tps'], 3e9/6)
        self.assertEqual(m['e2e_tps'], 5e9/7)
        self.assertEqual(m['itl_count'], 3)

    def test_invalid_delivery(self):
        for stamps in ([], [[]], [[0]], [[2, 1]], [[1, 1]]):
            with self.assertRaises(ValueError):
                metrics(0, stamps)

    def test_repetitions(self):
        self.assertEqual(summarize([5, 1, 3, None]),
                         dict(n=3, median=3, minimum=1, maximum=5, relative_range=4/3))
        self.assertIsNone(summarize([None]))

    def test_reference_mismatch(self):
        self.assertEqual(compare([1], [1, 2]), 1)
        self.assertEqual(compare([3, 1], [1, 3]), 0)
        self.assertIsNone(compare([1, 2], [1, 2]))
