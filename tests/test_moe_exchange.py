import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec('torch') is not None
if AVAILABLE:
    import torch
    from minideepinfer.moe_exchange import Layer, check_routes, fixture, block_placement


@unittest.skipUnless(AVAILABLE, 'requires torch')
class ExchangeTests(unittest.TestCase):
    def test_paired_stats(self):
        from minideepinfer.benchmark_moe_collective import summarize
        a = dict(tokens=128, hidden=32, distribution='hot', layout='base', backend='hccl',
                 seed=4040, repeat=0, sends=[3, 1], receives=[3, 2], ms=dict(layer=4, expert=3),
                 start_ns=0, end_ns=4000000, extra_weight_bytes=0, scratch_peak_bytes=1, calls=5)
        b = dict(a, sends=[2, 2], receives=[1, 2], ms=dict(layer=5, expert=1),
                 start_ns=1000000, end_ns=6000000, calls=3)
        report = dict(ranks=[dict(samples=[a]), dict(samples=[b])])
        summarize(report, None)
        slow = report['summary'][0]['slow_rank']
        self.assertEqual(slow['expert']['median'], 1)
        self.assertEqual(slow['wall']['median'], 6)
        b['sends'][0] = 1
        with self.assertRaises(ValueError):
            summarize(report, None)

    def test_reverse_order_and_mismatched_metadata(self):
        data = fixture(4040, 33, 16, 'natural')
        sources = [i % 2 for i in range(33)]
        a, b = [Layer(r, 'cpu', data, block_placement(8, 2), sources) for r in range(2)]
        self.assertEqual(a.sends[1], b.receives[0])
        for layer in (a, b):
            restored = layer.meta[layer.inverse]
            self.assertEqual(restored[:, 1:3].tolist(), [[i, p] for i in layer.local for p in range(2)])
            for col in range(5):
                bad = restored.clone()
                bad[0, col] += 1
                with self.assertRaises(ValueError):
                    check_routes(bad, restored)
