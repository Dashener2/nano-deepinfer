import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec('torch') is not None
if AVAILABLE:
    import torch
    from minideepinfer.moe_exchange import Layer, check_routes, fixture, block_placement


@unittest.skipUnless(AVAILABLE, 'requires torch')
class ExchangeTests(unittest.TestCase):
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
