"""Toy MoE routing, grouped execution and EPLB replica planning."""

import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec("torch") is not None
if AVAILABLE:
    import torch
    from minideepinfer.moe_eplb import (build_toy_moe, block_placement, plan_eplb, rebalance,
                                        run_case, run_scaled_case, simulate)


@unittest.skipUnless(AVAILABLE, "install torch")
class MoeEplbTests(unittest.TestCase):
    def test_grouped_forward_matches_per_token_reference(self):
        torch.manual_seed(11)
        moe = build_toy_moe(16, 32, 4, 2)
        x = torch.randn(32, 16)
        indices, weights = moe.route(x)
        torch.testing.assert_close(moe.forward_parallel(x, indices, weights),
                                   moe.reference_forward(x, indices, weights), atol=1e-6, rtol=1e-6)

    def test_eplb_reduces_imbalance_without_changing_outputs(self):
        row = run_case(seed=2026, tokens=256, hidden=32, intermediate=64,
                       experts=4, top_k=2, devices=2, extra_replicas=1, device="cpu")
        self.assertTrue(row["output_allclose"])
        self.assertTrue(row["planned_output_allclose"])
        self.assertTrue(row['grouped_matches_planned'])
        self.assertTrue(row['perturbed_replica_changes_output'])
        self.assertEqual(sum(row['planned_target_device_counts']), row['tokens'] * row['top_k'])
        for trace in row['planned_dispatch_trace']:
            self.assertIn(trace['target_device'], row['eplb_placement'][str(trace['expert'])])
        self.assertGreaterEqual(row["eplb"]["imbalance"], 1.0)
        self.assertLess(row["eplb"]["imbalance"], row["base"]["imbalance"])
        self.assertGreater(row["imbalance_reduction"], 1.0)
        self.assertTrue(all(len(devices) >= 1 for devices in row["eplb_placement"].values()))

    def test_scaled_rebalance_balances_and_reports_moves(self):
        row = run_scaled_case(seed=3, tokens=128, hidden=16, experts=8, top_k=2,
                              devices=4, replicas=0, device="cpu")
        self.assertLess(row["eplb"]["imbalance"], row["base"]["imbalance"])
        self.assertGreater(row["moved_experts"], 0)
        placement, loads, replicated = rebalance([10, 8, 2, 0], 2, 0)
        self.assertEqual(sum(loads), 20)
        self.assertEqual(replicated, 0)
        self.assertEqual(sorted(device for devices_ in placement.values() for device in devices_),
                         [0, 0, 1, 1])

    def test_placement_and_simulation_validation(self):
        with self.assertRaises(ValueError):
            build_toy_moe(16, 32, 4, 5)
        with self.assertRaises(ValueError):
            block_placement(5, 2)
        indices = torch.tensor([[0], [1]])
        with self.assertRaises(ValueError):
            simulate(indices, [0, 1], {0: (), 1: (0,)}, 2, 16)
        with self.assertRaises(ValueError):
            plan_eplb(indices, [0, 1], {0: (0,), 1: (1,)}, 2, 16, -1)


if __name__ == "__main__":
    unittest.main()
