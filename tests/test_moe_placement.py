import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec('torch') is not None
if AVAILABLE:
    import torch
    from minideepinfer.moe_eplb import (MoEBlock, block_placement, clone_expert_copies,
                                         placed_forward)


@unittest.skipUnless(AVAILABLE, 'requires torch')
class MoEPlacementTests(unittest.TestCase):
    def test_placement_dispatch_matches_reference_and_wrong_replica_changes_output(self):
        torch.manual_seed(2040)
        moe = MoEBlock(8, 16, 4, 2).eval()
        x = torch.randn(12, 8)
        indices, weights = moe.route(x)
        placement = block_placement(4, 2)
        copies = clone_expert_copies(moe, placement)
        actual, trace = placed_forward(x, indices, weights, placement, copies,
                                       token_devices=[i % 2 for i in range(12)])
        reference = moe.reference_forward(x, indices, weights)
        self.assertTrue(torch.allclose(actual, reference, atol=1e-6, rtol=1e-6))
        self.assertEqual(len(trace), 24)
        broken = clone_expert_copies(moe, placement, perturb=(0, 0))
        wrong, _ = placed_forward(x, indices, weights, placement, broken,
                                  token_devices=[i % 2 for i in range(12)])
        self.assertFalse(torch.equal(wrong, reference))

    def test_empty_rank_and_replica_trace(self):
        torch.manual_seed(2041)
        moe = MoEBlock(4, 8, 4, 1).eval()
        x = torch.randn(3, 4)
        indices, weights = moe.route(x)
        placement = {0: (0,), 1: (0,), 2: (0,), 3: (0, 1)}
        copies = clone_expert_copies(moe, placement)
        output, trace = placed_forward(x, indices, weights, placement, copies,
                                       token_devices=[0, 0, 0])
        self.assertEqual(tuple(output.shape), (3, 4))
        self.assertEqual(len(trace), 3)
        self.assertTrue(all(row['target_device'] == 0 for row in trace))
