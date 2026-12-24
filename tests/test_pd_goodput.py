import json
import tempfile
import unittest
from pathlib import Path
import torch

from benchmarks.pd_goodput_dataset import tokens_for, hist_summary, quantile_sorted
from benchmarks.pd_goodput_metrics import SLO, compute_request_metrics
from minideepinfer.models.qwen3_5 import _chunk_gated_delta_rule


class PDGoodputDatasetTests(unittest.TestCase):
    def test_tokens_are_deterministic_and_legal(self):
        a = tokens_for(32, 12345)
        b = tokens_for(32, 12345)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 32)
        self.assertTrue(all(2 <= x < 248320 for x in a))
        self.assertNotEqual(a, tokens_for(32, 12346))

    def test_distribution_statistics(self):
        s = hist_summary({1: 1, 2: 2, 3: 3, 4: 4}, 10)
        self.assertEqual(s['min'], 1)
        self.assertEqual(s['max'], 4)
        self.assertEqual(s['p50'], 3)
        self.assertAlmostEqual(s['mean'], 3.0)
        self.assertEqual(quantile_sorted([0, 10], 50), 5.0)


class PDGoodputMetricsTests(unittest.TestCase):
    def _trial(self):
        # arrival virtual=1s; first token at 2.5s => TTFT=1500ms; second +75ms.
        return dict(start=1_000, requests={
            'r0': dict(max_new_tokens=2, context_tokens=16, arrival=1_000_000_000,
                       deliveries=[2_500_000_000, 2_575_000_000], tokens=[1, 2], finish='length'),
            'r1': dict(max_new_tokens=1, context_tokens=8, arrival=1_000_000_000,
                       deliveries=[2_500_000_000], tokens=[1], finish='length'),
            'r2': dict(max_new_tokens=2, context_tokens=8, arrival=1_000_000_000,
                       deliveries=[2_500_000_000], tokens=[1], finish='unfinished'),
        }, real_elapsed_s=1.0, idle_skipped_s=0.1)

    def test_ttft_includes_queue_and_single_token_rule(self):
        m = compute_request_metrics(self._trial(), num_npus=4)
        r0 = m['per_request']['r0']
        r1 = m['per_request']['r1']
        self.assertEqual(r0['ttft_ms'], 1500.0)
        self.assertEqual(r0['tpot_ms'], 75.0)
        self.assertEqual(r0['e2e_ms'], 1575.0)
        self.assertTrue(r0['slo']['standard']['joint'])
        self.assertFalse(r0['slo']['strict']['joint'])  # TTFT and TPOT strict fail
        self.assertIsNone(r1['tpot_ms'])
        self.assertTrue(r1['single_output_token'])
        self.assertTrue(r1['slo']['standard']['joint'])  # TTFT-only rule; TPOT stays undefined
        self.assertEqual(r1['slo']['standard']['single_token_rule'],
                         'TPOT undefined (N/A, not zero); TTFT-only joint rule')
        self.assertEqual(m['submitted_count'], 3)
        self.assertEqual(m['completed_count'], 2)
        self.assertEqual(m['failed_count'], 1)
        self.assertAlmostEqual(m['slo']['standard']['slo_attainment'], 2/3)
        self.assertAlmostEqual(m['slo']['standard']['per_chip_goodput_rps'],
                               (2 / m['observation_full_s']) / 4)
        self.assertEqual(m['single_output_token_count'], 1)

    def test_three_slo_thresholds_use_same_raw_record(self):
        self.assertEqual(set(SLO), {'strict', 'standard', 'relaxed'})
        for name in SLO:
            m = compute_request_metrics(self._trial(), 4)['slo'][name]
            self.assertEqual(m['slo_count'], 2 if name != 'strict' else 0)
            self.assertGreater(m['slo_attainment'], 0) if name != 'strict' else self.assertEqual(m['slo_attainment'], 0)


class ChunkedDeltaRuleTests(unittest.TestCase):
    def test_chunk_matches_recurrent_reference(self):
        torch.manual_seed(7)
        B, T, H, K, V = 1, 69, 2, 8, 6
        q = torch.randn(B, T, H, K)
        k = torch.randn(B, T, H, K) * 0.2
        v = torch.randn(B, T, H, V)
        g = -torch.rand(B, T, H) * 0.2
        beta = torch.rand(B, T, H) * 0.5
        state0 = torch.randn(B, H, K, V)
        out, st = _chunk_gated_delta_rule(q, k, v, g, beta, 64, state0, True)
        ref_out = []
        ref_state = state0.clone().float()
        qf = q.transpose(1, 2).float(); kf = k.transpose(1, 2).float()
        vf = v.transpose(1, 2).float(); gf = g.transpose(1, 2).float(); bf = beta.transpose(1, 2).float()
        for t in range(T):
            ref_state = ref_state * gf[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
            pred = (ref_state * kf[:, :, t].unsqueeze(-1)).sum(-2)
            corr = (vf[:, :, t] - pred) * bf[:, :, t].unsqueeze(-1)
            ref_state = ref_state + kf[:, :, t].unsqueeze(-1) * corr.unsqueeze(-2)
            ref_out.append((ref_state * qf[:, :, t].unsqueeze(-1)).sum(-2) * (K ** -0.5))
        ref_out = torch.stack(ref_out, dim=2).transpose(1, 2)
        self.assertLess(float((out.float() - ref_out.float()).abs().max()), 2e-4)
        self.assertLess(float((st - ref_state).abs().max()), 2e-4)


if __name__ == '__main__':
    unittest.main()
