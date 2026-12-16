import unittest

from benchmarks.metrics import enrich_trial
from benchmarks.public_bench import unified_summary


class BenchmarkMetricTests(unittest.TestCase):
    def test_slo_counts_only_successful_completed_requests(self):
        trial = dict(elapsed_ms=1000, token_budget=8,
                     rounds=[dict(prefill_tokens=4, decode_tokens=4, free_slots=2)],
                     requests={
                         'ok': dict(finish='length', ttft_ms=10, e2e_ms=20, tpot_ms=5,
                                    itl_ms=[5], max_itl_ms=5, output_tokens=2),
                         'failed_fast': dict(finish='failed', ttft_ms=1, e2e_ms=1, tpot_ms=None,
                                             itl_ms=[], max_itl_ms=0, output_tokens=0),
                         'late': dict(finish='length', ttft_ms=3000, e2e_ms=4000, tpot_ms=5,
                                      itl_ms=[5], max_itl_ms=5, output_tokens=2)})
        metrics = enrich_trial(trial, slo_ttft_ms=100, slo_e2e_ms=100)
        self.assertEqual(metrics['completed_count'], 2)
        self.assertEqual(metrics['slo_goodput'], 1.0)
        self.assertLessEqual(metrics['completed_count'], 3)

    def test_unified_summary_uses_all_repetitions_and_empty_values(self):
        def trial(value):
            return dict(policy='fifo', unified_metrics=dict(
                ttft_ms=dict(median=value, p95=value+1, maximum=value+2),
                tpot_ms=dict(median=value, p95=value+1), itl_ms=dict(median=value, p95=value+1, maximum=value+2),
                per_request_max_itl_ms=dict(median=value, p95=value+1), e2e_ms=dict(median=value, p95=value+1),
                request_throughput=value, token_throughput=value, slo_goodput=value,
                token_budget_utilization=value, completed_count=1, failed_count=0,
                kv_blocked_rounds=value, kv_blocked_requests=0))
        summary = unified_summary([trial(1), trial(3), trial(9)], 'fifo')
        self.assertEqual(summary['ttft_ms']['median']['median'], 3)
        self.assertEqual(summary['token_throughput']['maximum'], 9)
        self.assertEqual(summary['completed_count']['runs'], 3)
        self.assertEqual(summary, unified_summary([trial(9),trial(1),trial(3)], 'fifo'))
        self.assertEqual(unified_summary([trial(1),trial(5)], 'fifo')['trials'], 2)
        self.assertEqual(unified_summary([trial(1)], 'fifo')['trials'], 1)
        self.assertEqual(unified_summary([], 'fifo'), {})
        self.assertEqual(unified_summary([trial(1),trial(5),trial(6)], 'fifo')['ttft_ms']['median']['median'],5)

    def test_missing_and_thresholds(self):
        trial = dict(elapsed_ms=500, rounds=[], token_budget=8, requests={
            str(i): dict(finish=status, ttft_ms=t, e2e_ms=e, output_tokens=1)
            for i,(status,t,e) in enumerate([('length',2000,10000),('length',2001,10),
                ('length',1,10001),('length',None,2),('cancelled',1,2),('rejected',1,1),('failed',1,2)])})
        m = enrich_trial(trial)
        self.assertEqual((m['slo_count'],m['completed_count'],m['submitted_count']), (1,4,7))
        self.assertEqual(m['slo_goodput'],2)
        self.assertIsNone(m['per_request_max_itl_ms']['median'])
        self.assertIsNone(m['kv_blocked_rounds'])
        self.assertIsNone(enrich_trial(dict(trial,elapsed_ms=0))['slo_goodput'])

    def test_deduplicate_blocked_rounds(self):
        rows = {i:dict(finish='failed', admission_events=[dict(request_id=i,round=0,reason='kv_capacity')])
                for i in ('a','b')}
        m = enrich_trial(dict(requests=rows,token_budget=4,rounds=[dict(wall_ms=5,prefill_tokens=1,decode_tokens=1)]))
        self.assertEqual((m['kv_blocked_rounds'],m['kv_blocked_requests'],m['kv_blocked_ms']), (1,2,5))
        self.assertIsNone(m['full_rounds'])
