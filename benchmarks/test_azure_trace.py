import json
import tempfile
from pathlib import Path
import unittest
from benchmarks.azure_trace import convert
from benchmarks.metrics import enrich_trial

class AzureTraceTests(unittest.TestCase):
    def test_conversion_time_scale_and_stable_order(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/"trace.csv"; source.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00.100+00:00,8,3\n2024-01-01 00:00:00.100+00:00,8,3\n")
            output=Path(d)/"w.json"; report=convert(source,"code",output,limit=2,time_scale=2,max_context=8,max_generated=3)
            self.assertEqual([r["arrival_ms"] for r in report["requests"]],[0.0,0.0])
            self.assertEqual(report["requests"][0]["source_line"],2)
            self.assertTrue(report["workload_content_sha256"])
    def test_metric_slo_and_budget_are_deterministic(self):
        trial=dict(elapsed_ms=1000,token_budget=10,rounds=[{"prefill_tokens":5,"decode_tokens":5,"free_slots":1}],requests={"a":{"ttft_ms":10,"e2e_ms":50,"tpot_ms":4,"itl_ms":[4],"max_itl_ms":4,"output_tokens":5,"finish":"length"}})
        m=enrich_trial(trial,slo_ttft_ms=20,slo_e2e_ms=100)
        self.assertEqual(m["completed_count"],1); self.assertEqual(m["slo_goodput"],1.0); self.assertEqual(m["token_budget_utilization"],1.0)
