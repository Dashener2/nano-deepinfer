import unittest
from pathlib import Path

from benchmarks.quantization.verify import corruption_demo, validate_all

RESULTS = Path(__file__).resolve().parents[1] / "docs/new_job/quantization/round01/results"


class QuantVerifyTests(unittest.TestCase):
    @unittest.skipUnless((RESULTS / "quant001-probe.json").exists(), "quant results not generated")
    def test_raw_results_recompute(self):
        computed = validate_all(RESULTS)
        self.assertEqual(computed["quant003"]["cells"], 33)
        self.assertEqual(computed["quant004"]["npu_samples"], 6)

    @unittest.skipUnless((RESULTS / "quant001-probe.json").exists(), "quant results not generated")
    def test_corruption_copies_rejected(self):
        outcomes = corruption_demo(RESULTS)
        self.assertEqual(set(outcomes), {"missing_M3", "wrong_warmup", "fake_native_hit",
                                         "wrong_denominator", "tampered_scale"})
        self.assertTrue(all(row["rejected"] for row in outcomes.values()))


if __name__ == "__main__":
    unittest.main()
