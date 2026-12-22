import unittest

import torch

from benchmarks.quantization import (dequantize, error_metrics, int32_matmul_reference,
                                     saturation_metrics, symmetric_quantize, w8a8_reference)
from benchmarks.quantization.reference import (TOLERANCES, hand_case, negative_controls)


class QuantReferenceTests(unittest.TestCase):
    def test_hand_matrix_and_rounding(self):
        hand = hand_case()
        expected = hand["hand_expected"]
        self.assertEqual(expected["xq"], [[127, 0, 2, 0, -2, 0], [0, 0, 0, 0, 0, 0]])
        self.assertEqual(expected["wq"][0][:3], [64, -127, 0])
        self.assertEqual(expected["pseudo"], [[256.0, 126.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertTrue(hand["errors"]["w8a8_vs_fp32"]["finite"])

    def test_zero_row_tiny_and_saturation_policy(self):
        x = torch.tensor([[0.0, 0.0], [1.0, -1.0], [1e-12, -1e-12]])
        q, s = symmetric_quantize(x)
        self.assertEqual(q[0].tolist(), [0, 0])
        self.assertAlmostEqual(float(s[0]), 1e-6 / 127.0, places=12)
        self.assertEqual(q[1].tolist(), [127, -127])
        stats = saturation_metrics(q)
        self.assertEqual(stats["saturated"], 2)
        self.assertAlmostEqual(stats["saturation_fraction"], 2 / 6)

    def test_wrong_axis_and_invalid_inputs(self):
        controls = {row["name"]: row for row in negative_controls()}
        self.assertTrue(all(row["passed"] for row in controls.values()))
        self.assertGreater(controls["wrong_weight_axis"]["wrong_max_abs"],
                           controls["wrong_weight_axis"]["correct_max_abs"] * 5)
        x = torch.randn(2, 64) * torch.tensor([[0.01], [100.0]])
        w = torch.randn(5, 64) * torch.linspace(0.01, 10.0, 5).unsqueeze(1)
        ref = w8a8_reference(x, w)
        self.assertEqual(ref["output"].shape, (2, 5))
        self.assertLessEqual(ref["integer_max_abs"], 2**31 - 1)
        self.assertLessEqual(error_metrics(ref["output"], ref["pseudo"])["max_abs"], TOLERANCES["integer_accumulator_atol"])
        q = torch.ones(2, 4, dtype=torch.int8)
        with self.assertRaises(ValueError):
            dequantize(q, torch.ones(3), 1)
        with self.assertRaises(ValueError):
            dequantize(q.float(), torch.ones(2), 1)
        with self.assertRaises(ValueError):
            symmetric_quantize(torch.tensor([[float("nan"), 1.0]]))
        with self.assertRaises(ValueError):
            symmetric_quantize(torch.tensor([[float("inf"), 1.0]]))

    def test_non_contiguous_matches_contiguous(self):
        base = torch.randn(7, 11)
        transposed = base.t()
        self.assertFalse(transposed.is_contiguous())
        q1, s1 = symmetric_quantize(transposed)
        q2, s2 = symmetric_quantize(transposed.contiguous())
        self.assertTrue(torch.equal(q1, q2))
        self.assertTrue(torch.equal(s1, s2))

    def test_integer_crosscheck(self):
        xq = torch.randint(-127, 128, (3, 9), dtype=torch.int8)
        wq = torch.randint(-127, 128, (4, 9), dtype=torch.int8)
        acc = int32_matmul_reference(xq, wq)
        self.assertEqual(acc.dtype, torch.int32)
        self.assertEqual(acc.shape, (3, 4))
        self.assertTrue(torch.equal(acc, xq.int() @ wq.int().t()))


if __name__ == "__main__":
    unittest.main()
