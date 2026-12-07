"""CLI policy validation without loading a model."""

import unittest

from minideepinfer import generate


class GeneratePolicyTests(unittest.TestCase):
    def test_default_is_fifo(self):
        args = generate.parse_args(["--model", "/tmp/model", "--prompt", "hi"])
        self.assertEqual(args.prefill_policy, "fifo")

    def test_batch_paths_accept_policies(self):
        for policy in ("admit_first", "round_robin", "round_robin_backfill"):
            args = generate.parse_args(["--model", "/tmp/model", "--prompt", "a", "--prompt", "b",
                                        "--chunked-prefill", "--prefill-policy", policy])
            self.assertEqual(args.prefill_policy, policy)

    def test_unsupported_paths_are_rejected(self):
        with self.assertRaises(SystemExit):
            generate.parse_args(["--model", "/tmp/model", "--pipeline", "--prefill-policy", "round_robin"])
        with self.assertRaises(SystemExit):
            generate.parse_args(["--model", "/tmp/model", "--single", "--prefill-policy", "round_robin"])
        with self.assertRaises(SystemExit):
            generate.parse_args(["--model", "/tmp/model", "--prompt", "a", "--prefill-policy", "round_robin"])


if __name__ == "__main__":
    unittest.main()
