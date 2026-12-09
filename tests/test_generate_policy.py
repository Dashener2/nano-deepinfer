"""CLI policy validation and actual engine wiring without loading a model."""

import unittest
from unittest.mock import patch

import minideepinfer
from minideepinfer import generate


class FakeRunner:
    def __init__(self):
        self.batches = []
        self.released = []

    def run_batch(self, steps):
        self.batches.append(tuple(steps))
        return tuple(7 if step.is_last_prompt_chunk else None for step in steps)

    def release(self, request_id):
        self.released.append(request_id)


class FakeTokenizer:
    eos_token_id = None

    def encode(self, text):
        lengths = {"short": 1, "long": 100, "a": 8, "b": 8}
        return tuple(range(1, lengths[text] + 1))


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

    def run_policy(self, policy, prompts):
        args = generate.parse_args([
            "--model", "/tmp/model", "--raw", "--max-new-tokens", "1",
            "--cache-capacity", "256", "--max-num-seqs", "2", "--max-batched-tokens", "4",
            "--chunked-prefill", "--prefill-policy", policy,
        ] + [value for prompt in prompts for value in ("--prompt", prompt)])
        real = minideepinfer.BatchEngine
        seen = []

        class Recorder(real):
            def __init__(self, *args_, **kwargs):
                seen.append(kwargs)
                super().__init__(*args_, **kwargs)

        runner = FakeRunner()
        with patch.object(minideepinfer, "BatchEngine", Recorder):
            generate.run_generation(runner, FakeTokenizer(), args)
        return seen[-1], runner.batches

    def test_effective_engine_config_and_plan(self):
        config, batches = self.run_policy("round_robin", ("a", "b"))
        self.assertEqual(config["prefill_policy"], "round_robin")
        self.assertFalse(config["prefill_backfill"])
        self.assertEqual([step.request_id for step in batches[0]], ["req-0", "req-1"])
        self.assertEqual([len(step.input_ids) for step in batches[0]], [2, 2])

    def test_admit_first_effective_and_plan(self):
        config, batches = self.run_policy("admit_first", ("a", "b"))
        self.assertEqual(config["prefill_policy"], "admit_first")
        self.assertEqual([step.request_id for step in batches[0]], ["req-0"])
        self.assertEqual(len(batches[0][0].input_ids), 4)

    def test_backfill_label_reaches_engine_and_plan(self):
        config, batches = self.run_policy("round_robin_backfill", ("short", "long"))
        self.assertEqual(config["prefill_policy"], "round_robin")
        self.assertTrue(config["prefill_backfill"])
        self.assertEqual([len(step.input_ids) for step in batches[0]], [1, 3])


if __name__ == "__main__":
    unittest.main()
