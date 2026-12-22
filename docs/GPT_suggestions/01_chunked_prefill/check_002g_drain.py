"""BENCH-002G independent CPU checks. Run from the repository root."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from minideepinfer.batch_engine import BatchEngine


class Recorder:
    def __init__(self):
        self.calls = []

    def run_batch(self, steps):
        self.calls.append([(s.phase, len(s.input_ids)) for s in steps])
        return tuple(7 if s.is_last_prompt_chunk else None for s in steps)

    def release(self, request_id):
        pass


class DrainTests(unittest.TestCase):
    def engine(self, policy="deadline", limit=None):
        self.runner = Recorder()
        return BatchEngine(self.runner, cache_capacity=512, max_num_seqs=3,
                           max_num_batched_tokens=128, chunked_prefill=True,
                           prefill_policy=policy, prefill_token_limit=limit)

    def check_prefill(self, engine, expected):
        before = len(self.runner.calls)
        engine.step()
        self.assertEqual(len(self.runner.calls), before + 1, "unexpected empty step")
        batch = self.runner.calls[-1]
        self.assertTrue(all(phase == "prefill" for phase, _ in batch), batch)
        self.assertEqual(sum(n for _, n in batch), expected, batch)

    def test_initial_prompt(self):
        engine = self.engine()
        engine.submit([2] * 8, max_new_tokens=40)
        self.check_prefill(engine, 8)

    def test_two_prompts_use_remaining_budget(self):
        engine = self.engine()
        for _ in range(2):
            engine.submit([3] * 96, max_new_tokens=8)
        self.check_prefill(engine, 128)

    def test_tail_after_last_decode(self):
        engine = self.engine()
        engine.submit([2], max_new_tokens=2)
        self.check_prefill(engine, 1)
        engine.submit([3] * 96, max_new_tokens=8)
        engine.submit([4] * 96, max_new_tokens=8)
        engine.step()
        batch = self.runner.calls[-1]
        self.assertEqual(sum(n for phase, n in batch if phase == "decode"), 1)
        done = sum(n for phase, n in batch if phase == "prefill")
        # A prompt completed in the mixed round starts its own Decode.
        # Drain any such requests before checking the first pure tail step.
        for _ in range(32):
            before = len(self.runner.calls)
            engine.step()
            self.assertEqual(len(self.runner.calls), before + 1, "no progress")
            batch = self.runner.calls[-1]
            amount = sum(n for phase, n in batch if phase == "prefill")
            if all(phase == "prefill" for phase, _ in batch):
                self.assertEqual(amount, min(128, 192 - done), batch)
                return
            done += amount
            if done == 192:
                return
        self.fail("pending prompts did not drain")

    def test_static_cap_still_applies(self):
        engine = self.engine("fifo", 1)
        engine.submit([2] * 8, max_new_tokens=40)
        self.check_prefill(engine, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
