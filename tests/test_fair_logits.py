"""Round-robin mixed batches match an independent full-prefix Qwen2 reference."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from minideepinfer import BatchEngine, Step
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen2 import Qwen2Config, Qwen2ForCausalLM


@unittest.skipUnless(AVAILABLE, "install the model extra for numerical tests")
class FairLogitsTests(unittest.TestCase):
    def test_every_round_robin_step_matches_full_prefix_logits(self):
        torch.set_num_threads(1)
        torch.manual_seed(2042)
        config = Qwen2Config(97, 32, 64, 2, 4, 2, max_position_embeddings=64)
        model = Qwen2ForCausalLM(config).eval()
        capacity = 48

        class RecordingRunner(ModelRunner):
            def __init__(self):
                super().__init__(model, capacity)
                self.records = []

            @torch.inference_mode()
            def run_batch(self, steps):
                logits = self.forward_batch(steps)
                self.records.append((tuple(steps), logits))
                rows = [row[-1] for step, row in zip(steps, logits) if step.is_last_prompt_chunk]
                tokens = iter(torch.stack(rows).argmax(-1).tolist() if rows else ())
                return tuple(next(tokens) if step.is_last_prompt_chunk else None for step in steps)

        runner = RecordingRunner()
        engine = BatchEngine(runner, capacity, 2, 4, True, prefill_policy="round_robin")
        engine.submit(tuple(range(1, 11)), 2)
        engine.step()
        engine.submit(tuple(range(20, 28)), 2)
        list(engine.run())
        self.assertTrue(any(len({s.request_id for s in steps}) > 1 for steps, _ in runner.records))
        full = {}
        for steps, logits in runner.records:
            for step, row in zip(steps, logits):
                full.setdefault(step.request_id, []).extend(step.input_ids)
                prefix = full[step.request_id]
                reference = ModelRunner(model, capacity)
                slots = tuple(range(len(prefix)))
                ref_step = Step(step.request_id, "prefill", tuple(prefix),
                                tuple(range(len(prefix))), slots, slots)
                expected = reference.forward_batch((ref_step,))[0][-len(step.input_ids):]
                torch.testing.assert_close(row, expected, atol=2e-6, rtol=2e-5)
                reference.release(step.request_id)
        self.assertEqual(engine.cache.free_count, capacity)


if __name__ == "__main__":
    unittest.main()
