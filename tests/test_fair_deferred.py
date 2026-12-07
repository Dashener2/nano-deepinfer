"""Deferred execution keeps the round-robin policy behind the same launch/finish contract."""

import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec("torch") is not None
if AVAILABLE:
    import torch
    from minideepinfer import BatchEngine
    from minideepinfer.deferred_runner import DeferredRunner
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM


@unittest.skipUnless(AVAILABLE, "install torch for deferred model execution")
class FairDeferredTests(unittest.TestCase):
    def test_round_robin_deferred_completes_and_cleans(self):
        torch.set_num_threads(1)
        torch.manual_seed(2041)
        config = Qwen3_5Config(97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
                               ("linear_attention",) * 3 + ("full_attention",),
                               max_position_embeddings=64, partial_rotary_factor=0.5)
        runner = ModelRunner(Qwen3_5ForCausalLM(config).eval(), 64)
        deferred = DeferredRunner(runner)
        engine = BatchEngine(deferred, 64, 2, 4, True,
                             prefill_policy="round_robin", deferred=True)
        a = engine.submit(tuple(range(1, 9)), 3)
        engine.launch_step()
        engine.finish_step()
        b = engine.submit(tuple(range(20, 28)), 3)
        while True:
            steps = engine.launch_step()
            if not steps:
                break
            engine.finish_step()
        self.assertEqual(len(a.output_ids), 3)
        self.assertEqual(len(b.output_ids), 3)
        self.assertEqual(engine.cache.free_count, 64)
        self.assertEqual(runner._prefixes, {})
        self.assertEqual(runner.cache.linear_states, {})


if __name__ == "__main__":
    unittest.main()
