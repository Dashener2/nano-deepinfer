"""PD state handoff: exported KV plus conv/recurrent state must reproduce decode."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from minideepinfer.verify_pd import decode, export_state, import_state, prefill, stage_state
    from minideepinfer.kv_cache import SlotPool


@unittest.skipUnless(AVAILABLE, "install the model extra for numerical tests")
class PdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2037)
        cls.config = Qwen3_5Config(97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
                                   ("linear_attention",) * 3 + ("full_attention",),
                                   max_position_embeddings=64, partial_rotary_factor=0.5)
        cls.model = Qwen3_5ForCausalLM(cls.config).eval()

    def test_imported_state_matches_local_prefill_and_decode(self):
        prompt = (2, 3, 4, 5, 6, 7, 8)
        capacity, required, budget = 32, 10, 3
        ref_runner = ModelRunner(self.model, capacity)
        ref_slots = SlotPool(capacity).reserve("pd", required)
        reference, _, _ = prefill(ref_runner, prompt, 4, ref_slots, budget)
        reference_first = decode(ref_runner, reference, ref_slots, 4)

        p_runner, d_runner = ModelRunner(self.model, capacity), ModelRunner(self.model, capacity)
        p_slots = SlotPool(capacity).reserve("pd", required)
        d_slots = SlotPool(capacity).reserve("pd", required)
        request, first, _ = prefill(p_runner, prompt, 4, p_slots, budget)
        state = export_state(p_runner, "pd", p_slots, len(prompt))
        self.assertEqual(len(state["full"]), 1)
        self.assertEqual(len(state["linear"]), 3)
        self.assertGreater(state["bytes"], 0)
        moved = stage_state(state, d_runner.device)
        import_state(d_runner, "pd", d_slots, moved, len(prompt))
        self.assertEqual(len(d_runner._prefixes["pd"].slots), len(prompt))
        first_logits = decode(d_runner, request, d_slots, 4)
        self.assertEqual(request.output_ids, reference.output_ids)
        torch.testing.assert_close(first_logits, reference_first, atol=0, rtol=0)

    def test_export_copies_only_the_computed_prefix(self):
        prompt = (2, 3, 4, 5, 6)
        capacity, required = 16, 8
        runner = ModelRunner(self.model, capacity)
        slots = SlotPool(capacity).reserve("pd", required)
        prefill(runner, prompt, 4, slots, 2)
        short = export_state(runner, "pd", slots, len(prompt))
        full = export_state(runner, "pd", slots, required)
        self.assertLess(short["bytes"], full["bytes"])
        self.assertEqual(len(short["full"]), 1)


if __name__ == "__main__":
    unittest.main()
