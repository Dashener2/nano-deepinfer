"""Multi-request transient P/D workers, state handoff and coordination."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from minideepinfer.pd_runtime import PDCoordinator
    from minideepinfer.pd_state import export_state, import_state


@unittest.skipUnless(AVAILABLE, "install the model extra for PD runtime tests")
class PdRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2050)
        cls.config = Qwen3_5Config(97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
                                   ("linear_attention",) * 3 + ("full_attention",),
                                   max_position_embeddings=64, partial_rotary_factor=0.5)
        cls.model = Qwen3_5ForCausalLM(cls.config).eval()

    def coordinator(self, capacity=64, capture=True, max_inflight=2):
        p = ModelRunner(self.model, capacity)
        d = ModelRunner(self.model, capacity)
        return PDCoordinator(p, d, "tiny", capacity=capacity, capture_logits=capture,
                             max_inflight=max_inflight, budget=4)

    def test_multiple_requests_match_local_reference_and_clean(self):
        coordinator = self.coordinator()
        workload = [
            dict(name="A", prompt_ids=tuple(range(1, 9)), max_new_tokens=3,
                 eos_token_id=None, arrival_ms=0),
            dict(name="B", prompt_ids=tuple(range(20, 28)), max_new_tokens=3,
                 eos_token_id=None, arrival_ms=0),
            dict(name="C", prompt_ids=tuple(range(40, 48)), max_new_tokens=2,
                 eos_token_id=None, arrival_ms=5),
        ]
        coordinator.start()
        report = coordinator.run(workload, timeout_seconds=30)
        self.assertEqual(report["outstanding"], [])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])
        self.assertTrue(report["outputs_match_reference"])
        self.assertTrue(report["numerical_logits_checked"])
        self.assertEqual(report["requests"]["A"]["status"], "finished")
        self.assertEqual(report["requests"]["B"]["status"], "finished")
        self.assertEqual(report["requests"]["C"]["status"], "finished")
        self.assertEqual(report["peak_state_bytes"] > 0, True)
        self.assertGreaterEqual(report["max_d_batch"], 1)

    def test_cancel_before_or_during_transfer_cleans_both_sides(self):
        coordinator = self.coordinator()
        workload = [
            dict(name="long", prompt_ids=tuple(range(1, 13)), max_new_tokens=4,
                 eos_token_id=None, arrival_ms=0),
            dict(name="cancel", prompt_ids=tuple(range(20, 32)), max_new_tokens=4,
                 eos_token_id=None, arrival_ms=0),
        ]
        coordinator.start()
        report = coordinator.run(workload, cancel_after={"cancel": 0}, timeout_seconds=30)
        self.assertEqual(report["requests"]["cancel"]["status"], "cancelled")
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])
        self.assertIn(report["requests"]["long"]["status"], ("finished", "cancelled"))

    def test_import_rejects_model_mismatch_and_accepts_noncontiguous_slots(self):
        p, d = ModelRunner(self.model, 64), ModelRunner(self.model, 64)
        from minideepinfer.kv_cache import SlotPool
        p_slots = SlotPool(64).reserve("x", 12)
        request = __import__("minideepinfer.engine", fromlist=["Request"]).Request("x", tuple(range(1, 9)), 3)
        from minideepinfer.pd_runtime import prefill_request
        request, first, _ = prefill_request(p, request, p_slots, 4)
        state = export_state(p, "x", p_slots, model_id="tiny", prompt_len=8,
                             max_new_tokens=3, eos_token_id=None, first_token=first)
        d_slots = SlotPool(64).reserve("x", 12)
        # Deliberately move D's allocation to a noncontiguous logical order.
        import_state(d, state, "x", tuple(reversed(d_slots)), model_id="tiny", prompt_len=8)
        self.assertIn("x", d._prefixes)
        with self.assertRaises(ValueError):
            import_state(d, state, "y", d_slots, model_id="other", prompt_len=8)


if __name__ == "__main__":
    unittest.main()


class PdBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2051)
        cls.model_holder = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_max_new_one_and_first_token_eos(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator, local_reference
        prompt = tuple(range(1, 9))
        reference = local_reference(self.model_holder, prompt, 2, None, 64)
        first = reference["tokens"][0]
        work = [dict(name="one", prompt_ids=prompt, max_new_tokens=1,
                     eos_token_id=None, arrival_ms=0),
                dict(name="eos", prompt_ids=prompt, max_new_tokens=2,
                     eos_token_id=first, arrival_ms=0)]
        coordinator = PDCoordinator(ModelRunner(self.model_holder, 64),
                                    ModelRunner(self.model_holder, 64), "tiny",
                                    capacity=64, capture_logits=True, max_inflight=2, budget=4)
        coordinator.start()
        report = coordinator.run(work, timeout_seconds=30)
        self.assertEqual(report["requests"]["one"]["status"], "finished")
        self.assertEqual(report["requests"]["eos"]["status"], "finished")
        self.assertTrue(report["outputs_match_reference"])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])
        self.assertEqual(report["requests"]["one"]["output_tokens"], 1)

    def test_decode_capacity_and_duplicate_reservations_are_rejected(self):
        import queue
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import DecodeWorker
        out = queue.Queue()
        worker = DecodeWorker(ModelRunner(self.model_holder, 16), "tiny", out, 16)
        worker.start()
        worker.reserve("A", 8, 3, None)
        first = out.get(timeout=5)
        self.assertTrue(first["ok"])
        worker.reserve("B", 8, 3, None)
        second = out.get(timeout=5)
        self.assertFalse(second["ok"])
        worker.reserve("A", 8, 3, None)
        third = out.get(timeout=5)
        self.assertFalse(third["ok"])
        worker.stop()
        worker.join(timeout=5)


class PdBoundaryFailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2052)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_decode_runner_failure_marks_request_failed_and_reclaims(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator

        class FailRunner(ModelRunner):
            def forward_batch(self, steps):
                raise RuntimeError("injected decode failure")

        p = ModelRunner(self.model, 64)
        d = FailRunner(self.model, 64)
        coordinator = PDCoordinator(p, d, "tiny", capacity=64, capture_logits=True,
                                    max_inflight=1, budget=4)
        coordinator.start()
        report = coordinator.run([dict(name="A", prompt_ids=tuple(range(1, 9)),
                                       max_new_tokens=3, eos_token_id=None, arrival_ms=0)],
                                 timeout_seconds=30)
        self.assertEqual(report["requests"]["A"]["status"], "failed")
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])
