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

    def test_import_rejects_bad_state_and_decodes_on_noncontiguous_slots(self):
        p, d = ModelRunner(self.model, 64), ModelRunner(self.model, 64)
        from minideepinfer.engine import Request
        from minideepinfer.kv_cache import SlotPool
        from minideepinfer.pd_runtime import local_reference, prefill_request
        from minideepinfer.planning import plan_step
        p_slots = SlotPool(64).reserve("x", 12)
        request = Request("x", tuple(range(1, 9)), 3)
        request, first, _ = prefill_request(p, request, p_slots, 4)
        state = export_state(p, "x", p_slots, model_id="tiny", prompt_len=8,
                             max_new_tokens=3, eos_token_id=None, first_token=first)
        d_slots = SlotPool(64).reserve("x", 12)
        # Deliberately use a noncontiguous logical order on D.
        import_state(d, state, "x", tuple(reversed(d_slots)), model_id="tiny", prompt_len=8)
        self.assertIn("x", d._prefixes)
        d_slots_ordered = tuple(reversed(d_slots))
        decode = Request("x", tuple([0]) * 8, 3)
        decode.num_cached_tokens, decode.output_ids = 8, [first]
        step = plan_step(decode, d_slots_ordered, 8, 1, first)
        row = d.forward_batch((step,))[0][-1].float().cpu()
        expected = local_reference(self.model, request.prompt_ids, 3, None, 64)["first_decode_logits"]
        torch.testing.assert_close(row, expected, atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            import_state(d, state, "y", d_slots, model_id="other", prompt_len=8)
        with self.assertRaises(ValueError):
            import_state(d, state, "x", d_slots, model_id="tiny", prompt_len=8,
                         handoff_id="other")
        with self.assertRaises(ValueError):
            import_state(d, state, "x", d_slots, model_id="tiny", prompt_len=8,
                         max_new_tokens=4)
        with self.assertRaises(ValueError):
            import_state(d, state, "x", d_slots, model_id="tiny", prompt_len=8,
                         eos_token_id=1)
        with self.assertRaises(ValueError):
            import_state(d, state, "x", d_slots, model_id="tiny", prompt_len=7)
        wrong_token = dict(state, first_token=999999, output_ids=[999999])
        with self.assertRaises(ValueError):
            import_state(d, wrong_token, "x", d_slots, model_id="tiny", prompt_len=8)
        bad = dict(state, kv={k: (v[0][:-1], v[1][:-1]) for k, v in state["kv"].items()})
        with self.assertRaises(ValueError):
            import_state(d, bad, "x", d_slots, model_id="tiny", prompt_len=8)
        bad = dict(state, linear={layer: (history[:-1], recurrent)
                                  for layer, (history, recurrent) in state["linear"].items()})
        with self.assertRaises(ValueError):
            import_state(d, bad, "x", d_slots, model_id="tiny", prompt_len=8)




@unittest.skipUnless(AVAILABLE, "install the model extra for PD boundary tests")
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

    def test_budget_admission_and_drain_without_double_count(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        from minideepinfer.pd_state import estimate_state_bytes
        prompt = tuple(range(1, 9))
        estimate = estimate_state_bytes(self.model_holder.config, 8)
        work = [dict(name="A", prompt_ids=prompt, max_new_tokens=2,
                     eos_token_id=None, arrival_ms=0),
                dict(name="B", prompt_ids=prompt, max_new_tokens=2,
                     eos_token_id=None, arrival_ms=0)]
        coordinator = PDCoordinator(ModelRunner(self.model_holder, 64),
                                    ModelRunner(self.model_holder, 64), "tiny",
                                    capacity=64, capture_logits=True, max_inflight=2,
                                    max_inflight_bytes=estimate * 3 // 2, budget=4)
        coordinator.start()
        report = coordinator.run(work, timeout_seconds=30)
        self.assertTrue(report["outputs_match_reference"])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])


        coordinator = PDCoordinator(ModelRunner(self.model_holder, 64),
                                    ModelRunner(self.model_holder, 64), "tiny",
                                    capacity=64, capture_logits=True, max_inflight=2,
                                    max_inflight_bytes=max(1, estimate - 1), budget=4)
        coordinator.start()
        report = coordinator.run(work[:1], timeout_seconds=30)
        self.assertEqual(report["requests"]["A"]["status"], "failed")
        self.assertFalse(report["passed"])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])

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


@unittest.skipUnless(AVAILABLE, "install the model extra for PD failure tests")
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
        self.assertFalse(report["passed"])
        self.assertEqual(report["unexpected_failures"], ["A"])
        self.assertIsNone(report["outputs_match_reference"])
        self.assertIsNone(report["numerical_logits_checked"])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])

        class UnsafeRunner(FailRunner):
            def synchronize(self):
                raise RuntimeError("injected synchronize failure")

        coordinator = PDCoordinator(ModelRunner(self.model, 64), UnsafeRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=1, budget=4)
        coordinator.start()
        report = coordinator.run([dict(name="A", prompt_ids=tuple(range(1, 9)),
                                       max_new_tokens=3, eos_token_id=None, arrival_ms=0)],
                                 timeout_seconds=30)
        self.assertEqual(report["requests"]["A"]["status"], "failed")
        self.assertFalse(report["passed"])
        self.assertFalse(report["clean_decode"])



@unittest.skipUnless(AVAILABLE, "install the model extra for PD cancellation tests")
class PdAllCancelledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2053)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_all_expected_cancellations_can_pass_without_output_claims(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        coordinator = PDCoordinator(ModelRunner(self.model, 64), ModelRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=1, budget=4)
        coordinator.start()
        report = coordinator.run([dict(name="A", prompt_ids=tuple(range(1, 9)),
                                       max_new_tokens=3, eos_token_id=None, arrival_ms=0)],
                                 cancel_after={"A": 0}, timeout_seconds=30)
        self.assertEqual(report["cancelled_count"], 1)
        self.assertIsNone(report["outputs_match_reference"])
        self.assertIsNone(report["numerical_logits_checked"])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])



@unittest.skipUnless(AVAILABLE, "install the model extra for PD cancellation budget tests")
class PdCancelBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2054)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_cancelled_request_keeps_budget_until_ack_then_next_proceeds(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        from minideepinfer.pd_state import estimate_state_bytes
        prompt = tuple(range(1, 9))
        estimate = estimate_state_bytes(self.model.config, 8)
        work = [dict(name="A", prompt_ids=prompt, max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0),
                dict(name="B", prompt_ids=prompt, max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0)]
        coordinator = PDCoordinator(ModelRunner(self.model, 64), ModelRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=2, max_inflight_bytes=estimate + 1, budget=4)
        coordinator.start()
        report = coordinator.run(work, cancel_after={"A": 0}, timeout_seconds=30)
        self.assertEqual(report["requests"]["A"]["status"], "cancelled")
        self.assertEqual(report["requests"]["B"]["status"], "finished")
        self.assertEqual(report["outstanding"], [])
        self.assertTrue(report["clean_prefill"] and report["clean_decode"])


@unittest.skipUnless(AVAILABLE, "install the model extra for PD cancel ordering tests")
class PdCancelOrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2055)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_cancel_before_arrival_never_submits(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        coordinator = PDCoordinator(ModelRunner(self.model, 64), ModelRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=1, budget=4)
        coordinator.start()
        report = coordinator.run([dict(name="late", prompt_ids=tuple(range(1, 9)),
                                       max_new_tokens=3, eos_token_id=None, arrival_ms=50)],
                                 cancel_after={"late": 0}, timeout_seconds=30)
        row = report["requests"]["late"]
        self.assertEqual(row["status"], "cancelled")
        self.assertIsNone(row["p_prefill_start_ms"])
        self.assertEqual(report["outstanding"], [])

    def test_event_table_isolates_cancelling_requests(self):
        from minideepinfer.pd_runtime import PDCoordinator
        for kind in ("prefilled", "reserved", "imported", "decoded", "finished"):
            self.assertFalse(PDCoordinator._event_allowed({"status": "cancelling"}, kind))
        self.assertTrue(PDCoordinator._event_allowed({"status": "cancelling"}, "cancelled"))
        self.assertTrue(PDCoordinator._event_allowed({"status": "cancelling"}, "failed"))
        self.assertTrue(PDCoordinator._event_allowed({"status": "finished"}, "released"))

    def test_import_failure_with_sync_failure_isolates_resources(self):
        from unittest.mock import patch
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator

        class UnsafeRunner(ModelRunner):
            def synchronize(self):
                raise RuntimeError("injected import sync failure")

        coordinator = PDCoordinator(ModelRunner(self.model, 64), UnsafeRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=1, budget=4)
        coordinator.start()
        with patch("minideepinfer.pd_runtime.import_state", side_effect=RuntimeError("partial import")):
            report = coordinator.run([dict(name="A", prompt_ids=tuple(range(1, 9)),
                                           max_new_tokens=3, eos_token_id=None, arrival_ms=0)],
                                     timeout_seconds=30)
        self.assertEqual(report["requests"]["A"]["status"], "failed")
        self.assertFalse(report["passed"])
        self.assertFalse(report["clean_decode"])



@unittest.skipUnless(AVAILABLE, "install the model extra for PD partial import tests")
class PdPartialImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2056)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_copy_failure_after_first_write_does_not_set_prefix(self):
        from unittest.mock import patch
        from minideepinfer.engine import Request
        from minideepinfer.kv_cache import SlotPool
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import prefill_request
        from minideepinfer.pd_state import export_state, import_state
        p = ModelRunner(self.model, 64)
        p_slots = SlotPool(64).reserve("x", 12)
        request = Request("x", tuple(range(1, 9)), 3)
        request, first, _ = prefill_request(p, request, p_slots, 4)
        state = export_state(p, "x", p_slots, model_id="tiny", prompt_len=8,
                             max_new_tokens=3, eos_token_id=None, first_token=first)
        d = ModelRunner(self.model, 64)
        d_slots = SlotPool(64).reserve("x", 12)
        original = torch.Tensor.index_copy_
        calls = 0
        def flaky(tensor, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("partial copy failure")
            return original(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, "index_copy_", flaky):
            with self.assertRaises(RuntimeError):
                import_state(d, state, "x", d_slots, model_id="tiny", prompt_len=8)
        self.assertNotIn("x", d._prefixes)
        self.assertGreaterEqual(calls, 2)



@unittest.skipUnless(AVAILABLE, "install the model extra for PD release budget tests")
class PdReleaseBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2057)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_release_gate_keeps_staging_budget_until_ack(self):
        import threading
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        from minideepinfer.pd_state import estimate_state_bytes
        prompt = tuple(range(1, 9))
        estimate = estimate_state_bytes(self.model.config, 8)
        gate, entered = threading.Event(), threading.Event()
        coordinator = PDCoordinator(ModelRunner(self.model, 64), ModelRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=2, max_inflight_bytes=estimate + 1,
                                    budget=4, prefill_release_gate=gate,
                                    prefill_release_entered=entered)
        coordinator.start()
        work = [dict(name="A", prompt_ids=prompt, max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0),
                dict(name="B", prompt_ids=prompt, max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0)]
        result = []
        thread = threading.Thread(target=lambda: result.append(coordinator.run(work, timeout_seconds=30)))
        thread.start()
        self.assertTrue(entered.wait(10), "P release gate was not reached")
        # While P release is paused, B must not have completed/prefilled using A's staging bytes.
        self.assertTrue(thread.is_alive())
        gate.set()
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive())
        report = result[0]
        self.assertEqual(report["requests"]["A"]["status"], "finished")
        self.assertEqual(report["requests"]["B"]["status"], "finished")
        self.assertTrue(report["requests"]["A"]["release_ack"])
        self.assertTrue(report["requests"]["B"]["release_ack"])
        self.assertTrue(any(row["request"] == "B" and row["reason"] == "staging_bytes"
                            for row in report["backpressure_trace"]))
        self.assertEqual(report["outstanding"], [])



@unittest.skipUnless(AVAILABLE, "install the model extra for PD unsafe worker tests")
class PdUnsafeWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(2058)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def test_cancelling_retry_is_blocked(self):
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator
        coordinator = PDCoordinator(ModelRunner(self.model, 64), ModelRunner(self.model, 64),
                                    "tiny", capacity=64, max_inflight=1, budget=4)
        record = dict(status="cancelling", cancel_requested=True, cancel_pending={"prefill"},
                      unsafe_worker=False, name="A")
        self.assertFalse(coordinator._can_reserve(record))
        record.update(status="waiting_for_D", cancel_requested=False, cancel_pending=set())
        self.assertTrue(coordinator._can_reserve(record))
        record["unsafe_worker"] = True
        self.assertFalse(coordinator._can_reserve(record))
        record["unsafe_worker"] = False
        coordinator.worker_health["decode"] = "failed"
        self.assertFalse(coordinator._can_reserve(record))

    def test_unsafe_failure_promotes_worker_health(self):
        from unittest.mock import patch
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import PDCoordinator

        class UnsafeRunner(ModelRunner):
            def synchronize(self):
                raise RuntimeError("injected sync failure")

        coordinator = PDCoordinator(ModelRunner(self.model, 64), UnsafeRunner(self.model, 64),
                                    "tiny", capacity=64, capture_logits=True,
                                    max_inflight=2, budget=4)
        coordinator.start()
        work = [dict(name="A", prompt_ids=tuple(range(1, 9)), max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0),
                dict(name="B", prompt_ids=tuple(range(20, 28)), max_new_tokens=3,
                     eos_token_id=None, arrival_ms=0)]
        with patch("minideepinfer.pd_runtime.import_state", side_effect=RuntimeError("partial import")):
            report = coordinator.run(work, timeout_seconds=30)
        self.assertEqual(report["worker_health"]["decode"], "failed")
        self.assertTrue(report["worker_fault"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["failed_count"], 2)
        self.assertEqual(report["outstanding"], [])

    def test_unsafe_decode_rejects_later_reserve(self):
        import queue
        from unittest.mock import patch
        from minideepinfer.model_runner import ModelRunner
        from minideepinfer.pd_runtime import DecodeWorker

        class UnsafeRunner(ModelRunner):
            def synchronize(self):
                raise RuntimeError("injected sync failure")

        out = queue.Queue()
        worker = DecodeWorker(UnsafeRunner(self.model, 64), "tiny", out, 64,
                              capture_logits=True, decode_state_fn=lambda state: state)
        worker.start()
        worker.reserve("A", 8, 3, None)
        self.assertTrue(out.get(timeout=5)["ok"])
        with patch("minideepinfer.pd_runtime.import_state", side_effect=RuntimeError("partial import")):
            worker.import_state("A", {})
            failed = out.get(timeout=5)
        self.assertEqual(failed["event"], "failed")
        self.assertTrue(failed["unsafe"])
        worker.reserve("B", 8, 3, None)
        rejected = out.get(timeout=5)
        self.assertFalse(rejected["ok"])
        self.assertIn("unsafe", rejected["reason"])
        worker.stop()
        worker.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
