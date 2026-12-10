"""PD wire format: roundtrip and malformed packets."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from minideepinfer.engine import Request
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from minideepinfer.pd_codec import decode_state, encode_state
    from minideepinfer.pd_runtime import prefill_request
    from minideepinfer.pd_state import export_state


@unittest.skipUnless(AVAILABLE, "install the model extra for PD codec tests")
class PdCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2060)
        cls.model = Qwen3_5ForCausalLM(Qwen3_5Config(
            97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
            ("linear_attention",) * 3 + ("full_attention",),
            max_position_embeddings=64, partial_rotary_factor=0.5)).eval()

    def state(self):
        runner = ModelRunner(self.model, 64)
        slots = SlotPool(64).reserve("x", 12)
        request = Request("x", tuple(range(1, 9)), 3)
        request, first, _ = prefill_request(runner, request, slots, 4)
        return export_state(runner, "x", slots, model_id="tiny-model", prompt_len=8,
                            max_new_tokens=3, eos_token_id=None, first_token=first)

    def test_roundtrip_and_malformed_packets(self):
        packet = encode_state(self.state())
        restored = decode_state(packet)
        self.assertEqual(restored["model_id"], "tiny-model")
        self.assertEqual(restored["format"], "fp32")
        self.assertEqual(len(restored["kv"]), 1)
        self.assertEqual(len(restored["linear"]), 3)
        with self.assertRaises(ValueError):
            decode_state({"meta": packet["meta"], "payload": packet["payload"][:-4]})
        with self.assertRaises(ValueError):
            decode_state({"meta": packet["meta"], "payload": packet["payload"] + b"x"})
        bad = packet["meta"].replace(b'"wire_format": "pdq1"', b'"wire_format": "pdq2"')
        with self.assertRaises(ValueError):
            decode_state({"meta": bad, "payload": packet["payload"]})
