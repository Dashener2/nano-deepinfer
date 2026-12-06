"""INT8 full-attention KV storage: roundtrip error, memory, and a generation smoke test."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from minideepinfer import Engine
    from minideepinfer.hybrid_cache import HybridCache
    from minideepinfer.kv_group import GroupQuantizedCache
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM


@unittest.skipUnless(AVAILABLE, "install the model extra for numerical tests")
class KvQuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2036)
        cls.config = Qwen3_5Config(97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
                                   ("linear_attention",) * 3 + ("full_attention",),
                                   max_position_embeddings=64, partial_rotary_factor=0.5)
        cls.model = Qwen3_5ForCausalLM(cls.config).eval()

    def test_roundtrip_error_is_bounded_by_half_a_scale(self):
        fp32 = HybridCache(self.config, 8, "cpu", torch.float32)
        int8 = HybridCache(self.config, 8, "cpu", torch.float32, quantize=True)
        slots = torch.tensor([0, 1, 2])
        keys = torch.randn(3, 1, 16) * 3
        values = torch.randn(3, 1, 16) * 2
        fp32.write(3, slots, keys, values)
        int8.write(3, slots, keys, values)
        actual_keys, actual_values = int8.read(3, slots)
        expected_keys, expected_values = fp32.read(3, slots)
        scale = keys.abs().amax(-1, keepdim=True) / 127
        self.assertLessEqual((actual_keys - expected_keys).abs().max(), scale.max() / 2 + 1e-6)
        self.assertLessEqual((actual_values - expected_values).abs().max(),
                             (values.abs().amax(-1, keepdim=True) / 127).max() / 2 + 1e-6)
        self.assertLess(int8.memory_bytes(), fp32.memory_bytes())
        self.assertGreater(int8.memory_bytes(), 0)

    def test_quantized_runner_uses_int8_storage_and_still_generates(self):
        prompt = (2, 3, 4, 5, 6, 7)
        fp32 = ModelRunner(self.model, 32)
        int8 = ModelRunner(self.model, 32, quantize_kv=True)
        self.assertTrue(int8.cache.quantized)
        self.assertEqual(int8.cache.keys.dtype, torch.int8)
        self.assertLess(int8.cache.memory_bytes(), fp32.cache.memory_bytes())
        outputs = []
        for runner in (fp32, int8):
            engine = Engine(runner, 32)
            engine.submit(prompt, 4)
            for _ in engine.run():
                pass
            outputs.append(list(engine._requests["req-0"].output_ids))
        self.assertEqual(len(outputs[0]), 4)
        self.assertEqual(len(outputs[1]), 4)
        self.assertGreater(fp32.cache.memory_bytes() / int8.cache.memory_bytes(), 3)

    def test_group_quantized_cache_roundtrip_and_runner(self):
        fp32 = HybridCache(self.config, 8, "cpu", torch.float32)
        group = GroupQuantizedCache(self.config, 8, "cpu", torch.float32, group_size=8)
        slots = torch.tensor([0, 1, 2])
        keys = torch.randn(3, 1, 16) * 3
        values = torch.randn(3, 1, 16) * 2
        fp32.write(3, slots, keys, values)
        group.write(3, slots, keys, values)
        actual_keys, actual_values = group.read(3, slots)
        expected_keys, expected_values = fp32.read(3, slots)
        self.assertLess((actual_keys - expected_keys).abs().max(),
                        (keys.abs().amax(-1, keepdim=True) / 127).max() * 0.51)
        self.assertLess((actual_values - expected_values).abs().max(),
                        (values.abs().amax(-1, keepdim=True) / 127).max() * 0.51)
        self.assertLess(group.memory_bytes(), fp32.memory_bytes())
        runner = ModelRunner(self.model, 32)
        runner.cache = GroupQuantizedCache(self.model.config, 32, runner.device, torch.float32, 8)
        engine = Engine(runner, 32)
        engine.submit((2, 3, 4, 5, 6), 3)
        for _ in engine.run():
            pass
        self.assertEqual(len(engine._requests["req-0"].output_ids), 3)
