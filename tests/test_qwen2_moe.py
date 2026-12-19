"""CPU checks for the original Qwen1.5-MoE per-expert checkpoint format."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
if AVAILABLE:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    from minideepinfer import BatchEngine, Step
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.models.qwen2_moe import Qwen2MoeConfig, Qwen2MoeForCausalLM


@unittest.skipUnless(AVAILABLE, "install the model extra for numerical tests")
class Qwen2MoeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = dict(model_type="qwen2_moe", vocab_size=97, hidden_size=32, intermediate_size=48,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                        num_experts=6, num_experts_per_tok=4, moe_intermediate_size=16,
                        shared_expert_intermediate_size=48, norm_topk_prob=False,
                        rope_theta=1000000.0, max_position_embeddings=64, tie_word_embeddings=False)
        cls.config = Qwen2MoeConfig.from_dict(cls.data)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cls.model = Qwen2MoeForCausalLM(cls.config).eval()

    def test_official_index_on_meta_device(self):
        # SHA-256 over sorted, newline-separated weight_map keys from the
        # Qwen/Qwen1.5-MoE-A2.7B model.safetensors.index.json (no trailing LF).
        config = Qwen2MoeConfig.from_dict(self.data | dict(
            vocab_size=151936, hidden_size=2048, intermediate_size=5632,
            num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16,
            num_experts=60, moe_intermediate_size=1408, shared_expert_intermediate_size=5632,
            max_position_embeddings=8192))
        model = Qwen2MoeForCausalLM(config, device="meta", dtype=torch.bfloat16)
        params = dict(model.named_parameters())
        self.assertEqual(len(params), 4659)
        self.assertEqual(sum(p.numel() * p.element_size() for p in params.values()), 28_631_568_384)
        self.assertEqual(hashlib.sha256("\n".join(sorted(params)).encode()).hexdigest(),
                         "ad14a9de5b86b8dc34d2a52151bfdb4f739caa0c8f05b9bd7a90bc4209a604e4")

    def test_config_rejects_unsupported_layouts(self):
        for change in (dict(num_experts_per_tok=7), dict(decoder_sparse_step=2),
                       dict(mlp_only_layers=[1]), dict(model_type="qwen2")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Qwen2MoeConfig.from_dict(self.data | change)

    def test_full_softmax_and_shared_expert(self):
        block = self.model.model.layers[0].mlp
        with torch.inference_mode():
            x = torch.arange(96).reshape(3, 32).float() / 100
            scores = block.gate(x).softmax(-1)
            values, ids = scores.topk(4, dim=-1)
            actual_ids, actual_weights = block.route(x)
            torch.testing.assert_close(actual_ids, ids)
            torch.testing.assert_close(actual_weights, values)
            self.assertTrue((values.sum(-1) < 1).all())
            dense = torch.stack([expert(x) for expert in block.experts], dim=1)
            mask = torch.zeros_like(scores).scatter_(1, ids, values)
            expected = (dense * mask.unsqueeze(-1)).sum(1)
            expected += block.shared_expert(x) * block.shared_expert_gate(x).sigmoid()
            torch.testing.assert_close(block(x), expected)

    def test_sharded_prefill_decode_and_batch_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(self.data))
            items = list(self.model.state_dict().items())
            mapping = {}
            for i in range(2):
                filename = f"model-0000{i+1}-of-00002.safetensors"
                shard = dict(items[i::2])
                save_file(shard, root / filename, metadata={"format": "pt"})
                mapping.update(dict.fromkeys(shard, filename))
            size = sum(t.numel() * t.element_size() for _, t in items)
            index = {"metadata": {"total_size": size}, "weight_map": mapping}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            runner = ModelRunner.from_pretrained(root, "cpu", torch.float32, 32)
            reference, info = AutoModelForCausalLM.from_pretrained(
                root, local_files_only=True, attn_implementation="eager", output_loading_info=True)
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                self.assertFalse(info.get(key), key)
        with torch.inference_mode():
            def logits(prefix):
                return reference(torch.tensor([prefix]), use_cache=False).logits[0]

            prompt = (7, 2, 11)
            actual = runner.forward(Step("a", "prefill", prompt, (0, 1, 2), (5, 3, 6), (5, 3, 6)))
            torch.testing.assert_close(actual, logits(prompt), atol=3e-6, rtol=2e-5)
            actual = runner.forward(Step("a", "decode", (4,), (3,), (1,), (5, 3, 6, 1)))
            torch.testing.assert_close(actual[0], logits(prompt + (4,))[-1], atol=3e-6, rtol=2e-5)
            engine = BatchEngine(runner, cache_capacity=32, max_num_seqs=2,
                                 max_num_batched_tokens=3, chunked_prefill=True)
            requests = [engine.submit([2], 4), engine.submit([3, 5, 7, 9, 11], 3)]
            outputs = list(engine.run())
            self.assertTrue(any(step.token_id is None for step in outputs))
            self.assertEqual([len(r.output_ids) for r in requests], [4, 3])
            for request in requests:
                prefix = list(request.prompt_ids)
                for token in request.output_ids:
                    self.assertEqual(token, int(logits(prefix)[-1].argmax()))
                    prefix.append(token)
            self.assertEqual(engine.cache.free_count, 32)
