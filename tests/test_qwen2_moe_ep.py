"""Two-process CPU checks for the Qwen1.5-MoE expert-parallel path."""

from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = importlib.util.find_spec("torch") is not None
if AVAILABLE:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from safetensors.torch import save_file
    from minideepinfer.models.qwen2_moe import (
        Qwen2MoeConfig, Qwen2MoeEPForCausalLM, Qwen2MoeForCausalLM,
    )


def _worker(rank, root, store, output, counts):
    import torch
    import torch.distributed as dist
    from minideepinfer.models.qwen2_moe import Qwen2MoeEPForCausalLM

    # FileStore on Windows can lose non-ASCII characters in absolute paths.
    # Only this spawned worker changes directory. Checkpoints use absolute paths.
    import os
    os.chdir(root)
    dist.init_process_group("gloo", store=dist.FileStore(store.name, 2),
                            world_size=2, rank=rank)
    try:
        model, info = Qwen2MoeEPForCausalLM.from_pretrained_ep(
            root, "cpu", torch.float32, rank, 2, dist.group.WORLD,
        )
        count = counts[rank]
        start = sum(counts[:rank])
        global_x = torch.arange(1, 1 + sum(counts) * 32, dtype=torch.float32).reshape(sum(counts), 32)
        x = global_x[start:start + count].clone()
        with torch.inference_mode():
            result = model.model.layers[0].mlp(x)
            full = model.model.layers[0].mlp(torch.empty((0, 32), dtype=torch.float32))
        torch.save(dict(info=info, result=result, empty=full), Path(output) / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(AVAILABLE, "requires torch")
class ExpertParallelTests(unittest.TestCase):
    def test_replica_mapping_and_rotation(self):
        from minideepinfer.models.qwen2_moe import ExpertParallelSparseMLP
        with tempfile.TemporaryDirectory() as directory:
            config = self._checkpoint(Path(directory)).config
        primary = {str(i): [i//3] for i in range(6)}
        def layer(mapping, policy='round_robin'):
            return ExpertParallelSparseMLP(config, rank=1, world_size=2, layer_index=0,
                placement={'0': mapping}, route_policy=policy)
        for invalid in [[], [1,0], [0,0], [0,2], [0,False]]:
            with self.assertRaises(ValueError):
                layer({**primary, '0':invalid})
        with self.assertRaises(ValueError):
            layer({})
        mapping = {**primary, '0':[0,1], '2':[0,1]}
        a,b = layer(mapping), layer(mapping)
        self.assertEqual([a.destination(e) for e in [0,2,0,0,2]], [0,0,1,0,1])
        self.assertEqual(b.destination(0), 0)
        self.assertEqual(layer(mapping, 'fixed').destination(0), 0)
        self.assertEqual(layer(mapping, 'static_local').destination(0), 1)

    def test_replica_corruption(self):
        from benchmarks.qwen15_replicas import weights, check_weights
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._checkpoint(root)
            mapping = {'0': {str(i): [i//3] for i in range(6)}}
            mapping['0']['0'] = [0,1]
            a,b = [Qwen2MoeEPForCausalLM.from_pretrained_ep(root, 'cpu', torch.float32,
                    rank, placement=mapping)[0] for rank in [0,1]]
            check_weights(weights(a,mapping), weights(b,mapping))
            with torch.no_grad():
                b.model.layers[0].mlp.experts['0'].up_proj.weight[0,0] += 1
            with self.assertRaises(ValueError):
                check_weights(weights(a,mapping), weights(b,mapping))

    def test_return_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._checkpoint(root)
            model,_ = Qwen2MoeEPForCausalLM.from_pretrained_ep(root, 'cpu', torch.float32, 0, 1)
        for fault in ['duplicate', 'missing', 'expert', 'source']:
            calls = []
            def exchange(tensor, *args):
                calls.append(1)
                out = tensor.clone()
                if len(calls) == 3:
                    if fault == 'duplicate':
                        out[1] = out[0]
                    elif fault == 'missing':
                        return out[:-1]
                    else:
                        out[0, 3 if fault == 'expert' else 0] += 1
                return out
            with patch('minideepinfer.moe_collective.exchange', exchange), \
                 patch.object(dist, 'all_gather', lambda rows, x, **kw: rows[0].copy_(x)), \
                 self.assertRaisesRegex(ValueError, 'return'):
                model.model.layers[0].mlp(torch.randn(4,32))

    def _checkpoint(self, root):
        data = dict(
            model_type="qwen2_moe", vocab_size=97, hidden_size=32, intermediate_size=48,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
            num_experts=6, num_experts_per_tok=2, moe_intermediate_size=16,
            shared_expert_intermediate_size=48, norm_topk_prob=False,
            rope_theta=1000000.0, max_position_embeddings=64, tie_word_embeddings=False,
        )
        (root / "config.json").write_text(json.dumps(data))
        torch.manual_seed(17)
        config = Qwen2MoeConfig.from_dict(data)
        reference = Qwen2MoeForCausalLM(config).eval()
        items = list(reference.state_dict().items())
        mapping = {}
        for index in range(2):
            filename = f"model-0000{index + 1}-of-00002.safetensors"
            shard = dict(items[index::2])
            save_file(shard, root / filename, metadata={"format": "pt"})
            mapping.update(dict.fromkeys(shard, filename))
        size = sum(t.numel() * t.element_size() for _, t in items)
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": size}, "weight_map": mapping,
        }))
        return reference

    def _run(self, shapes):
        import time
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = self._checkpoint(root)
            for case, (a, b) in enumerate(shapes):
                store = root / f"store-{case}"
                output = root / f"out-{case}"
                output.mkdir()
                ctx = mp.spawn(
                    _worker, args=(root, store, output, (a, b)),
                    nprocs=2, join=False,
                )
                deadline = time.monotonic() + 30
                while not ctx.join(timeout=.1):
                    if time.monotonic() > deadline:
                        raise TimeoutError("EP worker timeout")
                x = torch.arange(1, 1 + (a + b) * 32, dtype=torch.float32).reshape(a + b, 32)
                for rank in range(2):
                    row = torch.load(output / f"{rank}.pt", weights_only=False)
                    self.assertEqual(row["info"]["local_expert_ids"], list(range(rank * 3, (rank + 1) * 3)))
                    self.assertEqual(sum(row["info"]["experts_per_layer"].values()), 3)
                    count = (a, b)[rank]
                    self.assertEqual(row["result"].shape, (count, 32))
                    self.assertEqual(row["empty"].shape, (0, 32))
                    part = x[:a] if rank == 0 else x[a:]
                    expected = reference.model.layers[0].mlp(part)
                    torch.testing.assert_close(row["result"], expected, atol=3e-6, rtol=2e-5)

    def test_nonuniform_and_empty_rank_shards(self):
        self._run([(5, 3), (4, 0), (0, 4)])


if __name__ == "__main__":
    unittest.main()
