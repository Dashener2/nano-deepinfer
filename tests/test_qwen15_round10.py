import unittest
import torch
from minideepinfer.models.qwen2_moe import ExpertParallelSparseMLP
from types import SimpleNamespace


def layer(policy='fixed', rank=0, replicated=True):
    from minideepinfer.models.qwen2_moe import Qwen2MoeConfig
    c = Qwen2MoeConfig.from_dict(dict(model_type='qwen2_moe', vocab_size=97, hidden_size=32,
        intermediate_size=48, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        num_experts=6, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=48,
        rope_theta=1000000., max_position_embeddings=64, tie_word_embeddings=False))
    mapping = {'0':{str(i):[i//3] for i in range(6)}}
    if replicated:
        mapping['0'].update({'0':[0,1], '4':[1,0]})
    return ExpertParallelSparseMLP(c, rank=rank, world_size=2, placement=mapping, layer_index=0, route_policy=policy)


class RouteTest(unittest.TestCase):
    def test_device_pack(self):
        for policy in ('fixed','static_local','round_robin'):
            for rank in [0,1]:
                for replicated in [True,False]:
                    a,b = [layer(policy,rank,replicated) for _ in range(2)]
                    for _ in range(2):
                        for seq in ([0,4,0,2,1,4,3,4], [], [4,0], [1,2], [3,5]):
                            ids = torch.tensor(seq,dtype=torch.long)
                            x = torch.randn(len(seq)//2,32)
                            old, meta, sends, _ = a.legacy_pack(x,ids)
                            new, packed, counts = b.device_pack(x,ids)
                            self.assertTrue(torch.equal(old,new) and torch.equal(meta,packed))
                            self.assertEqual(counts[:2].tolist(),sends)
                            for e,n in a.round_robin_state.items():
                                self.assertEqual(int(b.round_robin_state[e]),n%2)
                        a.round_robin_state.clear()
                        b.round_robin_state.clear()
