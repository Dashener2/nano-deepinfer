import unittest
import torch
from minideepinfer.models.qwen2_moe import ExpertParallelSparseMLP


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
    def test_profile_switches(self):
        from benchmarks.qwen15_round10 import switches
        for label in ('original','baseline','base'):
            self.assertEqual(switches(label),'')
        self.assertEqual(switches('vsg'),'vsg')
        with self.assertRaises(ValueError):
            switches('optimized')

    def test_control_cannot_mutate_trial(self):
        from benchmarks.qwen15_final10 import freeze_counts
        from collections import Counter
        live = Counter({3:11})
        row = freeze_counts(dict(calls=[live]))
        live.update([3,5,3])
        self.assertEqual(row['calls'],[{3:11}])

    def test_balanced_pairs_and_forced_predictions(self):
        from benchmarks.qwen15_final10 import order_for, predictions, differences
        orders = [order_for('policies',p) for p in range(6)]
        self.assertEqual(len(set(orders)),6)
        self.assertEqual(sum(o.index('fixed')<o.index('round_robin') for o in orders),3)
        rows = [dict(outputs={'0':[1,2]},predictions=[[1],[3]]),dict(outputs={},predictions=[])]
        self.assertEqual(differences(predictions(rows),rows[0]['outputs']),{'0':2})

    def test_wire_roundtrip(self):
        from unittest.mock import patch
        from minideepinfer.moe_collective import exchange_rows
        for n in (0,1,7):
            values = torch.randn(n,32,dtype=torch.bfloat16)
            meta = torch.tensor([[1.,65535.,3.,59.]]).repeat(n,1)
            with patch('minideepinfer.moe_collective.exchange',side_effect=lambda x,*args:x.clone()):
                a,b = exchange_rows(meta,values,[n,0],[n,0],None)
                self.assertTrue(torch.equal(a,meta) and torch.equal(b,values))
                with self.assertRaises(ValueError):
                    exchange_rows(meta[:,:3],values,[],[],None)

    def test_grouped_matmul_guard(self):
        m = layer()
        self.assertTrue(m.gmm_eligible([1,2,3,4,5,6,7,64]))
        for sizes in ([], [1]*7, [1]*129, [0]*8, [256]+[1]*8):
            self.assertFalse(m.gmm_eligible(sizes))
        m.gmm = True
        x = torch.randn(4,32)
        self.assertTrue(torch.equal(m.run_groups([x],[m.experts['0']])[0],m.experts['0'](x)))
        self.assertEqual(m.hits['fallback_shape_or_device'],1)

    def test_scatter_and_padding(self):
        m = layer('round_robin')
        ids = torch.tensor([2,0,1,0,2,0,1])
        src = torch.tensor([0,0,0,0,1,1,1])
        x = torch.randn(7,32)
        sizes = {0:[4,3]}
        ref = m.legacy_experts(x,ids,src,sizes)
        m.ep_calls.clear()
        self.assertTrue(torch.equal(m.segments(x,ids,src,sizes),ref))
        self.assertEqual(m.hits['padding'],4)
        self.assertEqual(m.hits['groups'],6)
        self.assertEqual(m.segments(x[:0],ids[:0],src[:0],{}).shape,(0,32))
        with self.assertRaises(ValueError):
            m.segments(x,ids,src,{0:[1,3]})
        with self.assertRaises(ValueError):
            m.segments(x,ids+3,src,{})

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
