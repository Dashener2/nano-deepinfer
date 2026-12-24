import unittest
from types import SimpleNamespace
import torch
from minideepinfer.engine import Status
from minideepinfer.model_runner import PrefixState
from minideepinfer.pd_transport import Layout, Slabs, Ticket


class FakeCache:
    def __init__(self):
        self.dtype=torch.float32
        self.quantized=False
        self.group_size=None
        self.capacity=16
        self.full_layers={0:0}
        self.keys=torch.arange(16*2*4,dtype=torch.float32).reshape(1,16,2,4)
        self.values=self.keys+1000
        self.linear_states={}


class PDTransportTests(unittest.TestCase):
    def runner(self):
        c=FakeCache(); cfg=SimpleNamespace(layer_types=('full_attention','linear_attention'),
            num_key_value_heads=2,head_dim=4,linear_num_key_heads=1,
            linear_num_value_heads=1,linear_key_head_dim=4,linear_value_head_dim=4,
            linear_conv_kernel_dim=4)
        c.linear_states[('r',1)]=(torch.ones(12,3),torch.ones(1,4,4)*2)
        r=SimpleNamespace(cache=c,model=SimpleNamespace(config=cfg),device=torch.device('cpu'),
                          _prefixes={'r':PrefixState(tuple(range(8)),True)})
        return r

    def test_pack_restore_descriptor_and_reuse(self):
        source=self.runner(); target=self.runner()
        target.cache.keys.zero_();target.cache.values.zero_();target.cache.linear_states.clear();target._prefixes={}
        layout=Layout(source,8)
        buf=torch.empty(layout.size,dtype=torch.int8)
        layout.pack(source,'r',tuple(range(8)),buf)
        layout.restore(target,'r',tuple(range(8)),buf)
        self.assertTrue(torch.equal(target.cache.keys[:,:8],source.cache.keys[:,:8]))
        self.assertTrue(torch.equal(target.cache.values[:,:8],source.cache.values[:,:8]))
        self.assertTrue(torch.equal(target.cache.linear_states[('r',1)][0],source.cache.linear_states[('r',1)][0]))
        self.assertTrue(torch.equal(target.cache.linear_states[('r',1)][1],source.cache.linear_states[('r',1)][1]))
        with self.assertRaises(ValueError): layout.restore(target,'r',tuple(range(8)),buf)

    def test_slab_lifecycle_and_ticket(self):
        slabs=Slabs(torch.device('cpu'),1)
        ticket=Ticket('m','r',1,0,1,8,8,None,'fp32',None,64)
        buf=slabs.acquire(ticket)
        self.assertEqual(buf.numel(),64)
        with self.assertRaises(RuntimeError): slabs.acquire(ticket)
        slabs.release(ticket)
        self.assertEqual(len(slabs.live),0)
        with self.assertRaises(KeyError): slabs.release(ticket)
        reused=slabs.acquire(ticket)
        self.assertEqual(reused.data_ptr(),buf.data_ptr())
        slabs.release(ticket)

    def test_reverse_and_noncontiguous_slots(self):
        source=self.runner(); target=self.runner()
        layout=Layout(source,8)
        src_slots=tuple(range(7,-1,-1))
        dst_slots=tuple(range(15,7,-1))
        source._prefixes={'r':PrefixState(src_slots,True)}
        target.cache.keys.zero_();target.cache.values.zero_();target.cache.linear_states.clear();target._prefixes={}
        buf=torch.empty(layout.size,dtype=torch.int8)
        layout.pack(source,'r',src_slots,buf)
        layout.restore(target,'r',dst_slots,buf)
        expected_k=source.cache.keys[:,list(src_slots)]
        expected_v=source.cache.values[:,list(src_slots)]
        self.assertTrue(torch.equal(target.cache.keys[:,list(dst_slots)],expected_k))
        self.assertTrue(torch.equal(target.cache.values[:,list(dst_slots)],expected_v))
        target2=self.runner();target2.cache.keys.zero_();target2.cache.values.zero_()
        target2.cache.linear_states.clear();target2._prefixes={}
        sparse=(1,4,6,7,9,10,12,14)
        layout.restore(target2,'r',sparse,buf)
        self.assertTrue(torch.equal(target2.cache.keys[:,list(sparse)],expected_k))
        self.assertTrue(torch.equal(target2.cache.values[:,list(sparse)],expected_v))

    def test_scale_validation_combined_and_legacy(self):
        class QCache(FakeCache):
            def __init__(self):
                super().__init__()
                self.quantized=True; self.group_size=None
                self.keys=torch.randint(-127,127,(1,16,2,4),dtype=torch.int8)
                self.values=torch.randint(-127,127,(1,16,2,4),dtype=torch.int8)
                self.key_scales=torch.ones(1,16,2,dtype=torch.float32)
                self.value_scales=torch.ones(1,16,2,dtype=torch.float32)
        def runner(q):
            c=q; cfg=SimpleNamespace(layer_types=('full_attention','linear_attention'),
                num_key_value_heads=2,head_dim=4,linear_num_key_heads=1,
                linear_num_value_heads=1,linear_key_head_dim=4,linear_value_head_dim=4,
                linear_conv_kernel_dim=4)
            c.linear_states[('r',1)]=(torch.ones(12,3),torch.ones(1,4,4)*2)
            return SimpleNamespace(cache=c,model=SimpleNamespace(config=cfg),device=torch.device('cpu'),
                                   _prefixes={'r':PrefixState(tuple(range(8)),True)})
        source=runner(QCache()); target=runner(QCache())
        target.cache.keys.zero_();target.cache.values.zero_();target.cache.linear_states.clear();target._prefixes={}
        layout=Layout(source,8); buf=torch.empty(layout.size,dtype=torch.int8)
        layout.pack(source,'r',tuple(range(8)),buf)
        layout.restore(target,'r',tuple(range(8)),buf,scale_check='combined')
        src_slots=tuple(range(7,-1,-1)); dst_slots=tuple(range(15,7,-1))
        source._prefixes={'r':PrefixState(src_slots,True)}
        target._prefixes={}; target.cache.linear_states.clear(); target.cache.keys.zero_(); target.cache.values.zero_()
        layout.pack(source,'r',src_slots,buf)
        layout.restore(target,'r',dst_slots,buf,scale_check='combined')
        self.assertTrue(torch.equal(target.cache.keys[:,list(dst_slots)],source.cache.keys[:,list(src_slots)]))
        self.assertTrue(torch.equal(target.cache.key_scales[:,list(dst_slots)],source.cache.key_scales[:,list(src_slots)]))
        source.cache.key_scales.zero_(); source._prefixes={'r':PrefixState(tuple(range(8)),True)}
        layout.pack(source,'r',tuple(range(8)),buf)
        for mode in ('combined','legacy'):
            target._prefixes={};target.cache.linear_states.clear()
            with self.assertRaises(ValueError): layout.restore(target,'r',tuple(range(8)),buf,scale_check=mode)


if __name__=='__main__': unittest.main()
