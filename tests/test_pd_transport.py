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


if __name__=='__main__': unittest.main()
