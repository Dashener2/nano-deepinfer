"""PD direct data plane. Only the fixed-size ticket travels via Python IPC."""
from dataclasses import dataclass
from math import prod
import threading
import time

import torch
import torch.distributed as dist

from .model_runner import PrefixState


@dataclass(frozen=True)
class Ticket:
    model: str
    request: str
    generation: int
    source: int
    target: int
    length: int
    limit: int
    eos: int | None
    fmt: str
    group_size: int | None
    size: int
    version: int = 1


class Layout:
    """Canonical storage order is independent of physical slot allocation."""

    def __init__(self, runner, length):
        cache, c = runner.cache, runner.model.config
        if cache.dtype != torch.float32 or not 0 < length <= cache.capacity:
            raise ValueError('invalid PD length or compute dtype')
        self.length = length
        self.group_size = getattr(cache, 'group_size', None)
        self.fmt = ('int8_group' if self.group_size else 'int8_head') if cache.quantized else 'fp32'
        self.linear = [i for i,t in enumerate(c.layer_types) if t == 'linear_attention']
        full = [i for i,t in enumerate(c.layer_types) if t == 'full_attention']
        if cache.full_layers != {layer:i for i,layer in enumerate(full)}:
            raise ValueError('unexpected layer mapping')
        self.fields = {}
        self.size = 0
        kd = c.linear_num_key_heads*c.linear_key_head_dim
        vd = c.linear_num_value_heads*c.linear_value_head_dim
        self.add('history',(len(self.linear),2*kd+vd,c.linear_conv_kernel_dim-1),torch.float32)
        self.add('state',(len(self.linear),c.linear_num_value_heads,c.linear_key_head_dim,
                          c.linear_value_head_dim),torch.float32)
        self.tables = ['keys','values']
        if cache.quantized:
            self.tables.extend(['key_scales','value_scales'])
        for name in self.tables:
            t = getattr(cache,name)
            self.add(name,(len(full),length,*t.shape[2:]),t.dtype)

    def add(self,name,shape,dtype):
        n = prod(shape)*dtype.itemsize
        self.fields[name] = (self.size,n,shape,dtype)
        self.size += n

    def views(self, buffer):
        if buffer.dtype!=torch.int8 or buffer.shape!=(self.size,) or not buffer.is_contiguous():
            raise ValueError('PD wire size or storage mismatch')
        return {key:buffer.narrow(0,offset,n).view(dtype).view(shape)
                for key,(offset,n,shape,dtype) in self.fields.items()}

    def ticket(self,model,request,generation,source,target,limit,eos=None):
        return Ticket(model,request,generation,source,target,self.length,limit,eos,
                      self.fmt,self.group_size,self.size)

    def _slots(self,runner,slots):
        ids = slots[:self.length]
        if len(set(ids))!=self.length or min(ids)<0 or max(ids)>=runner.cache.capacity:
            raise ValueError('invalid PD slots')
        return torch.tensor(ids,device=runner.device,dtype=torch.long)

    def _slot_range(self,slots):
        ids = tuple(slots[:self.length])
        if not ids:
            return None
        lo, hi = min(ids), max(ids)
        if hi - lo + 1 != self.length:
            return None
        if ids == tuple(range(lo, hi + 1)):
            return lo, hi + 1, False
        if ids == tuple(range(hi, lo - 1, -1)):
            return lo, hi + 1, True
        return None

    @torch.no_grad()
    def pack(self,runner,rid,slots,buffer,*,bulk=True,fast_path=True):
        cache = runner.cache
        index = self._slots(runner,slots)
        dest = self.views(buffer)
        if runner._prefixes.get(rid)!=PrefixState(tuple(slots[:self.length]),True):
            raise ValueError('incomplete or stale PD prefix')
        contiguous = self._slot_range(slots) if fast_path else None
        for name in self.tables:
            table = getattr(cache,name)
            if contiguous is not None and bulk:
                start, end, reverse = contiguous
                value = table[:, start:end]
                if reverse:
                    value = value.flip(1)
                dest[name].copy_(value)
            elif bulk:
                torch.index_select(table,1,index,out=dest[name])
            else:
                for i,src in enumerate(table):
                    dest[name][i].copy_(src.index_select(0,index))
        for j,name in enumerate(('history','state')):
            parts = [cache.linear_states[rid,i][j] for i in self.linear]
            if any(t.shape!=dest[name].shape[1:] or t.dtype!=torch.float32 or t.device!=buffer.device
                   for t in parts):
                raise ValueError('invalid recurrent layout')
            if bulk:
                torch.stack(parts,out=dest[name])
            else:
                for i,t in enumerate(parts):
                    dest[name][i].copy_(t)

    @torch.no_grad()
    def restore(self,runner,rid,slots,buffer,*,bulk=True,fast_path=True,scale_check='combined'):
        cache = runner.cache
        src = self.views(buffer)
        index = self._slots(runner,slots)
        if rid in runner._prefixes or any(key[0]==rid for key in cache.linear_states):
            raise ValueError('duplicate import')
        if cache.quantized:
            if scale_check == 'legacy':
                scales = [src[k] for k in ('key_scales','value_scales')]
                if not bool(torch.stack([(torch.isfinite(s) & (s>0)).all() for s in scales]).all()):
                    raise ValueError('invalid PD scales')
            else:
                ks, vs = src['key_scales'], src['value_scales']
                valid = (torch.isfinite(ks) & (ks > 0) &
                         torch.isfinite(vs) & (vs > 0))
                if not bool(valid.all()):
                    raise ValueError('invalid PD scales')
        contiguous = self._slot_range(slots) if fast_path else None
        for name in self.tables:
            table = getattr(cache,name)
            if contiguous is not None and bulk:
                start, end, reverse = contiguous
                if reverse:
                    if table.dtype == torch.int8:
                        table.index_copy_(1, index, src[name])
                    else:
                        table[:, start:end].copy_(src[name].flip(1))
                else:
                    table[:, start:end].copy_(src[name])
            elif bulk:
                table.index_copy_(1,index,src[name])
            else:
                for i,t in enumerate(table):
                    t.index_copy_(0,index,src[name][i])
        # Bulk aliases the receive lease until the runner releases this request.
        for i,layer in enumerate(self.linear):
            pair = src['history'][i],src['state'][i]
            cache.linear_states[rid,layer] = pair if bulk else tuple(t.clone() for t in pair)
        runner._prefixes[rid] = PrefixState(tuple(slots[:self.length]),True)


class Slabs:
    def __init__(self,device,limit):
        self.device,self.limit = device,limit
        self.free,self.live = [],{}

    def acquire(self,ticket):
        if ticket in self.live or len(self.live)>=self.limit:
            raise RuntimeError('duplicate or exhausted PD lease')
        buf = max(self.free,key=len) if self.free else None
        if buf is not None:
            self.free.pop(next(i for i,x in enumerate(self.free) if x is buf))
        if buf is None or len(buf)<ticket.size:
            buf = torch.empty(ticket.size,device=self.device,dtype=torch.int8)
        self.live[ticket] = buf
        return buf[:ticket.size]

    def release(self,ticket):
        self.free.append(self.live.pop(ticket))


class HCCLChannel:
    """One ordered stream per worker. Peer errors invalidate the entire session."""
    def __init__(self, device, limit):
        if torch.device(device).type!='npu' or dist.get_backend()!='hccl':
            raise RuntimeError('hccl_p2p requires NPU and HCCL')
        self.slabs = Slabs(device,limit)
        self.stream = torch.npu.Stream(device=device)
        self.pending = {}
        self.lock = threading.RLock()

    def post(self,ticket,buffer,*,send,wait_current=True):
        with self.lock:
            if ticket in self.pending or ticket not in self.slabs.live or buffer.data_ptr()!=self.slabs.live[ticket].data_ptr():
                raise RuntimeError('invalid transfer lease')
            if buffer.numel()!=ticket.size or buffer.dtype!=torch.int8 or dist.get_rank()!=(ticket.source if send else ticket.target):
                raise ValueError('invalid wire contract')
            a,b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            if wait_current:
                self.stream.wait_stream(torch.npu.current_stream())
            tag = ticket.source * 1000000 + ticket.generation
            with torch.npu.stream(self.stream):
                a.record()
                t = time.perf_counter_ns()
                work = (dist.isend(buffer,ticket.target,tag=tag) if send
                        else dist.irecv(buffer,ticket.source,tag=tag))
                launch = time.perf_counter_ns()-t
                self.pending[ticket] = work,a,b,launch

    def finish(self,ticket):
        with self.lock:
            work,a,b,launch = self.pending[ticket]
        t = time.perf_counter_ns()
        with torch.npu.stream(self.stream):
            work.wait()
            b.record()
        b.synchronize()
        with self.lock:
            self.pending.pop(ticket, None)
        return dict(launch_ns=launch,wait_ns=time.perf_counter_ns()-t,event_ms=a.elapsed_time(b))

    def release(self,ticket):
        with self.lock:
            if ticket in self.pending:
                raise RuntimeError('in-flight PD buffer')
            self.slabs.release(ticket)
