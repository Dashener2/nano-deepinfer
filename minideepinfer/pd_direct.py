"""Resident PD session. Parent owns admission; each worker owns its NPU and slots."""
from __future__ import annotations

from datetime import timedelta
import multiprocessing as mp
import os
from pathlib import Path
import queue
import resource
import tempfile
from time import perf_counter_ns as clock
import traceback

import torch
import torch.distributed as dist

from .engine import Request, validate_request
from .kv_cache import SlotPool
from .model_runner import ModelRunner
from .pd_codec import encode_state, decode_state
from .pd_state import model_identity, export_state, import_state
from .pd_transport import Layout, HCCLChannel
from .pd_router import PDDecodeRouter
from .planning import plan_step


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(rss_high_kib=r.ru_maxrss,cpu_s=r.ru_utime+r.ru_stime)


def prefill(runner, rid, prompt, slots, budget):
    request = Request(rid,prompt,2)
    while request.num_cached_tokens<len(prompt):
        step = plan_step(request,slots,request.num_cached_tokens,budget)
        logits = runner.forward_batch((step,))[0]
        request.num_cached_tokens += len(step.input_ids)
    return int(logits[-1].argmax())


class Endpoint:
    def __init__(self, rank, model, device, capacity, budget, model_id):
        self.rank,self.device,self.model = rank,device,model
        self.capacity,self.budget,self.model_id = capacity,budget,model_id
        self.channel = HCCLChannel(device,capacity)
        self.pool = SlotPool(capacity)
        self.active,self.reserved,self.pending = {},{},{}
        self.refs = {}

    def reset(self,fmt,backend,validate):
        if not self.clean():
            raise RuntimeError('live state at trial boundary')
        self.backend,self.validate = backend,validate
        self.runner = ModelRunner(self.model,self.capacity,kv_format=fmt)
        self.shadow = ModelRunner(self.model,self.capacity,kv_format=fmt) if validate else None
        self.fmt = fmt
        torch.npu.reset_peak_memory_stats()
        self.initial = usage()

    def clean(self):
        return (not self.active and not self.reserved and not self.pending and
                not self.channel.pending and not self.channel.slabs.live and
                self.pool.free_count==self.capacity and (not hasattr(self,'runner') or
                (not self.runner.cache.linear_states and not self.runner._prefixes)))

    def reference(self,rid,prompt,limit,slots):
        # Diagnostic only. Build an independent prefix in sequential slots at D.
        ref = self.shadow
        first = prefill(ref,rid,prompt,slots,self.budget)
        self.refs[rid] = slots,first

    def reserve(self,rid,gen,source,prompt,limit,eos):
        if rid in self.active or rid in self.reserved:
            raise ValueError('duplicate reservation')
        layout = Layout(self.runner,len(prompt))
        ticket = layout.ticket(self.model_id,rid,gen,source,self.rank,limit,eos)
        slots = self.pool.reserve(rid,len(prompt)+limit-1)[::-1]
        if self.validate:
            self.reference(rid,prompt,limit,tuple(self.capacity-1-s for s in slots))
        self.reserved[rid] = ticket,slots,layout
        return ticket

    def produce(self,ticket,prompt):
        rid = ticket.request
        layout = Layout(self.runner,len(prompt))
        if layout.ticket(self.model_id,rid,ticket.generation,self.rank,ticket.target,
                         ticket.limit,ticket.eos)!=ticket:
            raise ValueError('incompatible reservation')
        slots = self.pool.reserve(rid,ticket.length+ticket.limit-1)
        t = clock()
        first = prefill(self.runner,rid,prompt,slots,self.budget)
        ready = clock()
        packet = None
        direct = self.backend!='host_staging'
        if direct:
            buf = self.channel.slabs.acquire(ticket)
            layout.pack(self.runner,rid,slots,buf,bulk=self.backend=='hccl_p2p')
        else:
            state = export_state(self.runner,rid,slots,model_id=self.model_id,prompt_len=ticket.length,
                                 max_new_tokens=ticket.limit,eos_token_id=ticket.eos,
                                 first_token=first,handoff_id=str(ticket.generation))
            if state['nbytes']!=ticket.size:
                raise RuntimeError('payload accounting mismatch')
            packet = encode_state(state)
        self.runner.synchronize()
        packed = clock()
        if direct:
            self.channel.post(ticket,buf,send=True)
        self.pending[rid] = ticket
        return dict(ticket=ticket,first=first,packet=packet,begin=t,ready=ready,packed=packed,posted=clock())

    def release_source(self,ticket):
        rid = ticket.request
        if self.pending.get(rid)!=ticket:
            raise ValueError('stale ACK')
        stats = {}
        if self.backend!='host_staging':
            stats = self.channel.finish(ticket)
            self.channel.release(ticket)
        self.runner.release(rid)
        self.pool.release(rid)
        del self.pending[rid]
        return stats

    def receive(self,ticket,first,packet):
        rid = ticket.request
        expected,slots,layout = self.reserved[rid]
        if ticket!=expected or type(first)!=int or not 0<=first<self.model.config.vocab_size:
            raise ValueError('invalid transfer ticket/token')
        t = clock()
        stats = {}
        if self.backend=='host_staging':
            state = decode_state(packet)
            received = clock()
            if state['first_token']!=first or state['eos_token_id']!=ticket.eos:
                raise ValueError('wrong token metadata')
            import_state(self.runner,state,rid,slots,model_id=self.model_id,prompt_len=ticket.length,
                         max_new_tokens=ticket.limit,handoff_id=str(ticket.generation))
        else:
            if packet is not None:
                raise ValueError('unexpected host payload')
            buf = self.channel.slabs.acquire(ticket)
            self.channel.post(ticket,buf,send=False)
            stats = self.channel.finish(ticket)
            received = clock()
            layout.restore(self.runner,rid,slots,buf,bulk=self.backend=='hccl_p2p')
        self.runner.synchronize()
        restored = clock()
        checked = None
        if self.validate:
            ref = self.shadow.cache
            ref_slots,ref_first = self.refs[rid]
            other = torch.tensor(ref_slots[:ticket.length],device=self.device)
            idx = torch.tensor(slots[:ticket.length],device=self.device)
            checks = [torch.equal(getattr(self.runner.cache,k).index_select(1,idx),
                                  getattr(ref,k).index_select(1,other)) for k in layout.tables]
            checks += [torch.equal(a,b) for layer in layout.linear
                       for a,b in zip(ref.linear_states[rid,layer],self.runner.cache.linear_states[rid,layer])]
            checked = len(checks)
            if first!=ref_first or not all(checks):
                raise RuntimeError('restored state mismatch')
        req = Request(rid,(0,)*ticket.length,ticket.limit,ticket.eos,
                      output_ids=[first],num_cached_tokens=ticket.length)
        self.active[rid] = req,slots,ticket
        del self.reserved[rid]
        return dict(recv_start=t,received=received,restored=restored,recv=stats,
                    state_checks=checked,slot_bounds=[slots[0],slots[ticket.length-1]])

    def retire(self,rid):
        req,_,ticket = self.active.pop(rid)
        self.runner.synchronize()
        self.runner.release(rid)
        self.pool.release(rid)
        if self.validate:
            self.shadow.release(rid)
            del self.refs[rid]
        if self.backend!='host_staging':
            self.channel.release(ticket)
        return req.output_ids

    def step(self,out):
        plans = tuple(plan_step(r,s,r.num_cached_tokens,1,r.output_ids[-1]) for r,s,_ in self.active.values())
        rows = self.runner.forward_batch(plans)
        self.runner.synchronize()
        if self.validate:
            # Independent local prefill, identical active Decode shape. A token
            # may be used in the next step only after matching both argmaxes.
            refs = self.shadow.forward_batch(tuple(plan_step(r,self.refs[r.request_id][0],
                r.num_cached_tokens,1,r.output_ids[-1]) for r,_,_ in self.active.values()))
        for i,(plan,y) in enumerate(zip(plans,rows)):
            rid = plan.request_id
            req = self.active[rid][0]
            error = None
            if self.validate and len(req.output_ids)==1:
                ref = refs[i][-1]
                error = float((y[-1]-ref).abs().max())
                if not torch.allclose(y[-1],ref,atol=1e-4,rtol=2e-4):
                    raise RuntimeError(f'first logits mismatch {error}')
            token = int(y[-1].argmax())
            if self.validate and token!=int(refs[i][-1].argmax()):
                raise RuntimeError('reference output mismatch')
            req.num_cached_tokens += 1
            req.output_ids.append(token)
            done = token==req.eos_token_id or len(req.output_ids)==req.max_new_tokens
            if done:
                self.retire(rid)
            out.put(('token',rid,(token,done,error,len(rows))))


def worker(rank,devices,np,model,capacity,budget,store,inbox,out,timeout,profile):
    try:
        torch.set_num_threads(1)
        device = devices[rank]
        runner = ModelRunner.from_pretrained(model,device,torch.float32,1)
        dist.init_process_group('hccl',init_method=Path(store).as_uri(),world_size=len(devices),
                                rank=rank,timeout=timedelta(seconds=timeout))
        dist.barrier()
        # First P2P operation builds a lazy peer communicator synchronously.
        # Both peers must enter before either starts waiting on the control plane.
        ping = torch.zeros(1,device=device,dtype=torch.int8)
        for src in range(np):
            for dst in range(np,len(devices)):
                if rank==src:
                    dist.isend(ping,dst).wait()
                elif rank==dst:
                    dist.irecv(ping,src).wait()
                dist.barrier()
        torch.npu.synchronize()
        ep = Endpoint(rank,runner.model,device,capacity,budget,model_identity(model))
        out.put(('ready',rank,dict(pid=os.getpid(),model=ep.model_id,device=device)))
        prof = None
        while True:
            try:
                cmd,rid,args = inbox.get(block=not ep.active)
            except queue.Empty:
                ep.step(out)
                continue
            if cmd=='stop':
                break
            if cmd=='reset':
                fmt,backend,validate = args
                ep.reset(fmt,backend,validate)
                out.put(('reset',rank,None))
            elif cmd=='reserve':
                out.put(('reserved',rid,ep.reserve(rid,*args)))
            elif cmd=='produce':
                result = ep.produce(*args)
                out.put(('packed',rid,result))
                del result
            elif cmd=='receive':
                result = ep.receive(*args)
                out.put(('imported',rid,result))
                if args[0].limit==1 or args[1]==args[0].eos:
                    ep.retire(rid)
            elif cmd=='ack':
                out.put(('released',rid,ep.release_source(args)))
            elif cmd=='cancel':
                if rid in ep.active:
                    ep.retire(rid)
                out.put(('cancelled',rid,None))
            elif cmd=='snapshot':
                if ep.refs or (ep.shadow and (ep.shadow._prefixes or ep.shadow.cache.linear_states)):
                    raise RuntimeError('reference state leak')
                res = usage()
                res.update(cpu_s=res['cpu_s']-ep.initial['cpu_s'],peak=torch.npu.max_memory_allocated(),
                           clean=ep.clean(),slab_bytes=sum(map(len,ep.channel.slabs.free)))
                out.put(('snapshot',rank,res))
            elif cmd=='profile':
                import torch_npu.profiler as api
                if args:
                    prof = api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],record_shapes=True)
                    prof.__enter__()
                else:
                    prof.__exit__(None,None,None)
                    prof.export_chrome_trace(f'{profile}-{rank}.json')
                out.put(('profile',rank,None))
            elif cmd=='fail':
                raise RuntimeError('injected worker failure')
            else:
                raise ValueError(cmd)
            del args
        if not ep.clean():
            raise RuntimeError('abandoned state')
        dist.destroy_process_group()
    except BaseException:
        out.put(('error',rank,traceback.format_exc()))
        raise


class PDSession:
    """One coordinator; concurrent requests with FIFO reservations and bounded teardown.

    Once a send is posted, cancellation drains the matching receive before recycling
    either lease. Any transport failure poisons the session, never retries in place.
    """
    def __init__(self,model,devices,np=1,capacity=8192,budget=32,timeout=180,profile=None):
        if not 0<np<len(devices) or len(set(devices))!=len(devices) or budget<1:
            raise ValueError('invalid PD topology')
        self.np,self.capacity,self.timeout = np,capacity,timeout
        self.generation = 0
        self.model_id = model_identity(model)
        self.tmp = tempfile.TemporaryDirectory()
        ctx = mp.get_context('spawn')
        self.out = ctx.Queue()
        self.queues = [ctx.Queue() for _ in devices]
        self.ps = [ctx.Process(target=worker,args=(rank,devices,np,model,capacity,budget,
                   self.tmp.name+'/store',q,self.out,timeout,profile),daemon=True)
                   for rank,q in enumerate(self.queues)]
        try:
            for p in self.ps:
                p.start()
            self.ready = self.collect('ready')
            if any(v['model']!=self.model_id for v in self.ready.values()):
                raise ValueError('model disagreement')
        except BaseException:
            self.close(abort=True)
            raise

    def get(self,deadline):
        while clock()<deadline:
            try:
                msg = self.out.get(timeout=min(.1,max(0,(deadline-clock())/1e9)))
            except queue.Empty:
                if any(p.exitcode is not None for p in self.ps):
                    raise RuntimeError('PD worker exited')
                continue
            if msg[0]=='error':
                raise RuntimeError(msg[2])
            return msg
        raise TimeoutError('PD event deadline')

    def collect(self,kind):
        rows = {}
        deadline = clock()+int(self.timeout*1e9)
        while len(rows)<len(self.ps):
            event,rank,data = self.get(deadline)
            if event!=kind or rank in rows:
                raise RuntimeError(f'unexpected {event} during {kind}')
            rows[rank]=data
        return rows

    def broadcast(self,kind,args=None):
        for q in self.queues:
            q.put((kind,None,args))
        return self.collect(kind)

    def close(self,abort=False):
        if not abort:
            for q in self.queues:
                q.put(('stop',None,None))
        for p in self.ps:
            if p.pid:
                p.join(0 if abort else 10)
        for p in self.ps:
            if p.is_alive():
                p.terminate()
        for p in self.ps:
            if p.pid:
                p.join(2)
                if p.is_alive():
                    p.kill()
                    p.join(2)
        for q in self.queues+[self.out]:
            q.cancel_join_thread()
            q.close()
        self.tmp.cleanup()
        if not abort and any(p.exitcode!=0 for p in self.ps):
            raise RuntimeError('unclean PD shutdown')

    def run(self,*args,**kw):
        try:
            return self._run(*args,**kw)
        except BaseException:
            self.close(abort=True)
            raise

    def _run(self,work,fmt='fp32',backend='host_staging',validate=False,cancel_after=None):
        if backend not in ('host_staging','hccl_rows','hccl_p2p'):
            raise ValueError('unknown PD transport')
        pending = sorted(work,key=lambda item:item['arrival_ms'])
        if not work or len({w['name'] for w in work})!=len(work):
            raise ValueError('empty or duplicate workload')
        samples = [(w['name'],validate_request(w['prompt_ids'],w['max_new_tokens'],w.get('eos_token_id'),
                    self.capacity),w['max_new_tokens']) for w in work]
        self.broadcast('reset',(fmt,backend,validate))
        router = PDDecodeRouter({i:self.capacity for i in range(self.np,len(self.ps))})
        rows, tickets, busy, done, released, cancelled = {},{}, {},set(),set(),set()
        start = clock()
        deadline = start+int(self.timeout*1e9)
        while pending or len(done)!=len(work) or len(released)!=len(work) or cancelled:
            now = clock()
            if now>=deadline:
                raise TimeoutError('PD service deadline')
            for w in list(pending):
                arrival = start+int(w['arrival_ms']*1e6)
                if now<arrival:
                    break
                rid = w['name']
                length,limit = len(w['prompt_ids']),w['max_new_tokens']
                size = length+limit-1
                loads = [sum(n for p,n in busy.values() if p==i) for i in range(self.np)]
                if min(loads)+size>self.capacity or max(t.free_slots for t in router.workers.values())<size:
                    break
                src = loads.index(min(loads))
                dst = router.choose(rid,size)
                self.generation += 1
                busy[rid] = src,size
                rows[rid] = dict(source=src,target=dst,arrival=arrival,submitted=clock(),
                                 deliveries=[],tokens=[],generation=self.generation)
                self.queues[dst].put(('reserve',rid,(self.generation,src,w['prompt_ids'],limit,w.get('eos_token_id'))))
                pending.remove(w)
            for rid,ms in (cancel_after or {}).items():
                if rid in rows and rid not in done and now>=start+int(ms*1e6):
                    rows[rid]['cancel_requested']=True
            until = deadline
            if pending and start+int(pending[0]['arrival_ms']*1e6)>now:
                until = min(until,start+int(pending[0]['arrival_ms']*1e6))
            if cancel_after:
                until = min(until,now+2_000_000)
            try:
                event,rid,data = self.get(until)
            except TimeoutError:
                continue
            r = rows[rid]
            p,d = self.queues[r['source']],self.queues[r['target']]
            if event=='reserved':
                if (data.request,data.generation,data.model,data.source,data.target)!=(rid,r['generation'],self.model_id,r['source'],r['target']):
                    raise ValueError('reservation mismatch')
                tickets[rid]=data
                prompt = next(w['prompt_ids'] for w in work if w['name']==rid)
                p.put(('produce',rid,(data,prompt)))
            elif event=='packed':
                if data.pop('ticket')!=tickets[rid]:
                    raise ValueError('handoff mismatch')
                packet = data.pop('packet')
                r.update(data,size=tickets[rid].size,relay=clock())
                d.put(('receive',rid,(tickets[rid],r['first'],packet)))
                del packet
            elif event=='imported':
                r.update(data,ack=clock())
                p.put(('ack',rid,tickets[rid]))
                if r.get('cancel_requested'):
                    cancelled.add(rid)
                    d.put(('cancel',rid,None))
                else:
                    r['deliveries'].append(r['ack'])
                    r['tokens'].append(r['first'])
                    if tickets[rid].limit==1 or r['first']==tickets[rid].eos:
                        done.add(rid)
                        router.release(rid)
            elif event=='released':
                released.add(rid)
                busy.pop(rid)
                r.update(send=data,released=clock())
            elif event=='token':
                if rid in cancelled:
                    continue
                token,last,err,batch = data
                r['deliveries'].append(clock())
                r['tokens'].append(token)
                r['max_batch'] = max(batch,r.get('max_batch',0))
                if err is not None:
                    r['logit_error']=err
                if last:
                    done.add(rid)
                    router.release(rid)
                elif r.get('cancel_requested'):
                    cancelled.add(rid)
                    d.put(('cancel',rid,None))
            elif event=='cancelled':
                cancelled.remove(rid)
                r['cancelled']=True
                done.add(rid)
                router.release(rid)
            else:
                raise RuntimeError(event)
        end = clock()
        resources = self.broadcast('snapshot')
        if not all(s['clean'] for s in resources.values()):
            raise RuntimeError('PD state leak')
        return dict(backend=backend,fmt=fmt,requests=rows,start=start,end=end,resources=resources,
                    routes=router.trace,validate=validate)
