"""Resident PD session. Parent owns admission; each worker owns its NPU and slots."""
from __future__ import annotations

from datetime import timedelta
import multiprocessing as mp
import os
from pathlib import Path
import queue
import resource
import tempfile
import threading
import time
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
        self.default_stream = torch.npu.current_stream(device)
        self.decode_stream = torch.npu.Stream(device=device)
        self.restore_stream = torch.npu.Stream(device=device)
        self.decode_lock = threading.RLock()
        self.state_lock = threading.RLock()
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

    def _sync_decode(self):
        if getattr(self.runner.device, 'type', None) == 'npu':
            self.decode_stream.synchronize()
        else:
            self.runner.synchronize()

    def reference(self,rid,prompt,limit,slots):
        # Diagnostic only. Complete it before communication starts.
        ref = self.shadow
        first = prefill(ref,rid,prompt,slots,self.budget)
        self.default_stream.synchronize()
        self.refs[rid] = slots,first

    def reserve(self,rid,gen,source,prompt,limit,eos):
        with self.state_lock:
            if rid in self.active or rid in self.reserved:
                raise ValueError('duplicate reservation')
        layout = Layout(self.runner,len(prompt))
        ticket = layout.ticket(self.model_id,rid,gen,source,self.rank,limit,eos)
        slots = self.pool.reserve(rid,len(prompt)+limit-1)
        if self.validate:
            self.reference(rid,prompt,limit,tuple(self.capacity-1-s for s in slots))
        with self.state_lock:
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
        self.default_stream.synchronize()
        packed = clock()
        if direct:
            self.channel.post(ticket,buf,send=True,wait_current=True)
        self.pending[rid] = ticket
        return dict(ticket=ticket,first=first,packet=packet,begin=t,ready=ready,packed=packed,posted=clock())

    def produce_batch(self, items):
        prepared = []
        for rid, ticket, prompt in items:
            layout = Layout(self.runner, len(prompt))
            if layout.ticket(self.model_id, rid, ticket.generation, self.rank, ticket.target,
                             ticket.limit, ticket.eos) != ticket:
                raise ValueError('incompatible reservation')
            slots = self.pool.reserve(rid, ticket.length + ticket.limit - 1)
            prepared.append(dict(rid=rid, ticket=ticket, prompt=prompt, layout=layout,
                                 slots=slots, req=Request(rid, prompt, 2), begin=clock(),
                                 first=None, ready=None))
        pending = list(prepared)
        while pending:
            steps, active = [], []
            remaining = 1024
            for item in pending:
                pos = item['req'].num_cached_tokens
                chunk = min(self.budget, remaining, len(item['prompt']) - pos)
                if chunk <= 0:
                    continue
                step = plan_step(item['req'], item['slots'], pos, chunk)
                steps.append(step); active.append(item)
                remaining -= len(step.input_ids)
                if remaining <= 0:
                    break
            if not steps:
                break
            logits = self.runner.forward_batch(tuple(steps))
            for i, (step, item) in enumerate(zip(steps, active)):
                item['req'].num_cached_tokens += len(step.input_ids)
                if item['req'].num_cached_tokens >= len(item['prompt']):
                    item['first'] = int(logits[i][-1].argmax())
                    item['ready'] = clock()
            pending = [x for x in pending if x['req'].num_cached_tokens < len(x['prompt'])]
        results = []
        for item in prepared:
            rid = item['rid']; ticket = item['ticket']
            buf = self.channel.slabs.acquire(ticket)
            item['layout'].pack(self.runner, rid, item['slots'], buf,
                                bulk=self.backend == 'hccl_p2p')
            self.default_stream.synchronize()
            packed = clock()
            self.channel.post(ticket, buf, send=True, wait_current=True)
            self.pending[rid] = ticket
            results.append(dict(ticket=ticket, first=item['first'], packet=None,
                                begin=item['begin'], ready=item['ready'],
                                packed=packed, posted=clock()))
        return results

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

    def _finish_restore(self,ticket,first,slots,layout,t0,received,stats):
        rid = ticket.request
        self.restore_stream.synchronize()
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
        with self.state_lock:
            self.active[rid] = req,slots,ticket
            del self.reserved[rid]
        return dict(recv_start=t0,received=received,restored=restored,recv=stats,
                    state_checks=checked,slot_bounds=[slots[0],slots[ticket.length-1]])

    def receive(self,ticket,first,packet):
        rid = ticket.request
        with self.state_lock:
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
            with torch.npu.stream(self.restore_stream):
                import_state(self.runner,state,rid,slots,model_id=self.model_id,prompt_len=ticket.length,
                             max_new_tokens=ticket.limit,handoff_id=str(ticket.generation))
        else:
            if packet is not None:
                raise ValueError('unexpected host payload')
            buf = self.channel.slabs.acquire(ticket)
            self.channel.post(ticket,buf,send=False,wait_current=False)
            stats = self.channel.finish(ticket)
            received = clock()
            with torch.npu.stream(self.restore_stream):
                layout.restore(self.runner,rid,slots,buf,bulk=self.backend=='hccl_p2p')
        return self._finish_restore(ticket,first,slots,layout,t,received,stats)

    def receive_hccl_finish(self,ticket,first,buf,stats,t0,received):
        rid = ticket.request
        with self.state_lock:
            if rid not in self.reserved:
                raise RuntimeError('receive without reservation')
            expected,slots,layout = self.reserved[rid]
        if ticket!=expected or type(first)!=int or not 0<=first<self.model.config.vocab_size:
            raise ValueError('invalid transfer ticket/token')
        with torch.npu.stream(self.restore_stream):
            layout.restore(self.runner,rid,slots,buf,bulk=True)
        return self._finish_restore(ticket,first,slots,layout,t0,received,stats)

    def receive_hccl_fast_complete(self,ticket,first,slots,stats,t0,received,restored):
        rid = ticket.request
        with self.state_lock:
            expected, expected_slots, _ = self.reserved[rid]
            if ticket != expected or tuple(expected_slots) != tuple(slots):
                raise ValueError('reservation changed during receive')
            if type(first)!=int or not 0<=first<self.model.config.vocab_size:
                raise ValueError('invalid transfer ticket/token')
            req = Request(rid,(0,)*ticket.length,ticket.limit,ticket.eos,
                          output_ids=[first],num_cached_tokens=ticket.length)
            self.active[rid] = req,slots,ticket
            del self.reserved[rid]
        return dict(recv_start=t0,received=received,restored=restored,recv=stats,
                    state_checks=0,slot_bounds=[slots[0],slots[ticket.length-1]])

    def retire(self,rid):
        with self.decode_lock:
            with self.state_lock:
                entry = self.active.pop(rid,None)
            if entry is None:
                return None
            req,_,ticket = entry
            self._sync_decode()
            self.runner.release(rid)
            self.pool.release(rid)
            if self.validate:
                self.shadow.release(rid)
                del self.refs[rid]
            if self.backend!='host_staging':
                self.channel.release(ticket)
            return req.output_ids

    def step(self,out):
        with self.state_lock:
            active_items = tuple((r,s,t) for r,s,t in self.active.values()
                                 if len(r.output_ids) < r.max_new_tokens
                                 and r.num_cached_tokens < len(s))
        if not active_items:
            return
        plans = tuple(plan_step(r,s,r.num_cached_tokens,1,r.output_ids[-1]) for r,s,_ in active_items)
        rows = self.runner.forward_batch(plans)
        self._sync_decode()
        if self.validate:
            # Independent local prefill, identical active Decode shape. A token
            # may be used in the next step only after matching both argmaxes.
            refs = self.shadow.forward_batch(tuple(plan_step(r,self.refs[r.request_id][0],
                r.num_cached_tokens,1,r.output_ids[-1]) for r,_,_ in active_items))
        for i,(plan,y) in enumerate(zip(plans,rows)):
            rid = plan.request_id
            with self.state_lock:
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


def worker(rank,devices,np,model,capacity,budget,store,inbox,out,timeout,profile,
           prefill_batch=0, prefill_batch_wait=0.0):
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
        # Materialize all custom streams/events during startup, not first handoff.
        warm = torch.zeros(8, device=device, dtype=torch.int8)
        for stream in (ep.channel.stream, ep.restore_stream, ep.decode_stream):
            with torch.npu.stream(stream):
                warm.add_(1)
            stream.synchronize()
        out.put(('ready',rank,dict(pid=os.getpid(),model=ep.model_id,device=device)))
        prof = None
        ctrl_q = queue.Queue()
        rx_q = queue.Queue()
        ready_q = queue.Queue()
        stop_evt = threading.Event()
        backend_box = ['host_staging']

        def reader():
            while not stop_evt.is_set():
                try:
                    item = inbox.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item[0] == 'stop':
                    stop_evt.set()
                    ctrl_q.put(item)
                elif item[0] == 'receive' and backend_box[0] == 'hccl_p2p':
                    rx_q.put(item)
                else:
                    ctrl_q.put(item)

        def comm():
            while not stop_evt.is_set():
                try:
                    _, rid, args = rx_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    ticket, first, packet = args
                    if packet is not None:
                        raise ValueError('unexpected host payload')
                    t0 = clock()
                    buf = ep.channel.slabs.acquire(ticket)
                    ep.channel.post(ticket, buf, send=False, wait_current=False)
                    out.put(('transfer_started', rid, None))
                    stats = ep.channel.finish(ticket)
                    received = clock()
                    if not ep.validate:
                        with ep.state_lock:
                            if rid not in ep.reserved:
                                raise RuntimeError('receive without reservation')
                            expected, slots, layout = ep.reserved[rid]
                        if ticket != expected:
                            raise ValueError('reservation changed during receive')
                        with torch.npu.stream(ep.restore_stream):
                            layout.restore(ep.runner, rid, slots, buf, bulk=True)
                            restore_event = torch.npu.Event(enable_timing=True)
                            restore_event.record()
                        restore_event.synchronize()
                        restored = clock()
                        ready_q.put(('p2p_fast_ready', rid,
                                     (ticket, first, slots, stats, t0, received, restored)))
                    else:
                        ready_q.put(('p2p_ready', rid, (ticket, first, buf, stats, t0, received)))
                    ctrl_q.put(('wakeup', None, None))
                except Exception as error:
                    ready_q.put(('p2p_error', rid, f'{type(error).__name__}: {error}'))
                    ctrl_q.put(('wakeup', None, None))

        def decode_loop():
            while not stop_evt.is_set():
                with ep.state_lock:
                    active = bool(ep.active)
                if not active or ep.validate:
                    time.sleep(0.0005)
                    continue
                with ep.decode_lock:
                    if ep.active and not ep.validate:
                        with torch.npu.stream(ep.decode_stream):
                            ep.step(out)

        reader_thread = threading.Thread(target=reader, daemon=True)
        comm_thread = threading.Thread(target=comm, daemon=True)
        decode_thread = threading.Thread(target=decode_loop, daemon=True)
        reader_thread.start()
        comm_thread.start()
        decode_thread.start()
        deferred = []
        try:
            while True:
                try:
                    ready = ready_q.get_nowait()
                except queue.Empty:
                    ready = None
                if ready is not None:
                    kind, rid, data = ready
                    if kind == 'p2p_error':
                        raise RuntimeError(data)
                    if kind == 'p2p_fast_ready':
                        ticket, first, slots, stats, t0, received, restored = data
                        result = ep.receive_hccl_fast_complete(ticket, first, slots, stats,
                                                               t0, received, restored)
                    else:
                        ticket, first, buf, stats, t0, received = data
                        result = ep.receive_hccl_finish(ticket, first, buf, stats, t0, received)
                    out.put(('imported', rid, result))
                    if ticket.limit == 1 or first == ticket.eos:
                        ep.retire(rid)
                    continue
                if deferred:
                    cmd, rid, args = deferred.pop(0)
                else:
                    try:
                        cmd, rid, args = ctrl_q.get(timeout=0.0005 if ep.active else 0.05)
                    except queue.Empty:
                        if ep.active and ep.validate and not stop_evt.is_set():
                            with ep.decode_lock:
                                if ep.active:
                                    with torch.npu.stream(ep.decode_stream):
                                        ep.step(out)
                        continue
                if cmd == 'stop':
                    break
                if cmd == 'wakeup':
                    continue
                if cmd == 'reset':
                    fmt, backend, validate = args
                    with ep.decode_lock:
                        backend_box[0] = backend
                        ep.reset(fmt, backend, validate)
                    out.put(('reset', rank, None))
                elif cmd == 'reserve':
                    out.put(('reserved', rid, ep.reserve(rid, *args)))
                elif cmd == 'produce':
                    if prefill_batch > 1 and rank < np:
                        items = [(rid, *args)]
                        if prefill_batch_wait > 0:
                            time.sleep(prefill_batch_wait)
                        while len(items) < prefill_batch:
                            try:
                                c = ctrl_q.get_nowait()
                            except queue.Empty:
                                break
                            if c[0] == 'produce':
                                items.append((c[1], *c[2]))
                            else:
                                deferred.append(c); break
                        results = ep.produce_batch(items)
                        for (rrid, _, _), result in zip(items, results):
                            out.put(('packed', rrid, result))
                        del results
                    else:
                        result = ep.produce(*args)
                        out.put(('packed', rid, result))
                        del result
                elif cmd == 'receive':
                    result = ep.receive(*args)
                    out.put(('imported', rid, result))
                    if args[0].limit == 1 or args[1] == args[0].eos:
                        ep.retire(rid)
                elif cmd == 'ack':
                    out.put(('released', rid, ep.release_source(args)))
                elif cmd == 'cancel':
                    if rid in ep.active:
                        ep.retire(rid)
                    elif rid in ep.reserved:
                        with ep.state_lock:
                            expected, slots, _ = ep.reserved.pop(rid)
                        ep.pool.release(rid)
                    out.put(('cancelled', rid, None))
                elif cmd == 'snapshot':
                    if ep.refs or (ep.shadow and (ep.shadow._prefixes or ep.shadow.cache.linear_states)):
                        raise RuntimeError('reference state leak')
                    res = usage()
                    res.update(cpu_s=res['cpu_s'] - ep.initial['cpu_s'],
                               peak=torch.npu.max_memory_allocated(),
                               clean=ep.clean(),
                               slab_bytes=sum(map(len, ep.channel.slabs.free)))
                    out.put(('snapshot', rank, res))
                elif cmd == 'profile':
                    import torch_npu.profiler as api
                    if args:
                        prof = api.profile(activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
                                           record_shapes=True)
                        prof.__enter__()
                    else:
                        prof.__exit__(None, None, None)
                        prof.export_chrome_trace(f'{profile}-{rank}.json')
                    out.put(('profile', rank, None))
                elif cmd == 'fail':
                    raise RuntimeError('injected worker failure')
                else:
                    raise ValueError(cmd)
                del args
        finally:
            stop_evt.set()
            reader_thread.join(timeout=1)
            comm_thread.join(timeout=1)
            decode_thread.join(timeout=2)
        if not ep.clean():
            raise RuntimeError('abandoned state')
        dist.destroy_process_group()
    except BaseException:
        out.put(('error', rank, traceback.format_exc()))
        raise


class PDSession:
    """One coordinator; concurrent requests with FIFO reservations and bounded teardown.

    Once a send is posted, cancellation drains the matching receive before recycling
    either lease. Any transport failure poisons the session, never retries in place.
    """
    def __init__(self,model,devices,np=1,capacity=8192,budget=32,timeout=180,profile=None,
                 prefill_batch=0,prefill_batch_wait=0.0):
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
                   self.tmp.name+'/store',q,self.out,timeout,profile,prefill_batch,prefill_batch_wait),daemon=True)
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

    def _run(self,work,fmt='fp32',backend='host_staging',validate=False,cancel_after=None,
             cancel_stage=None, fault_stage=None, time_scale=1.0, idle_skip=False,
             observation_window_ms=None):
        if backend not in ('host_staging','hccl_rows','hccl_p2p'):
            raise ValueError('unknown PD transport')
        if time_scale <= 0:
            raise ValueError('time_scale must be positive')
        self.stage_events = []
        self.fault_stage = fault_stage
        self.fault_observed = None
        pending = sorted(work,key=lambda item:item['arrival_ms'])
        if not work or len({w['name'] for w in work})!=len(work):
            raise ValueError('empty or duplicate workload')
        samples = [(w['name'],validate_request(w['prompt_ids'],w['max_new_tokens'],w.get('eos_token_id'),
                    self.capacity),w['max_new_tokens']) for w in work]
        self.broadcast('reset',(fmt,backend,validate))
        router = PDDecodeRouter({i:self.capacity for i in range(self.np,len(self.ps))})
        rows, tickets, busy, done, released, cancelled = {},{}, {},set(),set(),set()
        real_start = clock()
        start = real_start
        idle_offset = 0
        real_deadline = real_start + int(self.timeout * 1e9)
        def vnow():
            return clock() + idle_offset
        def scheduled(item):
            return start + int(item['arrival_ms'] * time_scale * 1e6)
        time_keys = ('begin','ready','packed','posted','recv_start','received','restored')
        def vdata(data):
            return {k: (v + idle_offset if k in time_keys else v) for k, v in data.items()}
        while pending or len(done)!=len(work) or len(released)!=len(work) or cancelled:
            now = vnow()
            if clock() >= real_deadline:
                raise TimeoutError('PD service deadline')
            active_rows = any(rid not in done and rid not in cancelled for rid in rows)
            if idle_skip and pending and not busy and not active_rows:
                target = scheduled(pending[0])
                if target > now:
                    idle_offset += target - now
                    now = target
            for w in list(pending):
                arrival = scheduled(w)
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
                rows[rid] = dict(source=src,target=dst,arrival=arrival,submitted=vnow(),
                                 deliveries=[],tokens=[],generation=self.generation,
                                 max_new_tokens=limit,context_tokens=length,
                                 generated_tokens=limit,stage_events=[])
                self.queues[dst].put(('reserve',rid,(self.generation,src,w['prompt_ids'],limit,w.get('eos_token_id'))))
                pending.remove(w)
            if not pending and not busy:
                pass
            for rid,ms in (cancel_after or {}).items():
                if rid in rows and rid not in done and vnow()>=start+int(ms*1e6):
                    rows[rid]['cancel_requested']=True
            until = real_deadline
            if pending and scheduled(pending[0])>vnow():
                until = min(until, scheduled(pending[0]) - idle_offset)
            if cancel_after:
                until = min(until,clock()+2_000_000)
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
            elif event=='transfer_started':
                if rid in rows:
                    r['stage_events'].append(dict(stage='transfer_started', time=vnow()))
                    self.stage_events.append(dict(request=rid, stage='transfer_started', time=vnow()))
                    if cancel_stage == 'during_transfer':
                        r['cancel_requested'] = True
                        r['cancel_stage'] = 'during_transfer'
                    if fault_stage == 'during_transfer' and self.fault_observed is None:
                        self.fault_observed = 'during_transfer'
                        r['fault_stage'] = 'during_transfer'
                        self.queues[r['target']].put(('fail', rid, None))
                continue
            elif event=='packed':
                if data.pop('ticket')!=tickets[rid]:
                    raise ValueError('handoff mismatch')
                packet = data.pop('packet')
                r.update(vdata(data),size=tickets[rid].size,relay=vnow())
                r['stage_events'].append(dict(stage='source_packed', time=vnow()))
                self.stage_events.append(dict(request=rid, stage='source_packed', time=vnow()))
                if cancel_stage == 'after_pack_before_receive':
                    r['cancel_requested'] = True
                    r['cancel_stage'] = 'after_pack_before_receive'
                if fault_stage == 'after_source_pack' and self.fault_observed is None:
                    self.fault_observed = 'after_source_pack'
                    r['fault_stage'] = 'after_source_pack'
                    p.put(('fail', rid, None))
                d.put(('receive',rid,(tickets[rid],r['first'],packet)))
                del packet
            elif event=='imported':
                r.update(vdata(data),ack=vnow())
                r['stage_events'].append(dict(stage='target_restored', time=r['ack']))
                self.stage_events.append(dict(request=rid, stage='target_restored', time=r['ack']))
                if cancel_stage == 'after_restore_before_ack':
                    r['cancel_requested'] = True
                    r['cancel_stage'] = 'after_restore_before_ack'
                if fault_stage == 'after_target_restore' and self.fault_observed is None:
                    self.fault_observed = 'after_target_restore'
                    r['fault_stage'] = 'after_target_restore'
                    d.put(('fail', rid, None))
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
                r.update(send=data,released=vnow())
            elif event=='token':
                if rid in cancelled:
                    continue
                token,last,err,batch = data
                r['deliveries'].append(vnow())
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
        end = vnow()
        resources = self.broadcast('snapshot')
        if not all(s['clean'] for s in resources.values()):
            raise RuntimeError('PD state leak')
        return dict(backend=backend,fmt=fmt,requests=rows,start=start,end=end,resources=resources,
                    routes=router.trace,validate=validate,stage_events=self.stage_events,
                    fault_stage=self.fault_observed,time_scale=time_scale,idle_skip=idle_skip,
                    observation_elapsed_s=(end-start)/1e9,
                    real_elapsed_s=(clock()-real_start)/1e9,
                    idle_skipped_s=idle_offset/1e9,observation_window_ms=observation_window_ms)
