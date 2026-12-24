"""Four independent colocated real model replicas sharing one open-loop stream."""
from __future__ import annotations
import multiprocessing as mp
import os
import queue
import resource
import time
from time import perf_counter_ns as clock
import traceback

import torch


def _usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(rss_high_kib=r.ru_maxrss, cpu_s=r.ru_utime + r.ru_stime)


def colocated_worker(rank, device, model, capacity, budget, max_num_seqs, inbox, out):
    try:
        torch.set_num_threads(1)
        from .model_runner import ModelRunner
        from .batch_engine import BatchEngine
        runner = ModelRunner.from_pretrained(model, device, torch.float32, capacity)
        original = runner.run_batch
        state = {'plans': (), 'start': 0, 'end': 0}
        def wrapped(plans):
            state['plans'] = tuple(plans)
            state['start'] = clock()
            tokens = original(plans)
            state['end'] = clock()
            return tokens
        runner.run_batch = wrapped

        def new_engine():
            return BatchEngine(runner, capacity, max_num_seqs, budget, True)

        engine = new_engine()
        # Warm kernels/streams and verify a clean start before announcing ready.
        engine.submit(tuple(range(2, 18)), 2)
        list(engine.run())
        if runner._prefixes or runner.cache.linear_states or engine.cache.free_count != capacity:
            raise RuntimeError('colocated warmup not clean')
        engine = new_engine()
        ext, records = {}, {}
        stats = dict(rounds=0, prefill_tokens=0, decode_tokens=0, max_decode_batch=0,
                     decode_batch_sum=0, decode_rounds=0, mixed_rounds=0, max_active=0,
                     forward_wall_s=0.0, idle_s=0.0)
        out.put(('ready', rank, dict(pid=os.getpid(), device=device,
                                     model=getattr(runner, 'model_id', None))))
        try:
            while True:
                cmds = []
                while True:
                    try:
                        cmds.append(inbox.get_nowait())
                    except queue.Empty:
                        break
                if not cmds and not (engine._waiting or engine._running):
                    try:
                        cmds.append(inbox.get(timeout=0.05))
                    except queue.Empty:
                        continue
                stop = False
                for cmd, rid, args in cmds:
                    if cmd == 'reset':
                        if not (engine.cache.free_count == capacity and not runner._prefixes
                                and not runner.cache.linear_states):
                            raise RuntimeError('colocated state leak at reset')
                        engine = new_engine()
                        ext, records = {}, {}
                        stats = dict(rounds=0, prefill_tokens=0, decode_tokens=0,
                                     max_decode_batch=0, decode_batch_sum=0, decode_rounds=0,
                                     mixed_rounds=0, max_active=0, forward_wall_s=0.0, idle_s=0.0)
                        out.put(('reset', rank, None))
                    elif cmd == 'submit':
                        prompt, max_new = args
                        req = engine.submit(tuple(prompt), max_new)
                        ext[req.request_id] = rid
                        records[rid] = dict(enqueue_ns=clock(), first_execute_ns=None,
                                            prompt_tokens=len(prompt), max_new_tokens=max_new)
                    elif cmd == 'end':
                        clean = (engine.cache.free_count == capacity and not runner._prefixes
                                 and not runner.cache.linear_states)
                        out.put(('ended', rank, dict(clean=clean, stats=stats, records=records,
                                                     peak=torch.npu.max_memory_allocated(),
                                                     usage=_usage())))
                    elif cmd == 'stop':
                        stop = True
                        out.put(('stopped', rank, None))
                    else:
                        raise ValueError(cmd)
                if stop:
                    break
                if engine._waiting or engine._running:
                    state['plans'] = ()
                    t0 = clock()
                    outputs = engine.step()
                    t1 = clock()
                    plans = state['plans']
                    stats['rounds'] += 1
                    stats['forward_wall_s'] += (state['end'] - state['start']) / 1e9 if state['start'] else (t1 - t0) / 1e9
                    pre = sum(len(p.input_ids) for p in plans if p.phase == 'prefill')
                    dec = sum(len(p.input_ids) for p in plans if p.phase == 'decode')
                    stats['prefill_tokens'] += pre
                    stats['decode_tokens'] += dec
                    if pre and dec:
                        stats['mixed_rounds'] += 1
                    if dec:
                        stats['decode_rounds'] += 1
                        stats['decode_batch_sum'] += dec
                        stats['max_decode_batch'] = max(stats['max_decode_batch'], dec)
                    stats['max_active'] = max(stats['max_active'], len(engine._running))
                    for p in plans:
                        rid = ext.get(p.request_id)
                        if rid is not None and records[rid]['first_execute_ns'] is None:
                            records[rid]['first_execute_ns'] = t0
                    events = []
                    for o in outputs:
                        rid = ext.get(o.request_id)
                        if rid is None:
                            continue
                        if o.token_id is not None:
                            events.append((rid, int(o.token_id), o.finish_reason is not None, t1))
                    if events:
                        out.put(('tokens', rank, events))
        finally:
            pass
    except BaseException:
        out.put(('error', rank, traceback.format_exc()))
        raise


class ColocatedCluster:
    """One central open-loop router and four independent resident replicas."""
    def __init__(self, model, devices, capacity=8192, budget=256, max_num_seqs=4, timeout=600):
        if len(devices) != 4 or len(set(devices)) != 4:
            raise ValueError('colocated cluster requires four devices')
        self.model = model; self.devices = list(devices)
        self.capacity = capacity; self.budget = budget
        self.max_num_seqs = max_num_seqs; self.timeout = timeout
        ctx = mp.get_context('spawn')
        self.out = ctx.Queue()
        self.inboxes = [ctx.Queue() for _ in devices]
        self.ps = [ctx.Process(target=colocated_worker,
                               args=(i, devices[i], model, capacity, budget, max_num_seqs,
                                     self.inboxes[i], self.out), daemon=True)
                   for i in range(4)]
        try:
            for p in self.ps:
                p.start()
            self.ready = {}
            deadline = clock() + int(timeout * 1e9)
            while len(self.ready) < 4:
                event, rank, data = self._recv(deadline)
                if event != 'ready' or rank in self.ready:
                    raise RuntimeError(f'unexpected startup event {event}')
                self.ready[rank] = data
        except BaseException:
            self.close(abort=True); raise

    def _recv(self, deadline):
        while clock() < deadline:
            try:
                msg = self.out.get(timeout=0.05)
            except queue.Empty:
                if any(p.exitcode is not None for p in self.ps):
                    raise RuntimeError('colocated worker exited')
                continue
            if msg[0] == 'error':
                raise RuntimeError(msg[2])
            return msg
        raise TimeoutError('colocated event deadline')

    def _collect(self, kind):
        rows = {}; deadline = clock() + int(self.timeout * 1e9)
        while len(rows) < 4:
            event, rank, data = self._recv(deadline)
            if event != kind or rank in rows:
                raise RuntimeError(f'unexpected {event} while collecting {kind}')
            rows[rank] = data
        return rows

    def run(self, work, fmt='fp32', time_scale=1.0, idle_skip=True, timeout=None):
        if fmt != 'fp32':
            raise ValueError('colocated benchmark uses fp32')
        if time_scale <= 0:
            raise ValueError('time_scale must be positive')
        timeout = timeout or self.timeout
        for inbox in self.inboxes:
            inbox.put(('reset', None, None))
        self._collect('reset')
        pending = sorted(work, key=lambda w: w['arrival_ms'])
        if not pending or len({w['name'] for w in pending}) != len(pending):
            raise ValueError('empty or duplicate workload')
        real_start = clock(); start = real_start; idle_offset = 0
        real_deadline = real_start + int(timeout * 1e9)
        def vnow():
            return clock() + idle_offset
        def scheduled(w):
            return start + int(w['arrival_ms'] * time_scale * 1e6)
        rows = {}; inflight = {i: 0 for i in range(4)}; completed = 0
        rr = 0
        while pending or completed < len(work):
            if clock() >= real_deadline:
                raise TimeoutError('colocated deadline')
            # drain all available worker events first
            progressed = False
            while True:
                try:
                    event, rank, data = self.out.get_nowait()
                except queue.Empty:
                    break
                progressed = True
                if event == 'tokens':
                    for rid, token, last, ts_real in data:
                        r = rows[rid]
                        r['deliveries'].append(ts_real + idle_offset)
                        r['tokens'].append(token)
                        if last:
                            r['finish'] = 'length'; completed += 1; inflight[rank] -= 1
                else:
                    raise RuntimeError(f'unexpected event {event}')
            now = vnow()
            if idle_skip and pending and sum(inflight.values()) == 0:
                target = scheduled(pending[0])
                if target > now:
                    idle_offset += target - now
                    now = target
            # dispatch all due arrivals
            while pending:
                arrival = scheduled(pending[0])
                if arrival > now:
                    break
                w = pending.pop(0)
                # route to least loaded replica; deterministic round-robin tie break
                choices = sorted(inflight, key=lambda x: (inflight[x], (x - rr) % 4))
                rank = choices[0]
                rid = w['name']
                rows[rid] = dict(replica=rank, arrival=arrival, dispatched=vnow(),
                                 deliveries=[], tokens=[], offset_ns=idle_offset,
                                 prompt_tokens=len(w['prompt_ids']),
                                 max_new_tokens=w['max_new_tokens'],
                                 generated_tokens=w.get('generated_tokens', w['max_new_tokens']))
                inflight[rank] += 1
                self.inboxes[rank].put(('submit', rid, (w['prompt_ids'], w['max_new_tokens'])))
                rr += 1
            if not pending and completed == len(work):
                break
            if not progressed:
                wait = 0.0005
                if pending:
                    next_real = scheduled(pending[0]) - idle_offset - clock()
                    if next_real > 0:
                        wait = min(wait, next_real / 1e9)
                elif sum(inflight.values()) == 0:
                    raise RuntimeError('no inflight and no pending')
                time.sleep(max(0.0001, wait))
        for inbox in self.inboxes:
            inbox.put(('end', None, None))
        ended = self._collect('ended')
        end = vnow()
        clean = all(ended[i]['clean'] for i in range(4))
        if not clean:
            raise RuntimeError('colocated state leak')
        # merge worker-side enqueue/first-execute and per-replica stats
        for rank, data in ended.items():
            for rid, rec in data['records'].items():
                if rid in rows:
                    off = rows[rid]['offset_ns']
                    rows[rid]['enqueue'] = rec['enqueue_ns'] + off
                    rows[rid]['first_execute'] = (rec['first_execute_ns'] + off
                                                   if rec['first_execute_ns'] is not None else None)
        resources = {str(rank): dict(clean=ended[rank]['clean'], peak=ended[rank]['peak'],
                                     **ended[rank]['usage']) for rank in range(4)}
        return dict(backend='colocated_batch_engine', fmt=fmt, requests=rows,
                    start=start, end=end, resources=resources,
                    routes=[dict(request=rid, replica=r['replica']) for rid, r in rows.items()],
                    validate=False, time_scale=time_scale, idle_skip=idle_skip,
                    observation_elapsed_s=(end - start) / 1e9,
                    real_elapsed_s=(clock() - real_start) / 1e9,
                    idle_skipped_s=idle_offset / 1e9,
                    worker_stats={str(rank): ended[rank]['stats'] for rank in range(4)},
                    config=dict(capacity=self.capacity, budget=self.budget,
                                max_num_seqs=self.max_num_seqs, chunked_prefill=True))

    def close(self, abort=False):
        if not abort:
            for inbox in self.inboxes:
                inbox.put(('stop', None, None))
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
                    p.kill(); p.join(2)
        for q in self.inboxes + [self.out]:
            q.cancel_join_thread(); q.close()
