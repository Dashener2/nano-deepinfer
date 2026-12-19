"""Alternate fully resident single and EP runs on fixed global batches."""
from collections import Counter
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
from benchmarks.qwen15_freeze import ROOT, MODEL, sha
from benchmarks.qwen15_replay import setup
from benchmarks.qwen15_replicas import load, OUT as VALIDATION
from minideepinfer.batch_engine import BatchEngine
from minideepinfer.model_runner import ModelRunner
from minideepinfer.models.qwen2_moe import Qwen2MoeEPForCausalLM
from minideepinfer.moe_collective import launch

OUT = ROOT.parent / 'moe045'
CASES = {
    'single': ([(0,64)], 8),
    'uniform': ([(2,64),(12,64),(4,64),(13,64)], 8),
    'uneven': ([(24,32),(5,48),(15,80),(16,128)], 8),
    'prefill': ([(1,160),(3,160),(11,160),(16,128)], 2),
    'decode': ([(25,16),(26,16),(27,16),(28,16)], 24),
}


def manifest():
    prompts = load('holdout')
    cases = {name: dict(ids=[prompts[i][:n] for i,n in specs], output=steps,
                       ranks=[i%2 for i in range(len(specs))], budget=1024, capacity=2048)
            for name,(specs,steps) in CASES.items()}
    if os.getenv('PAIR_FORCED') == '1':
        raw = json.loads((OUT/'fixed.json').read_text())
        cases = {k:cases[k] for k in ('uniform','decode')}
        for row in raw['ranks'][0]['data']:
            if row['pair'] == 0 and row['name'] in cases:
                cases[row['name']]['prefix'] = row['single']['outputs']
    return cases


def measure(model, rank, mode, case, inactive):
    ep = mode == 'ep'
    if not ep and rank:
        return None
    divisor = 2 if ep else 1
    if ep:
        model.reset_ep_stats()
    else:
        for layer in model.model.layers:
            layer.mlp.benchmark_calls = Counter()
    torch.npu.reset_peak_memory_stats()
    capacity = case['capacity']//divisor
    runner = ModelRunner(model, capacity)
    engine = BatchEngine(runner, capacity, 4//divisor, case['budget']//divisor, False)
    requests = {i:engine.submit(ids, case['output'], None) for i,ids in enumerate(case['ids'])
                if not ep or case['ranks'][i] == rank}
    timestamps = []
    predictions = []
    if 'prefix' in case:
        generate = runner.run_batch
        def replay(plan):
            predictions.append(generate(plan))
            return tuple(case['prefix'][str(i)][len(predictions)-1] for i in requests)
        runner.run_batch = replay
    torch.npu.synchronize()
    if ep:
        dist.barrier()
        torch.npu.synchronize()
    start = time.perf_counter()
    for step in range(case['output']):
        if requests:
            outputs = engine.step()
        else:
            model.sync_empty()
        torch.npu.synchronize()
        timestamps.append((time.perf_counter()-start)*1000)
        if requests:
            assert len(outputs) == len(requests) and all(o.token_id is not None for o in outputs)
    end = time.perf_counter()
    assert engine.cache.free_count == capacity and not runner._prefixes
    raw = torch.npu.max_memory_allocated()
    calls = [layer.mlp.ep_calls if ep else layer.mlp.benchmark_calls for layer in model.model.layers]
    return dict(rank=rank, seconds=end-start, start=start, end=end, elapsed_ms=timestamps, predictions=predictions,
                outputs={i:list(r.output_ids) for i,r in requests.items()}, peak_allocated=raw,
                inactive_weight_bytes=inactive, estimated_active_peak=raw-inactive,
                calls=calls, sends=model.ep_stats()['sends'] if ep else [0,0],
                receives=model.ep_stats()['receives'] if ep else [0,0])


def worker(rank, device):
    setup(device)
    policy = os.environ['PAIR_POLICY']
    assert not any(os.getenv(k) for k in ('QWEN15_EP_PROFILE','QWEN15_EP_STAGE_TIMING','QWEN15_EP_ROUTE_ANALYSIS'))
    placement = None if policy == 'fixed' else json.loads((VALIDATION/'placement.json').read_text())['placement']
    ep, info = Qwen2MoeEPForCausalLM.from_pretrained_ep(MODEL, device, torch.bfloat16, rank,
                                                      placement=placement, route_policy=policy)
    single = None if rank else ModelRunner.from_pretrained(MODEL, device, torch.bfloat16, 2048).model
    single_bytes = 0 if rank else sum(p.numel()*p.element_size() for p in single.parameters())
    data = []
    for name,case in manifest().items():
        for pair in range(-2,5):
            order = ['single','ep'] if pair%2 == 0 else ['ep','single']
            row = dict(name=name, pair=pair, order=order)
            for mode in order:
                dist.barrier()
                if mode == 'ep':
                    row[mode] = measure(ep, rank, mode, case, single_bytes)
                else:
                    row[mode] = measure(single, rank, mode, case, info['weight_bytes'])
            data.append(row)
        print(policy, name, rank, flush=True)
    return dict(data=data, info=info)


def stats(rows, case, policy):
    times = [r['elapsed_ms'] for r in rows for _ in r['outputs']]
    ttft = [t[0] for t in times]
    itl = [b-a for t in times for a,b in zip(t,t[1:])]
    wall = max(r['seconds'] for r in rows)
    tokens = sum(len(seq) for r in rows for seq in r['outputs'].values())
    assert tokens == case['output'] * len(case['ids'])
    calls = sum(sum(layer.values()) for r in rows for layer in r['calls'])
    assert calls == sum(len(ids)+case['output']-1 for ids in case['ids']) * 96
    remote = sum(r['sends'][1-r['rank']] for r in rows)
    if len(rows) == 2:
        for i in range(2):
            assert rows[i]['sends'][1-i] == rows[1-i]['receives'][i]
    count_bytes = 2 * 4 * (2 + int(policy=='round_robin')) * 24 * case['output'] if len(rows)==2 else 0
    def percentile(x):
        return statistics.quantiles(x, n=100, method='inclusive')[94] if len(x)>1 else x[0]
    return dict(tokens=tokens, max_rank_seconds=wall, wall_span=max(r['end'] for r in rows)-min(r['start'] for r in rows),
                tok_s=tokens/wall, ttft_p50=statistics.median(ttft), ttft_p95=percentile(ttft),
                itl_p50=statistics.median(itl), itl_p95=percentile(itl), calls=calls,
                remote_calls=remote, payload_bytes=remote*4096*2, metadata_bytes=remote*16*2,
                count_bytes=count_bytes, effective_bytes=remote*8224+count_bytes)


def summarize(report, policy):
    summary = []
    for a,b in zip(*(r['data'] for r in report['ranks'])):
        case = report['manifest'][a['name']]
        assert a['pair'] == b['pair'] and a['name'] == b['name']
        single = a['single']
        ep = [a['ep'],b['ep']]
        actual = {k:v for r in ep for k,v in r['outputs'].items()}
        mismatch = {k:next(i+1 for i,(x,y) in enumerate(zip(v,actual[k])) if x!=y)
                    for k,v in single['outputs'].items() if actual[k]!=v}
        summary.append(dict(name=a['name'], pair=a['pair'], mismatch=mismatch,
                            single=stats([single],case,policy), ep=stats(ep,case,policy)))
    for name in report['manifest']:
        rows = [r for r in summary if r['name']==name and r['pair']>=0]
        assert len(rows)==5
        print(name,rows[0]['mismatch'],*[statistics.median(r[m]['tok_s'] for r in rows) for m in ['single','ep']])
    return summary


def shape_control():
    setup('npu:1')
    model = ModelRunner.from_pretrained(MODEL, 'npu:1', torch.bfloat16, 2048).model
    output = {}
    for name,case in manifest().items():
        output[name] = {}
        for rank in [0,1]:
            runner = ModelRunner(model, 1024)
            engine = BatchEngine(runner, 1024, 2, 512, False)
            requests = {str(i):engine.submit(ids,case['output'],None) for i,ids in enumerate(case['ids'])
                        if case['ranks'][i]==rank}
            list(engine.run())
            output[name].update({k:list(r.output_ids) for k,r in requests.items()})
    for policy in ['fixed','round_robin','static_local']:
        raw = json.loads((OUT/f'{policy}.json').read_text())
        for a,b in zip(*(r['data'] for r in raw['ranks'])):
            assert output[a['name']] == {**a['ep']['outputs'], **b['ep']['outputs']}
    (OUT/'shape-control.json').write_text(json.dumps(output))


if __name__ == '__main__':
    policy = os.environ['PAIR_POLICY'] = sys.argv[1]
    if policy == 'control':
        shape_control()
        sys.exit(0)
    forced = '--forced' in sys.argv
    os.environ['PAIR_FORCED'] = str(int(forced))
    assert json.loads((VALIDATION/f'{policy}.json').read_text())['passed']
    OUT.mkdir(exist_ok=True)
    report = launch(['npu:0','npu:1'], experiment=worker, timeout=1800)
    report.update(manifest=manifest(), profiler=False, source_sha256=sha(open(__file__,'rb').read()))
    path = OUT/(policy+('-forced' if forced else '')+'.json')
    path.write_text(json.dumps(report))
    report['summary'] = summarize(report,policy)
    path.write_text(json.dumps(report))
