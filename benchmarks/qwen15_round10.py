"""Round 10 calibration profiling and matched two-rank trials."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from benchmarks.qwen15_freeze import MODEL, ROOT, sha
from benchmarks.qwen15_pairs import measure, stats
from statistics import median
from benchmarks.qwen15_replicas import load, setup
from minideepinfer.models.qwen2_moe import Qwen2MoeEPForCausalLM
from minideepinfer.moe_collective import launch
from minideepinfer.moe_evidence import evidence

OUT = ROOT.parent.parent / 'round10'
DEVICES = ['npu:0', 'npu:1']


def calibration():
    ids = load('calibration')
    return {name: dict(ids=[ids[i][:64] for i in indices], output=2,
                       ranks=list(range(len(indices))), capacity=2048, budget=1024)
            for name, indices in [('mixed', [0,1]), ('empty', [0])]}


def provenance(cases):
    meta = evidence(DEVICES, 'models/qwen2_moe.py', 'moe_collective.py', 'models/qwen2.py',
                    'batch_engine.py', 'model_runner.py')
    paths = [MODEL/'config.json', MODEL/'model.safetensors.index.json',
             *Path('benchmarks').glob('qwen15*.py'), ROOT.parent/'moe044/placement.json']
    meta.update(inputs=cases, inputs_sha256=sha(json.dumps(cases, sort_keys=True).encode()),
                files={str(p):sha(p.read_bytes()) for p in paths})
    return meta


def save(task, name, data):
    root = OUT/task
    root.mkdir(parents=True, exist_ok=True)
    (root/f'{name}.json').write_text(json.dumps(data, ensure_ascii=False))


def modules(model):
    return [layer.mlp for layer in model.model.layers]


@contextmanager
def stages(model, mode, rows):
    # Keep diagnostic synchronization separate from the timed path.
    for i, mlp in enumerate(modules(model)):
        mlp.profile_stage = True
        mlp.profile_sync = mode == 'light'
        original = mlp._stage_end
        def finish(name, start, i=i, original=original, mlp=mlp):
            original(name, start)
            rows.append([mlp.ep_layer_calls, i, name, start, time.perf_counter_ns()-start])
        mlp._stage_end = finish
    try:
        yield
    finally:
        for mlp in modules(model):
            del mlp._stage_end
            mlp.profile_stage = mlp.profile_sync = False


def timeline(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    trace = json.loads(path.read_bytes())
    counts, durations, categories, samples = Counter(), Counter(), Counter(), {}
    for event in trace.get('traceEvents', []) if isinstance(trace, dict) else trace:
        if event.get('ph') != 'X':
            continue
        name, cat = event['name'], event.get('cat', '')
        key = f'{cat}/{name}'
        counts[key] += 1
        categories[cat] += 1
        durations[key] += float(event['dur'])
        samples.setdefault(key, [event['ts'],event['dur'],event['pid'],event['tid']])
    return dict(path=str(path), size=path.stat().st_size, sha256=digest, categories=categories,
                count=counts, us=durations, sample=samples)


def run_profile(model, rank, label):
    import torch_npu.profiler as profiler
    cases = calibration()
    result = {}
    for mode in ['warmup','off','light','timeline']:
        part = result[mode] = {}
        if mode == 'timeline':
            prof = profiler.profile(activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.NPU])
            prof.__enter__()
        for name, case in cases.items():
            rows = []
            if mode in ('light','timeline'):
                with stages(model,mode,rows):
                    trial = measure(model,rank,'ep',case,0)
            else:
                trial = measure(model,rank,'ep',case,0)
            hits = sum((m.hits for m in modules(model)), Counter())
            part[name] = dict(trial=trial, stages=rows, stage_ns=model.ep_stats()['stages_ns'],hits=hits)
        if mode == 'timeline':
            path = Path(f'/tmp/round10-{label}-rank{rank}.json')
            prof.__exit__(None,None,None)
            prof.export_chrome_trace(str(path))
            result['trace'] = timeline(path)
    return result


def switches(flags):
    if flags in ('base','baseline','original'):
        return ''
    if set(flags)-set('vsgc'):
        raise ValueError(f'unknown EP flags {flags}')
    return flags


def configure(model, flags, policy='fixed'):
    flags = switches(flags)
    # Paired trials can switch protocols without reloading weights.
    wire = int('c' in flags)
    token = torch.tensor([wire], dtype=torch.float32, device=next(model.parameters()).device)
    peers = [torch.empty_like(token) for _ in DEVICES]
    torch.distributed.all_gather(peers,token)
    if not torch.equal(peers[0],peers[1]):
        raise ValueError('EP protocol disagreement')
    for m in modules(model):
        m.wire = bool(wire)
        m.vector = 'v' in flags
        m.grouped = 's' in flags
        m.gmm = 'g' in flags
        m.route_policy = policy


def audit(model, rank):
    import copy
    out = {}
    for policy in ['fixed','static_local','round_robin']:
        configure(model,'',policy)
        case = calibration()['mixed']
        ref = measure(model,rank,'ep',case,0)
        configure(model,'v',policy)
        checks = Counter()
        for m in modules(model):
            oracle = copy.copy(m)
            oracle.round_robin_state = {}
            def compare(ids, owner, counts, order, oracle=oracle, m=m):
                raw = ids.tolist()
                expected = [oracle.destination(e) for e in raw]
                assert owner.tolist() == expected
                assert counts[:2].tolist() == [expected.count(i) for i in range(2)]
                assert order.tolist() == sorted(range(len(raw)),key=expected.__getitem__)
                for e,n in oracle.round_robin_state.items():
                    assert m.round_robin_state[e].item() == n%2
                checks['slots'] += len(raw)
                checks['layers'] += 1
            m.audit_dispatch = compare
        new = measure(model,rank,'ep',case,0)
        for m in modules(model):
            del m.audit_dispatch
        for key in ('outputs','calls','sends','receives'):
            assert new[key] == ref[key]
        out[policy] = dict(checks=checks, outputs=new['outputs'], sends=new['sends'])
    return out


def trials(model, rank, options, cases):
    output = []
    for name, case in cases.items():
        for pair in range(-2,5):
            order = options if pair%2 == 0 else options[::-1]
            row = dict(name=name,pair=pair,order=order,runs={})
            for flags in order:
                configure(model,flags)
                trial = measure(model,rank,'ep',case,0)
                trial['hits'] = sum((m.hits for m in modules(model)), Counter())
                row['runs'][flags] = trial
            output.append(row)
    return output


def summarize(result, cases):
    rows = []
    for a,b in zip(*(r['trials'] for r in result['ranks'])):
        assert a['order'] == b['order'] and a['name']==b['name'] and a['pair']==b['pair']
        runs = {}
        for flag in a['order']:
            ranks = [r['runs'][flag] for r in (a,b)]
            runs[flag] = stats(ranks,cases[a['name']],'fixed')
            runs[flag]['peak'] = [r['peak_allocated'] for r in ranks]
        for r in (a,b):
            x,y = r['runs'].values()
            assert x['outputs']==y['outputs'] and x['calls']==y['calls']
        rows.append(dict(name=a['name'],pair=a['pair'],runs=runs))
    result['summary'] = rows
    for name in cases:
        runs = [r['runs'] for r in rows if r['pair']>=0 and r['name']==name]
        x,y = runs[0]
        ratios = [r[y]['tok_s']/r[x]['tok_s'] for r in runs]
        print(name,x,y,median(ratios),min(ratios),max(ratios),sum(v>1 for v in ratios))


def worker(rank, device):
    setup(device)
    label = os.environ['R10_LABEL']
    if label.startswith('verify_'):
        from benchmarks.qwen15_replicas import worker as verify
        _,flags,policy = label.split('_',2)
        os.environ['REPLICA_POLICY'] = policy
        os.environ['QWEN15_EP_AUDIT_HITS'] = '1'
        for flag,key in [('v','VECTOR'),('s','SEGMENTS'),('g','GMM'),('c','WIRE')]:
            os.environ['QWEN15_EP_'+key] = str(int(flag in flags))
        return verify(rank,device)
    placement = json.loads((ROOT.parent/'moe044/placement.json').read_text())['placement'] if label=='audit' else None
    model, info = Qwen2MoeEPForCausalLM.from_pretrained_ep(MODEL, device, torch.bfloat16, rank,placement=placement)
    if label=='audit':
        return dict(info=info,audit=audit(model,rank))
    if '-' in label:
        return dict(info=info,trials=trials(model,rank,label.split('-'),workloads()))
    configure(model,label.removeprefix('final_'))
    return dict(info=info, profile=run_profile(model, rank, label))


def workloads():
    prompts = load('calibration')
    return {name:dict(ids=[prompts[i][:size] for i in (6,14,16,17)],ranks=[0,1,0,1],
                      output=steps,capacity=2048,budget=1024)
            for name,size,steps in [('prefill',160,2),('decode',16,24)]}


if __name__ == '__main__':
    task, label = sys.argv[1:]
    os.environ['R10_LABEL'] = label
    result = launch(DEVICES, experiment=worker, timeout=1200)
    cases = workloads() if '-' in label else calibration()
    result['meta'] = provenance(cases)
    save(task,label,result)
    if label.startswith('verify_'):
        from benchmarks.qwen15_replicas import check_weights
        a,b = result['ranks']
        if not label.endswith('_fixed'):
            check_weights(a['weights'],b['weights'])
            for rank in [a,b]:
                for case in rank['cases']:
                    assert any(case['hits'])
                    for layer in case['hits']:
                        for k,n in layer.items():
                            expert,dest = map(int,k.split('/'))
                            if label.endswith('static_local'):
                                assert dest == rank['rank']
                            else:
                                other = layer.get(f'{expert}/{1-dest}',0)
                                assert n-other in ((0,1) if dest==expert//30 else (0,-1))
        result['passed'] = all(c['passed'] for r in (a,b) for c in r['cases'])
        save(task,label,result)
        for r in (a,b):
            print(r['rank'], [(c['passed'], [x[:3] for x in c['mismatch'] if x][:1]) for c in r['cases']])
        sys.exit(int(not result['passed']))
    elif '-' in label:
        summarize(result,cases)
        save(task,label,result)
    elif label=='audit':
        print([r['audit'] for r in result['ranks']])
    else:
        for r in result['ranks']:
            print(r['rank'],r['profile']['light']['mixed']['stage_ns'],r['profile']['trace']['categories'])
