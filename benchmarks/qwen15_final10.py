"""Frozen round10 tests. Keep all round09 records read-only."""
from collections import Counter
import itertools
import gc
import json
import os
import sys
from statistics import median

import torch
import torch.distributed as dist
from benchmarks.qwen15_pairs import manifest, measure, stats, ModelRunner, BatchEngine
from benchmarks.qwen15_round10 import (DEVICES, MODEL, ROOT, Qwen2MoeEPForCausalLM,
    configure, launch, modules, provenance, save, setup)

OPTIONS = {'overall':['base','fixed'], 'policies':['fixed','round_robin','static_local'],
           'reference':['single','fixed']}


def cases():
    os.environ.pop('PAIR_FORCED',None)
    cases = manifest()
    frozen = json.loads((ROOT.parent/'moe045/fixed-forced.json').read_text())['manifest']
    for name,value in frozen.items():
        assert cases[name]['ids']==value['ids']
        cases[name+'_forced'] = value
    if os.getenv('R10_REPLAY_ONLY') == '1':
        return {k:v for k,v in cases.items() if 'prefix' in v}
    return cases


def order_for(mode,pair):
    options = OPTIONS[mode]
    if mode=='policies':
        return list(itertools.permutations(options))[pair%6]
    return options if pair%2==0 else options[::-1]


def freeze_counts(trial):
    # The next untimed split control reuses the same model and its Counters.
    if trial is not None:
        trial['calls'] = [dict(layer) for layer in trial['calls']]
    return trial


def split_control(single, case):
    out = {}
    for source in [0,1]:
        runner = ModelRunner(single,1024)
        engine = BatchEngine(runner,1024,2,512,False)
        requests = {i:engine.submit(p,case['output'],None) for i,p in enumerate(case['ids'])
                    if case['ranks'][i]==source}
        list(engine.run())
        out.update({k:list(r.output_ids) for k,r in requests.items()})
        assert engine.cache.free_count==1024 and not runner._prefixes
    return out


def worker(rank,device):
    setup(device)
    mode = os.environ['FINAL10']
    assert not any(os.getenv('QWEN15_EP_'+k) for k in ('PROFILE','STAGE_TIMING','ROUTE_ANALYSIS','COMPACT_METADATA'))
    mapping = None
    if mode=='policies':
        mapping = json.loads((ROOT.parent/'moe044/placement.json').read_text())['placement']
    ep,info = Qwen2MoeEPForCausalLM.from_pretrained_ep(MODEL,device,torch.bfloat16,rank,placement=mapping)
    single = None
    if mode=='reference' and rank==0:
        single = ModelRunner.from_pretrained(MODEL,device,torch.bfloat16,2048).model
    weight = sum(p.numel()*p.element_size() for p in single.parameters()) if single else 0
    rows,control = [],{}
    for name,case in cases().items():
        if single and 'prefix' not in case:
            control[name] = split_control(single,case)
        for pair in range(-2,6 if mode=='policies' else 5):
            order = order_for(mode,pair)
            runs = {}
            for label in order:
                # The round09 teacher-forcing closure holds a bound method on
                # the runner. Reclaim its KV cache before resetting peak stats.
                if 'prefix' in case:
                    gc.collect()
                dist.barrier()
                if label=='single':
                    runs[label] = freeze_counts(measure(single,rank,'single',case,info['weight_bytes']))
                else:
                    configure(ep,'' if label=='base' else 'vsg','fixed' if label=='base' else label)
                    trial = measure(ep,rank,'ep',case,weight)
                    trial['hits'] = sum((m.hits for m in modules(ep)),Counter())
                    runs[label] = trial
            rows.append(dict(name=name,pair=pair,order=order,runs=runs))
        if rank==0:
            print(mode,name,flush=True)
    return dict(info=info, single_weight=weight, rows=rows, control=control)


def predictions(rows):
    values = {}
    for row in rows:
        if row['predictions']:
            for i,k in enumerate(row['outputs']):
                values[k] = [step[i] for step in row['predictions']]
        else:
            values.update(row['outputs'])
    return values


def differences(a,b):
    assert a.keys()==b.keys() and all(len(a[k])==len(b[k]) for k in a)
    return {k:next(i+1 for i,(x,y) in enumerate(zip(v,b[k])) if x!=y) for k,v in a.items() if v!=b[k]}


def summary(report,mode):
    a,b = report['ranks']
    pairs = []
    valid = True
    for x,y in zip(a['rows'],b['rows'],strict=True):
        name = x['name']
        case = report['meta']['inputs'][name]
        assert (name,x['pair'],x['order'])==(y['name'],y['pair'],y['order'])
        metrics,outputs,actual = {},{},{}
        for label in OPTIONS[mode]:
            ranks = [r['runs'][label] for r in (x,y) if r['runs'][label] is not None]
            metrics[label] = stats(ranks,case,label)
            calls = [sum(sum(l.values()) for l in r['calls']) for r in ranks]
            metrics[label].update(peak=[r['peak_allocated'] for r in ranks],
                active=[r['estimated_active_peak'] for r in ranks],busiest=max(calls),
                slowest=max(ranks,key=lambda r:r['seconds'])['rank'])
            outputs[label] = {k:v for r in ranks for k,v in r['outputs'].items()}
            actual[label] = predictions(ranks)
            if label not in ('base','single'):
                assert all(r['hits']['vector']==case['output']*24 and r['hits']['segments']==case['output']*24 for r in ranks)
        for first,second in itertools.combinations(OPTIONS[mode],2):
            diff = differences(actual[first],actual[second])
            delivered = differences(outputs[first],outputs[second])
            same_shape = differences(a['control'][name],outputs[second]) if mode=='reference' and name in a['control'] else None
            if same_shape or (mode!='reference' and (diff or delivered)):
                valid = False
            pairs.append(dict(name=name,pair=x['pair'],a=first,b=second,ratio=metrics[second]['tok_s']/metrics[first]['tok_s'],
                prediction_diff=diff,output_diff=delivered,control_diff=same_shape,metrics=metrics))
    for name in report['meta']['inputs']:
        for first,second in itertools.combinations(OPTIONS[mode],2):
            rows = [r for r in pairs if r['name']==name and r['pair']>=0 and r['a']==first and r['b']==second]
            ratios = [r['ratio'] for r in rows]
            assert len(rows)==(6 if mode=='policies' else 5)
            print(name,first,second,round(median(ratios),3),sum(v>1 for v in ratios),rows[0]['prediction_diff'])
    report.update(pairs=pairs,ep_consistent=valid)


if __name__=='__main__':
    mode = os.environ['FINAL10'] = sys.argv[1]
    os.environ['R10_REPLAY_ONLY'] = str(int('--replay' in sys.argv))
    report = launch(DEVICES,experiment=worker,timeout=2400)
    report.update(meta=provenance(cases()),profiler=False)
    filename = 'reference-corrected' if mode=='reference' else mode
    if '--replay' in sys.argv:
        filename = mode+'-replay'
    save('moe050',filename,report)
    summary(report,mode)
    save('moe050',filename,report)
    sys.exit(int(not report['ep_consistent']))
