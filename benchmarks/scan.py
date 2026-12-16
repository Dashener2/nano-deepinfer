"""Resumable BENCH-002B replay. Raw trials never enter git."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time

from benchmarks.metrics import enrich_trial, latencies, distribution
from benchmarks.public_bench import POLICIES
from minideepinfer.benchmark_arrivals_time import drive_time
from minideepinfer.benchmark_schedule import save

CONFIGS = dict(base=(16,3,512,True), b32=(32,3,512,True), b64=(64,3,512,True),
               b128=(128,3,512,True), c4=(16,4,512,True), c8=(16,8,512,True),
               k1024=(16,3,1024,True), k2048=(16,3,2048,True),
               on=(192,3,512,True), off=(192,3,512,False))
PAIR = ('fifo','round_robin')


def signature(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def scaled_files(root, dataset, load, window):
    path = root/f'azure-{dataset}-{load}-128.json' if not window else root/f'{dataset}-w{window}.json'
    data = json.loads(path.read_text())
    digest = data.pop('workload_content_sha256')
    if hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=digest:
        raise ValueError(path)
    return data['requests'], digest


def groups(stage, out):
    for dataset in ('code','conversation'):
        if stage=='scan':
            for key in CONFIGS:
                yield dataset,'high',0,key,('fifo',) if key in ('on','off') else PAIR
        elif stage=='windows':
            for window in (1,2):
                yield dataset,'high',window,'base',PAIR
        elif stage=='profile':
            yield dataset,'high',0,'base',PAIR
        else:
            def ratio(key):
                def speed(policy):
                    return median(json.loads((out/f'{dataset}-high-0-{key}-{policy}-{i}.json').read_text())['metrics']['token_throughput'] for i in range(3))
                return speed('round_robin')/speed('fifo')
            ordered = sorted(list(CONFIGS)[:8],key=ratio)
            for key in dict.fromkeys(('base',ordered[0],ordered[-1])):
                yield dataset,'high',0,key,('admit_first','round_robin_backfill')
                yield dataset,'medium',0,key,POLICIES


def run(args):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.moe_evidence import evidence
    args.out.mkdir(parents=True,exist_ok=True)
    log = (args.out/'progress.log').open('a', buffering=1)
    start = time.monotonic()
    torch.set_num_threads(1)
    model = ModelRunner.from_pretrained(args.model,args.device,torch.float32,512).model
    info = evidence([args.device], 'batch_engine.py','benchmark_arrivals_time.py','model_runner.py','planning.py','schedule_policy.py')
    info['source_sha256'].pop('moe_eplb.py')
    info.update(commit=args.commit, command=sys.orig_argv, dtype='fp32', eos=False,
                weights={p.name:signature(p) for p in sorted(args.model.glob('*.safetensors'))},
                config_sha=signature(args.model/'config.json'), benchmark_sha=signature(Path(__file__)))
    save(args.out/f'{args.stage}-env.json',info)
    jobs = list(groups(args.stage,args.out))
    total = sum(len(g[-1])*3 for g in jobs)
    done = 0
    def progress(text):
        print(f'{time.strftime("%FT%T")} {done}/{total} {time.monotonic()-start:.1f}s {text}',file=log)
    for dataset,load,window,key,policies in jobs:
        work, digest = scaled_files(args.workloads,dataset,load,window)
        budget,seq,cap,chunk = CONFIGS[key]
        assert len(work)==128 and all(len(q['prompt_ids'])+q['max_new_tokens']-1 <= min(cap,model.config.max_position_embeddings) for q in work)
        settings = dict(capacity=cap,max_num_seqs=seq,token_budget=budget,chunked_prefill=chunk)
        profile = args.stage=='profile'
        name = f'{dataset}-{load}-{window}-{key}'
        for policy in policies:
            warm = [dict(w,arrival_ms=0,max_new_tokens=2,prompt_ids=w['prompt_ids'][:32]) for w in work[:3]]
            assert drive_time(ModelRunner(model,cap),warm,**settings,prefill_policy=policy)['clean']
        for repeat in range(3):
            for policy in (policies if repeat%2==0 else reversed(policies)):
                tag = f'{name}-{policy}-{repeat}' + ('-profile' if profile else '')
                target = args.out/(tag+'.json')
                if target.exists():
                    prev = json.loads(target.read_text())
                    if prev['sha']!=digest or prev['commit']!=args.commit or not prev['clean']:
                        raise RuntimeError('checkpoint mismatch '+tag)
                    done += 1
                    continue
                progress('start '+tag)
                runner = ModelRunner(model,cap)
                phases = []
                if profile:
                    original = runner.forward_batch
                    def timed(steps):
                        begin = time.perf_counter_ns()
                        value = original(steps)
                        launch = time.perf_counter_ns()
                        runner.synchronize()
                        phases.append([(launch-begin)/1e6,(time.perf_counter_ns()-launch)/1e6])
                        return value
                    runner.forward_batch = timed
                torch.npu.synchronize(args.device)
                torch.npu.reset_peak_memory_stats(args.device)
                t = drive_time(runner,work,**settings,prefill_policy=policy)
                if profile:
                    del runner.forward_batch, original, timed
                t.update(dataset=dataset,load=load,window=window,key=key,repeat=repeat,sha=digest,
                         commit=args.commit, device=args.device,profile=profile,phases=phases,
                         peak_bytes=torch.npu.max_memory_allocated(args.device), order=done,stage=args.stage)
                t['metrics'] = enrich_trial(t)
                for label,short in [('short',True),('long',False)]:
                    t[label] = latencies([q for q in t['requests'].values() if q['short']==short])
                save(target,t)
                done += 1
                progress(f'done {tag} {t["elapsed_ms"]:.2f}ms')
                if not t['lengths_ok'] or not t['clean']:
                    raise RuntimeError(tag)
                del runner
    progress('complete '+args.stage)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('scan','extend','windows','profile'))
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--device',default='npu:0')
    p.add_argument('--commit',required=True)
    p.add_argument('--workloads',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
