"""PROF-002: synchronous BatchEngine, fixed inputs, no profiler."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

from benchmarks.metrics import percentile

CAPACITY = 512
BUDGET = 256
CASES = {**{f'prefill-{n}': (n, 1, 1) for n in (32, 128, 256)},
         'decode': (128, 65, 1), **{f'batch-{b}': (64, 65, b) for b in (1, 2, 3)}}


def summarize(values):
    data = [v for v in values if v is not None]
    if not data:
        return None
    return dict(n=len(data), median=median(data), minimum=min(data), maximum=max(data),
                relative_range=(max(data)-min(data))/median(data) if median(data) else None)


def metrics(start, deliveries):
    """Input ns. One common window across synchronous requests."""
    if not deliveries or not all(deliveries):
        raise ValueError('missing first delivery')
    first = min(t[0] for t in deliveries)
    last = max(t[-1] for t in deliveries)
    gaps = [[(b-a)/1e6 for a, b in zip(t, t[1:])] for t in deliveries]
    intervals = [x for g in gaps for x in g]
    if first < start or last <= start or any(x <= 0 for x in intervals):
        raise ValueError('invalid clock order')
    return dict(ttft_ms=median((t[0]-start)/1e6 for t in deliveries),
                tpot_ms=median(sum(g)/len(g) for g in gaps if g) if intervals else None,
                itl_median_ms=percentile(intervals, .5), itl_p95_ms=percentile(intervals, .95),
                itl_count=len(intervals), decode_ms=(last-first)/1e6 if intervals else None,
                decode_tps=len(intervals)*1e9/(last-first) if intervals else None,
                e2e_ms=(last-start)/1e6, e2e_tps=sum(map(len, deliveries))*1e9/(last-start))


def compare(actual, expected):
    return next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                None if len(actual) == len(expected) else min(len(actual), len(expected)))


def inputs(length, batch):
    return [tuple(range(i+2, i+2+length)) for i in range(batch)]


def execute(engine, prompts, count, clock=time.perf_counter_ns):
    start = clock()
    requests = [engine.submit(prompt, count) for prompt in prompts]
    stamps = {req.request_id: [] for req in requests}
    rounds = []
    for index in range(count):
        outputs = engine.step()
        stamp = clock()
        if (len(outputs) != len(requests) or {o.request_id for o in outputs} != set(stamps)
                or any(o.token_id is None or o.phase != ('decode' if index else 'prefill') for o in outputs)):
            raise RuntimeError('unexpected batch size, phase or partial prefill')
        for item in outputs:
            stamps[item.request_id].append(stamp)
        rounds.append(dict(round_id=index, batch=len(outputs), delivery_ns=stamp-start))
    return requests, rounds, metrics(start, list(stamps.values()))


def reference(model, prompt, count):
    from minideepinfer.engine import Engine, Status
    from minideepinfer.model_runner import ModelRunner
    runner = ModelRunner(model, CAPACITY)
    engine = Engine(runner, CAPACITY)
    req = engine.submit(prompt, count)
    list(engine.run())
    if (req.status != Status.FINISHED or req.finish_reason != 'length' or len(req.output_ids) != count
            or engine.cache.free_count != CAPACITY or runner._request_id or runner.cache.linear_states):
        raise RuntimeError('invalid single-request reference')
    return list(req.output_ids)


def trial(model, case, refs, device):
    import torch
    from minideepinfer.batch_engine import BatchEngine
    from minideepinfer.engine import Status
    from minideepinfer.model_runner import ModelRunner

    class TimedRunner(ModelRunner):
        def run_batch(self, steps):
            if steps[0].phase == 'decode':
                return super().run_batch(steps)
            begin = time.perf_counter_ns()
            result = super().run_batch(steps)
            self.prefill_ms = (time.perf_counter_ns()-begin)/1e6
            return result

    length, count, batch = CASES[case]
    prompts = inputs(length, batch)
    needed = batch*(length+count-1)
    if needed > CAPACITY or length+count-1 > model.config.max_position_embeddings or length*batch > BUDGET:
        raise ValueError('case exceeds KV, model context or prefill budget')
    npu = torch.npu
    npu.synchronize(device)
    base = npu.memory_allocated(device)
    npu.reset_peak_memory_stats(device)
    runner = TimedRunner(model, CAPACITY)
    engine = BatchEngine(runner, CAPACITY, batch, BUDGET, chunked_prefill=False)
    npu.synchronize(device)
    requests, rounds, row = execute(engine, prompts, count)
    npu.synchronize(device)
    peak = npu.max_memory_allocated(device)
    outputs = [list(q.output_ids) for q in requests]
    differences = [compare(tokens, refs[prompt, count]) for tokens, prompt in zip(outputs, prompts)]
    clean = (engine.cache.free_count == CAPACITY and not engine._running and not engine._waiting
             and not runner._prefixes and not runner.cache.linear_states)
    complete = all(q.status == Status.FINISHED and q.finish_reason == 'length' and
                   len(q.output_ids) == count for q in requests)
    row.update(case_id=case, input_sha256=digest(prompts), output_ids=outputs,
               first_difference=differences, output_match=all(d is None for d in differences),
               completed=complete, resources_clean=clean, rounds=rounds,
               free_slots=engine.cache.free_count, prefill_ms=runner.prefill_ms,
               input_tps=length*batch*1000/runner.prefill_ms, model_bytes=base,
               peak_bytes=peak, incremental_peak_bytes=peak-base, peak_reserved_bytes=npu.max_memory_reserved(device),
               kv_allocated_bytes=runner.cache.memory_bytes(), reserved_slots=needed,
               kv_used_bytes=runner.cache.memory_bytes()*needed//CAPACITY,
               model_parameter_dtype=str(next(model.parameters()).dtype),
               cache_dtype=str(runner.cache.dtype),
               after_requests_bytes=npu.memory_allocated(device))
    del engine, runner
    npu.synchronize(device)
    row['after_release_bytes'] = npu.memory_allocated(device)
    row['valid'] = complete and clean and row['output_match']
    return row


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def environment(model, device):
    import torch
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version
    if device != 'npu:0' or torch.npu.device_count() != 1:
        raise RuntimeError('expected a single logical npu:0')
    torch.npu.init()
    phy = ctypes.c_int()
    if ctypes.CDLL('libascendcl.so').aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(phy)) or phy.value != 6:
        raise RuntimeError('physical NPU 6 required')
    files = list(Path('minideepinfer').rglob('*.py')) + [Path(__file__).relative_to(Path.cwd()),
            Path('benchmarks/metrics.py'), Path('benchmarks/prof_baseline_host.sh')]
    return dict(commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                dirty=subprocess.check_output(['git','status','--porcelain'], text=True).splitlines(),
                command=sys.orig_argv, python=platform.python_version(), torch=torch.__version__,
                torch_npu=torch_npu.__version__, cann=get_cann_version(), driver=os.getenv('PROF_DRIVER'),
                device=device, physical=phy.value, hardware=torch.npu.get_device_name(0),
                threads=torch.get_num_threads(), visible=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                source_sha256={str(p):sha(p) for p in sorted(files)},
                model_sha256={p.name:sha(p) for p in sorted(model.iterdir()) if p.suffix == '.safetensors'
                              or p.name in ('config.json','model.safetensors.index.json')})


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=1)+'\n')
    tmp.replace(path)


def run(args):
    import torch
    from minideepinfer.model_runner import ModelRunner
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    env = environment(args.model, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected = {name: CASES[name] for name in (args.only.split(',') if args.only else CASES)}
    if not selected or any(name not in CASES for name in selected):
        raise ValueError('unknown PROF-002 case')
    config = dict(cases=selected, repeats=args.repeats, min_warmups=args.warmups, capacity=CAPACITY,
                  token_budget=BUDGET, eos=None, dtype=args.dtype, sampling='greedy', profiling='off',
                  input_rule='range(2+i, 2+i+length) for zero-based request i', seed=2026)
    torch.manual_seed(config['seed'])
    run_id = digest([env,config])
    report = dict(run_id=run_id, environment=env, config=config, sessions=[], trials=[], execution_passed=None)
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report['run_id'] != run_id:
            raise ValueError('checkpoint identity mismatch')
    model = ModelRunner.from_pretrained(args.model, args.device, dtype, 1).model
    refs = {}
    for length, count, batch in selected.values():
        for prompt in inputs(length, batch):
            if (prompt, count) not in refs:
                refs[prompt, count] = reference(model, prompt, count)
    expected = {case:[refs[p,n] for p in inputs(l,b)] for case,(l,n,b) in selected.items()}
    if report.get('reference',expected) != expected:
        raise RuntimeError('reference changed since checkpoint')
    report['reference'] = expected
    warm = {}
    report['sessions'].append(dict(pid=os.getpid(), start=time.time(), warmup_ms=warm))
    for case in selected:
        values = warm[case] = []
        for _ in range(args.warmups+5):
            row = trial(model,case,refs,args.device)
            if not row['valid']:
                report['failed_warmup'] = row
                save(args.output,report)
                raise RuntimeError('invalid warmup '+case)
            values.append(row['e2e_ms'])
            if len(values)>=args.warmups and summarize(values[-3:])['relative_range'] <= .10:
                break
        print('warm',case,values,flush=True)
    done = {(t['case_id'],t['repeat']) for t in report['trials']}
    for repeat in range(args.repeats):
        for case in (reversed(selected) if repeat%2 else selected):
            if (case,repeat) in done:
                continue
            row = trial(model,case,refs,args.device)
            row.update(repeat=repeat,session=len(report['sessions'])-1)
            report['trials'].append(row)
            save(args.output,report)
            print(case,repeat,row['valid'],row['e2e_ms'],flush=True)
    report['summary'] = {}
    for case in selected:
        valid = [t for t in report['trials'] if t['case_id']==case and t['valid']]
        fields = ('prefill_ms','input_tps','ttft_ms','tpot_ms','itl_median_ms','itl_p95_ms','decode_tps',
                  'e2e_tps','e2e_ms','model_bytes','peak_bytes','incremental_peak_bytes','peak_reserved_bytes',
                  'after_release_bytes','kv_allocated_bytes','kv_used_bytes')
        report['summary'][case] = {k:summarize(t[k] for t in valid) for k in fields}
    report['execution_passed'] = (len(report['trials']) == len(selected)*args.repeats and
                                  all(t['valid'] for t in report['trials']))
    save(args.output,report)
    return report['execution_passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dtype', choices=('float32','bfloat16','float16'), default='float32')
    parser.add_argument('--only', help='comma-separated case IDs, for example decode or prefill-256')
    args = parser.parse_args()
    if min(args.repeats, args.warmups)<3:
        parser.error('at least three warmups and repeats required')
    raise SystemExit(int(not run(args)))
