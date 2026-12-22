"""BENCH-002D SLO experiments for resident Decode and arriving Prefill."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

from .bench_002c import drive_round, fixed_tokens
from .metrics import percentile


def workload(groups=3):
    rows = [dict(name='decode', prompt_ids=fixed_tokens(8), max_new_tokens=40, arrival_round=0)]
    for group in range(groups):
        arrival = 2 + group * 10
        rows.extend([
            dict(name=f'g{group}A', prompt_ids=fixed_tokens(96, 17 + group * 100), max_new_tokens=8, arrival_round=arrival),
            dict(name=f'g{group}B', prompt_ids=fixed_tokens(96, 43 + group * 100), max_new_tokens=8, arrival_round=arrival),
        ])
    return rows


def measure(model, device, *, budget, chunked, cap=None, repeats=3, groups=3, policy='fifo'):
    import torch
    from minideepinfer.model_runner import ModelRunner
    rows = []
    source = workload(groups)
    for repeat in range(repeats):
        runner = ModelRunner(model, 512)
        decisions = []
        def observe(request_id, row):
            decisions.append(dict(request_id=request_id, **row))
        # SLO-003 policies are installed by BatchEngine through this module.
        trial = drive_round(runner, source, capacity=512, max_num_seqs=3,
                            token_budget=budget, chunked_prefill=chunked,
                            prefill_token_limit=cap, prefill_policy=policy,
                            decision_observer=observe)
        trial.update(repeat=repeat, budget=budget, cap=cap, policy=policy,
                     decisions=decisions)
        rows.append(trial)
    return rows


def summarize(rows):
    decode = [r['requests']['decode'] for r in rows]
    all_requests = [r['requests'] for r in rows]
    return dict(
        repeats=len(rows),
        p95_itl=[r['p95_itl_ms'] for r in decode],
        max_itl=[r['max_itl_ms'] for r in decode],
        p95_median=statistics.median(r['p95_itl_ms'] for r in decode),
        max_worst=max(r['max_itl_ms'] for r in decode),
        slo_pass=all(r['p95_itl_ms'] <= 50.0 for r in decode),
        output_tokens_per_s=[r['output_tokens_per_s'] for r in rows],
        throughput_median=statistics.median(r['output_tokens_per_s'] for r in rows),
        elapsed_ms=[r['elapsed_ms'] for r in rows],
        forward_calls=[r['forward_calls'] for r in rows],
        mixed_rounds=[r['mixed_rounds'] for r in rows],
        partial_chunks=[r['partial_chunk_sizes'] for r in rows],
        requests=all_requests,
        clean=all(r['clean'] and r['lengths_ok'] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='npu:1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--groups', type=int, default=3)
    parser.add_argument('--scan', action='store_true')
    parser.add_argument('--deadline', action='store_true')
    parser.add_argument('--mode', choices=('A', 'OFF', 'cap64', 'cap1', 'deadline'))
    args = parser.parse_args()
    import torch
    from minideepinfer.model_runner import ModelRunner
    torch.set_num_threads(1)
    model = ModelRunner.from_pretrained(args.model, args.device, torch.float32, 512).model
    if str(args.device).startswith('npu'):
        torch.npu.synchronize(args.device)
    configs = []
    if args.scan:
        configs = [('A', 128, True, None), ('OFF', 128, False, None)]
        configs += [(f'cap{n}', 128, True, n) for n in (1, 2, 4, 8, 16, 24, 32, 48, 64)]
    else:
        configs = [('A', 128, True, None), ('cap64', 128, True, 64), ('OFF', 128, False, None)]
    if args.deadline or args.mode == 'deadline':
        configs = [('deadline', 128, True, None)]
    elif args.mode == 'OFF':
        configs = [('OFF', 128, False, None)]
    elif args.mode == 'A':
        configs = [('A', 128, True, None)]
    elif args.mode == 'cap64':
        configs = [('cap64', 128, True, 64)]
    elif args.mode == 'cap1':
        configs = [('cap1', 128, True, 1)]
    report = dict(bench='BENCH-002D', device=args.device, dtype='float32', greedy=True,
                  eos_disabled=True, capacity=512, max_num_seqs=3, token_budget=128,
                  groups=args.groups, workload=workload(args.groups),
                  workload_sha256=hashlib.sha256(json.dumps(workload(args.groups), sort_keys=True).encode()).hexdigest(),
                  python=platform.python_version(), torch=torch.__version__, trials={})
    for name,budget,chunked,cap in configs:
        rows = measure(model,args.device,budget=budget,chunked=chunked,cap=cap,repeats=args.repeats,groups=args.groups,
                       policy='deadline' if name == 'deadline' else 'fifo')
        report['trials'][name] = dict(config=dict(budget=budget,chunked=chunked,cap=cap),
                                      summary=summarize(rows), raw=rows)
        print(name, report['trials'][name]['summary']['p95_median'], report['trials'][name]['summary']['throughput_median'], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
