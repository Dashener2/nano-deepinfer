"""BENCH-002C: prove a real Chunked Prefill split with a resident decode."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

from minideepinfer.benchmark_arrivals_time import percentile


def fixed_tokens(length, seed=2026):
    return tuple(2 + (seed + i) % 90 for i in range(length))


def drive_round(runner, workload, *, capacity=512, max_num_seqs=3,
                token_budget=128, chunked_prefill=True, clock=time.perf_counter_ns,
                prefill_token_limit=None, prefill_policy='fifo', prefill_backfill=False,
                decision_observer=None, admission_observer=None,
                deadline_costs=None, sleep=time.sleep, path_events=None):
    """Inject fixed requests at logical rounds; no wall-clock arrival is implied."""
    from minideepinfer.batch_engine import BatchEngine
    from minideepinfer.engine import Status

    wall = any('arrival_ms' in row for row in workload)
    key = 'arrival_ms' if wall else 'arrival_round'
    pending = sorted(workload, key=lambda row: (row[key], row['name']))
    decisions = []

    def observe(rid, event):
        if rid == 'deadline':
            decisions.append(event)
        if decision_observer:
            decision_observer(rid, event)

    records, rounds, captured = {}, [], []
    start = None
    round_index = 0
    original_run_batch = runner.run_batch

    def capture(steps):
        stamp = clock()
        captured.append((stamp, tuple(steps)))
        return original_run_batch(steps)

    def active():
        return any(rec['request'].status in (Status.WAITING, Status.RUNNING)
                   for rec in records.values())

    engine = BatchEngine(runner, capacity, max_num_seqs, token_budget, chunked_prefill,
                         prefill_policy=prefill_policy, prefill_backfill=prefill_backfill,
                         prefill_token_limit=prefill_token_limit,
                         clock_ns=clock, deadline_costs=deadline_costs,
                         decision_observer=observe, admission_observer=admission_observer)
    runner.run_batch = capture
    try:
        while pending or active():
            now = clock()
            if start is None:
                start = now
            due = (now-start)/1e6 if wall else round_index
            if pending and pending[0][key] > due and not active():
                if not wall:
                    raise ValueError('logical arrivals cannot advance without active work')
                sleep((pending[0][key]-due)/1000)
                continue
            while pending and pending[0][key] <= due:
                entry = pending.pop(0)
                stamp = start + round(entry[key]*1e6) if wall else clock()
                request = engine.submit(entry['prompt_ids'], entry['max_new_tokens'])
                records[request.request_id] = dict(
                    name=entry['name'], request=request, inject_ns=stamp,
                    commit_ns=[], finish_ns=None, arrival_round=round_index)
            captured.clear()
            decisions.clear()
            if path_events is not None:
                path_events.clear()
            step_start = clock()
            outputs = engine.step()
            ended = clock()
            if not captured:
                raise RuntimeError('no forward progress with outstanding requests')
            step_start_batch, steps = captured[-1]
            for output in outputs:
                rec = records[output.request_id]
                if output.token_id is not None:
                    rec['commit_ns'].append(ended)
                if output.finish_reason is not None:
                    rec['finish_ns'] = ended
            rounds.append(dict(
                decision=decisions[-1] if decisions else None,
                paths=dict(path_events or {}),
                round=round_index, start_ms=(step_start-start)/1e6,
                end_ms=(ended-start)/1e6, wall_ms=(ended-step_start)/1e6,
                prefill_tokens=sum(len(step.input_ids) for step in steps if step.phase == 'prefill'),
                decode_tokens=sum(len(step.input_ids) for step in steps if step.phase == 'decode'),
                steps=[dict(request=records[step.request_id]['name'], phase=step.phase,
                            input_tokens=len(step.input_ids),
                            last_prompt_chunk=step.is_last_prompt_chunk,
                            positions=[step.positions[0], step.positions[-1]]) for step in steps],
                tokens={records[output.request_id]['name']: output.token_id
                        for output in outputs if output.token_id is not None},
                waiting=len(engine._waiting), running=len(engine._running),
                free_slots=engine.cache.free_count))
            round_index += 1
    finally:
        runner.run_batch = original_run_batch
    end = clock()
    elapsed_ms = (end-start)/1e6
    partial_rounds = sorted({row['round'] for row in rounds if any(
        step['phase'] == 'prefill' and not step['last_prompt_chunk']
        for step in row['steps'])})
    chunked_requests = sorted({step['request'] for row in rounds for step in row['steps']
                               if step['phase'] == 'prefill' and not step['last_prompt_chunk']})
    partial_steps = [step for row in rounds for step in row['steps']
                     if step['phase'] == 'prefill' and not step['last_prompt_chunk']]
    requests = {}
    for rec in records.values():
        times = rec['commit_ns']
        gaps = [(b-a)/1e6 for a,b in zip(times, times[1:])]
        requests[rec['name']] = dict(
            prompt_tokens=len(rec['request'].prompt_ids),
            output_tokens=len(times),
            inject_ms=(rec['inject_ns']-start)/1e6,
            delivery_ms=[(t-start)/1e6 for t in times],
            inject_round=rec['arrival_round'],
            first_token_ms=(times[0]-rec['inject_ns'])/1e6 if times else None,
            e2e_ms=(times[-1]-rec['inject_ns'])/1e6 if times else None,
            itl_ms=gaps,
            p95_itl_ms=percentile(gaps, .95) if gaps else None,
            max_itl_ms=max(gaps) if gaps else None,
            finish=rec['request'].finish_reason)
    total_tokens = sum(row['output_tokens'] for row in requests.values())
    clean = (engine.cache.free_count == capacity
             and not getattr(runner, '_prefixes', {})
             and not getattr(getattr(runner, 'cache', None), 'linear_states', {}))
    lengths_ok = all(rec['request'].finish_reason == 'length'
                     and len(rec['request'].output_ids) == rec['request'].max_new_tokens
                     for rec in records.values())
    return dict(
        prefill_policy=prefill_policy, chunked_prefill=chunked_prefill, prefill_token_limit=prefill_token_limit,
        capacity=capacity, max_num_seqs=max_num_seqs,
        token_budget=token_budget, elapsed_ms=elapsed_ms, forward_calls=len(rounds),
        mixed_rounds=sum(1 for row in rounds if row['prefill_tokens'] and row['decode_tokens']),
        partial_prefill_rounds=partial_rounds, partial_round_count=len(partial_rounds),
        chunked_requests=chunked_requests, chunked_request_count=len(chunked_requests),
        partial_chunk_sizes=[step['input_tokens'] for step in partial_steps],
        partial_chunk_step_count=len(partial_steps),
        budget_utilization=(sum(row['prefill_tokens']+row['decode_tokens'] for row in rounds)
                            / (len(rounds)*token_budget) if rounds else None),
        output_tokens=total_tokens,
        output_tokens_per_s=total_tokens*1000/elapsed_ms if elapsed_ms else None,
        requests=requests, rounds=rounds,
        outputs={rec['name']: list(rec['request'].output_ids) for rec in records.values()},
        free_slots=engine.cache.free_count, clean=clean, lengths_ok=lengths_ok)


def run(model_directory, device='npu:0', repeats=3, output=None,
        capacity=512, max_num_seqs=3, token_budget=128, groups=1, candidate_cap=64):
    import torch
    from transformers import AutoTokenizer
    from minideepinfer.model_runner import ModelRunner

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32, 512).model
    if str(device).startswith('npu'):
        import torch_npu
        torch.npu.synchronize(device)
    # Shape only: fixed token IDs; this is a synthetic controlled workload, not Azure text.
    workload = [dict(name='decode', prompt_ids=fixed_tokens(8), max_new_tokens=40, arrival_round=0)]
    for group in range(groups):
        at = 2 + 10 * group
        workload.extend([
            dict(name=f'g{group}A', prompt_ids=fixed_tokens(96, 17 + group * 100), max_new_tokens=8, arrival_round=at),
            dict(name=f'g{group}B', prompt_ids=fixed_tokens(96, 43 + group * 100), max_new_tokens=8, arrival_round=at),
        ])
    # Warmup the exact engine path without including it in reported timings.
    warm = drive_round(ModelRunner(model, capacity), [
        dict(name='warm', prompt_ids=fixed_tokens(8), max_new_tokens=2, arrival_round=0),
    ], capacity=capacity, max_num_seqs=max_num_seqs, token_budget=16, chunked_prefill=True)
    trials = []
    for repeat in range(repeats):
        order = (True, False, 'candidate') if repeat % 2 == 0 else ('candidate', False, True)
        for mode in order:
            runner = ModelRunner(model, capacity)
            trial = drive_round(runner, workload, capacity=capacity,
                                max_num_seqs=max_num_seqs, token_budget=token_budget,
                                chunked_prefill=mode is not False,
                                prefill_token_limit=candidate_cap if mode == 'candidate' else None)
            trial.update(repeat=repeat, mode=mode, order=repeat*3 + order.index(mode))
            trials.append(trial)
    baseline = next(t for t in trials if t['mode'] is False)
    output_equal = all(t['outputs'] == baseline['outputs'] for t in trials)
    # Relaxed-budget negative control: both modes should avoid chunking.
    relaxed = []
    for enabled in (True, False):
        relaxed.append(drive_round(ModelRunner(model, capacity), workload,
                                   capacity=capacity, max_num_seqs=max_num_seqs,
                                   token_budget=512, chunked_prefill=enabled))
    report = dict(
        bench='BENCH-002C', workload=f'resident short decode + {groups} groups of two 96-token prompts', groups=groups,
        input_text_note='fixed synthetic token IDs; not real prompt text; round injection is mechanism control, not arrival-time trace',
        device=device, dtype='float32', greedy=True, eos_disabled=True,
        model=Path(model_directory).name, capacity=capacity, max_num_seqs=max_num_seqs,
        token_budget=token_budget, repeats=repeats, candidate_cap=candidate_cap,
        workload_sha256=hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest(),
        trials=trials, relaxed_negative_control=relaxed,
        checks=dict(output_equal=output_equal,
                    all_clean=all(t['clean'] and t['lengths_ok'] for t in trials+relaxed),
                    baseline_has_no_chunk=all(t['partial_chunk_step_count'] == 0 for t in trials if t['mode'] is False),
                    relaxed_has_no_chunk=all(t['partial_chunk_step_count'] == 0 for t in relaxed),
                    actual_chunk_observed=any(t['partial_chunk_step_count'] > 0 for t in trials if t['mode'] is True),
                    candidate_chunk_observed=any(t['partial_chunk_step_count'] > 0 for t in trials if t['mode'] == 'candidate')),
        metric_scope='offline engine, fixed logical-round injection; no HTTP or production p99 claim',
        python=platform.python_version(), torch=torch.__version__,
        command=' '.join(__import__('sys').orig_argv),
        source_sha256={key: hashlib.sha256((Path(__file__).parent.parent/'minideepinfer'/key).read_bytes()).hexdigest()
                       for key in ('batch_engine.py','benchmark_arrivals_time.py','model_runner.py','engine.py','planning.py','schedule_policy.py')})
    report['source_sha256'].update({'benchmarks/bench_002c.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    if str(device).startswith('npu'):
        report['torch_npu'] = __import__('torch_npu').__version__
    if output:
        output=Path(output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True); parser.add_argument('--device', default='npu:0')
    parser.add_argument('--repeats', type=int, default=3); parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--max-num-seqs', type=int, default=3); parser.add_argument('--token-budget', type=int, default=128)
    parser.add_argument('--groups', type=int, default=1)
    parser.add_argument('--candidate-cap', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args(); report=run(args.model,args.device,args.repeats,args.output,args.capacity,args.max_num_seqs,args.token_budget,args.groups,args.candidate_cap)
    print(json.dumps(dict(checks=report['checks'], trials=len(report['trials'])), ensure_ascii=False))
