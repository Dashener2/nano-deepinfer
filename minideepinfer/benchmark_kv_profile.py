"""Profile each KV format in an isolated process with synchronized timing."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
from statistics import median
import sys
import time

from .benchmark_kv_long import MODES, new_runner, prompt_ids
from .engine import Step


def device_memory(device):
    if not str(device).startswith('npu'):
        return dict(available=False)
    try:
        return dict(available=True, allocated=int(__import__('torch').npu.memory_allocated(device)),
                    reserved=int(__import__('torch').npu.memory_reserved(device)),
                    max_allocated=int(__import__('torch').npu.max_memory_allocated(device)),
                    max_reserved=int(__import__('torch').npu.max_memory_reserved(device)))
    except Exception as error:
        return dict(available=False, error=str(error))


def _profile_mode(model_directory, device, mode, contexts, repeats, group_size, output):
    import torch
    from transformers import AutoTokenizer
    from .model_runner import ModelRunner

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32,
                                        max(contexts) + 8).model
    rows = []
    for context in contexts:
        prompt = prompt_ids(tokenizer, context)
        capacity = context + 8
        samples = []
        for repeat in range(repeats):
            torch.npu.empty_cache() if str(device).startswith('npu') else None
            if str(device).startswith('npu'):
                torch.npu.synchronize(device)
            before = device_memory(device)
            runner = new_runner(model, capacity, mode, group_size)
            after_alloc = device_memory(device)
            slots = tuple(range(context))
            step = Step('profile', 'prefill', prompt, slots, slots, slots)
            started = time.perf_counter_ns()
            runner.forward_batch((step,))
            if str(device).startswith('npu'):
                torch.npu.synchronize(device)
            prefill_ms = (time.perf_counter_ns() - started) / 1e6
            after_prefill = device_memory(device)
            slot_tensor = torch.tensor(slots, device=device)
            read_started = time.perf_counter_ns()
            for layer in runner.cache.full_layers:
                runner.cache.read(layer, slot_tensor)
            if str(device).startswith('npu'):
                torch.npu.synchronize(device)
            read_sync_ms = (time.perf_counter_ns() - read_started) / 1e6
            write_started = time.perf_counter_ns()
            for layer in runner.cache.full_layers:
                keys, values = runner.cache.read(layer, slot_tensor)
                runner.cache.write(layer, slot_tensor, keys, values)
            if str(device).startswith('npu'):
                torch.npu.synchronize(device)
            write_sync_ms = (time.perf_counter_ns() - write_started) / 1e6
            stats = runner.cache.stats_snapshot()
            cache_bytes = runner.cache.memory_bytes()
            linear_bytes = sum(t.numel() * t.element_size()
                               for pair in runner.cache.linear_states.values() for t in pair)
            runner.release('profile')
            del runner
            if str(device).startswith('npu'):
                torch.npu.empty_cache()
                torch.npu.synchronize(device)
            after_release = device_memory(device)
            samples.append(dict(cache_bytes=cache_bytes, linear_bytes=linear_bytes,
                                cache_stats=stats, prefill_ms=prefill_ms,
                                read_sync_ms=read_sync_ms, write_sync_ms=write_sync_ms,
                                device_before=before, device_after_alloc=after_alloc,
                                device_after_prefill=after_prefill, device_after_release=after_release))
        rows.append(dict(context=context, capacity=capacity, repeats=repeats, samples=samples,
                         median=dict(prefill_ms=median(x['prefill_ms'] for x in samples),
                                     read_sync_ms=median(x['read_sync_ms'] for x in samples),
                                     write_sync_ms=median(x['write_sync_ms'] for x in samples),
                                     cache_bytes=samples[0]['cache_bytes'],
                                     linear_bytes=samples[0]['linear_bytes']),
                         maxima=dict(prefill_ms=max(x['prefill_ms'] for x in samples),
                                     read_sync_ms=max(x['read_sync_ms'] for x in samples),
                                     write_sync_ms=max(x['write_sync_ms'] for x in samples))))
    output.put(dict(mode=mode, rows=rows))


def run(model_directory, device='npu:0', contexts=(128, 512, 2048), group_size=32,
        repeats=3, output=None):
    if repeats < 1:
        raise ValueError('repeats must be positive')
    context = multiprocessing.get_context('spawn')
    rows = {}
    for mode in MODES:
        queue = context.Queue()
        process = context.Process(target=_profile_mode,
                                  args=(model_directory, device, mode, tuple(contexts),
                                        repeats, group_size, queue), daemon=True)
        process.start()
        row = queue.get(timeout=600)
        process.join(30)
        if process.exitcode != 0:
            raise RuntimeError(f'profiling child {mode} exited with {process.exitcode}')
        rows[row['mode']] = row['rows']
    if set(rows) != set(MODES):
        raise RuntimeError('profiling child did not return a row')
    report = dict(model=Path(model_directory).name, device=device, contexts=list(contexts),
                  group_size=group_size, modes=list(MODES), repeats=repeats,
                  rows=rows,
                  python=platform.python_version(), torch=__import__('torch').__version__,
                  command=' '.join(sys.argv), timing_scope='read_sync/write_sync are device-synchronized; '
                  'cache_stats remain eager launch timings',
                  execution_passed=True, numerical_passed=None, quality_passed=None,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                 for name in ('benchmark_kv_profile.py', 'benchmark_kv_long.py',
                                              'tensor_cache.py', 'kv_group.py', 'model_runner.py')})
    if str(device).startswith('npu'):
        import torch_npu
        report['torch_npu'] = torch_npu.__version__
        try:
            from torch_npu.utils.collect_env import get_cann_version
            report['cann'] = get_cann_version()
        except Exception:
            report['cann'] = None
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--contexts', default='128,512,2048')
    parser.add_argument('--group-size', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.device, tuple(int(x) for x in args.contexts.split(',')),
                 args.group_size, args.repeats, args.output)
    print(json.dumps(result, ensure_ascii=False))
