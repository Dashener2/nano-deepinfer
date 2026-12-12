"""Profile KV storage bytes, cache read/write time, and device memory."""

import argparse
import json
from pathlib import Path
import time

import torch

from .benchmark_kv_long import MODES, new_runner, prompt_ids
from .engine import Step
from .model_runner import ModelRunner


def device_memory(device):
    if not str(device).startswith('npu'):
        return dict(available=False)
    try:
        return dict(available=True, allocated=int(torch.npu.memory_allocated(device)),
                    reserved=int(torch.npu.memory_reserved(device)),
                    max_allocated=int(torch.npu.max_memory_allocated(device)),
                    max_reserved=int(torch.npu.max_memory_reserved(device)))
    except Exception as error:
        return dict(available=False, error=str(error))


def run(model_directory, device='npu:0', contexts=(128, 512, 2048), group_size=32, output=None):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    max_context = max(contexts)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32,
                                        max_context + 8).model
    rows = []
    for context in contexts:
        prompt = prompt_ids(tokenizer, context)
        capacity = context + 8
        modes = {}
        for mode in MODES:
            runner = new_runner(model, capacity, mode, group_size)
            before = device_memory(device)
            started = time.perf_counter_ns()
            step = Step('profile', 'prefill', prompt, tuple(range(context)),
                        tuple(range(context)), tuple(range(context)))
            runner.forward_batch((step,))
            if str(device).startswith('npu'):
                torch.npu.synchronize(device)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            after = device_memory(device)
            stats = runner.cache.stats_snapshot()
            modes[mode] = dict(cache_bytes=runner.cache.memory_bytes(),
                                cache_stats=stats, device_before=before,
                                device_after=after, prefill_ms=elapsed,
                                linear_state_bytes=sum(t.numel()*t.element_size()
                                                       for pair in runner.cache.linear_states.values()
                                                       for t in pair))
            runner.release('profile')
        rows.append(dict(context=context, capacity=capacity, modes=modes))
    report = dict(model=Path(model_directory).name, device=device, contexts=list(contexts),
                  group_size=group_size, modes=list(MODES), rows=rows,
                  scope='storage and eager cache timing; allocated/reserved are framework statistics',
                  execution_passed=True, numerical_passed=None, quality_passed=None)
    if output:
        output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True); parser.add_argument('--device', default='npu:0')
    parser.add_argument('--contexts', default='128,512,2048'); parser.add_argument('--group-size', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.device, tuple(int(x) for x in args.contexts.split(',')), args.group_size, args.output)
    print(json.dumps(result, ensure_ascii=False))
