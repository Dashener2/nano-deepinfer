"""Compare independent, packed and chunked real-weight greedy requests."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer
from minideepinfer import BatchEngine
from minideepinfer.model_runner import ModelRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = ['The capital of France is', 'def fibonacci(n):']
    inputs = [tokenizer.encode(text) for text in prompts]
    runner = ModelRunner.from_pretrained(args.model, 'npu:0', torch.bfloat16, 128)
    rows = []
    for selected, budget in [([0], 32), ([1], 32), ([0, 1], 32), ([0, 1], 3)]:
        engine = BatchEngine(runner, 128, 2, budget, budget == 3)
        requests = [engine.submit(inputs[i], 16, tokenizer.eos_token_id) for i in selected]
        rounds = []
        runner.synchronize()
        start = perf_counter()
        while any(r.finish_reason is None for r in requests):
            rounds.append([dict(phase=s.phase, token_id=s.token_id) for s in engine.step()])
        runner.synchronize()
        elapsed = perf_counter() - start
        ids = [r.output_ids for r in requests]
        rows.append(dict(selected=selected, budget=budget, seconds=elapsed, rounds=rounds,
                         ids=ids, text=[tokenizer.decode(tokens) for tokens in ids],
                         finish=[r.finish_reason for r in requests], free_slots=engine.cache.free_count,
                         live_prefixes=len(runner._prefixes), tokens_per_s=sum(map(len, ids))/elapsed))
    expected = [r['ids'][0] for r in rows[:2]]
    mixed = any({s['phase'] for s in steps} == {'prefill', 'decode'} for steps in rows[-1]['rounds'])
    passed = (mixed and all(r['ids'] == expected for r in rows[2:]) and
              all(r['free_slots'] == 128 and r['live_prefixes'] == 0 for r in rows))
    args.output.write_text(json.dumps(dict(passed=passed, mixed=mixed, prompts=prompts, inputs=inputs,
                                          peak_allocated=torch.npu.max_memory_allocated(), runs=rows), indent=2)+'\n')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
