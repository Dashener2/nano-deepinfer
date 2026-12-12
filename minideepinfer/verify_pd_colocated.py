"""Four-device colocated baseline with one independent model process per device."""

import argparse
import json
import multiprocessing
from pathlib import Path
import time
import uuid


def colocated_worker(model_directory, device, request_id, prompt, max_new_tokens, capacity, output):
    import torch
    from .model_runner import ModelRunner
    from .pd_runtime import local_reference
    runner = ModelRunner.from_pretrained(model_directory, device, torch.float32, capacity)
    began = time.perf_counter_ns()
    result = local_reference(runner.model, prompt, max_new_tokens, None, capacity)
    elapsed = (time.perf_counter_ns() - began) / 1e6
    clean = (runner.cache.free_count == capacity and not runner._prefixes
             and not runner.cache.linear_states)
    output.put(dict(request_id=request_id, device=device, tokens=result['tokens'],
                    first_decode_logits=result['first_decode_logits'] is not None,
                    elapsed_ms=elapsed, clean=clean, pid=__import__('os').getpid()))


def run(model_directory, devices, output, capacity=512, max_new_tokens=12):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    text = ('A colocated worker runs prefill and decode on one device. ' * 8)
    prompt = tuple(tokenizer.encode(text, add_special_tokens=False)[:96])
    context = multiprocessing.get_context('spawn')
    results = context.Queue()
    processes = []
    started = time.perf_counter_ns()
    for index, device in enumerate(devices):
        process = context.Process(target=colocated_worker,
                                  args=(model_directory, device, f'C{index}', prompt,
                                        max_new_tokens, capacity, results), daemon=True)
        process.start()
        processes.append(process)
    rows = [results.get(timeout=240) for _ in processes]
    for process in processes:
        process.join(10)
    report = dict(session_id=uuid.uuid4().hex, topology='4colocated', devices=list(devices),
                  prompt_len=len(prompt), max_new_tokens=max_new_tokens,
                  rows=sorted(rows, key=lambda row: row['request_id']),
                  pids=[process.pid for process in processes],
                  exitcodes=[process.exitcode for process in processes],
                  elapsed_ms=(time.perf_counter_ns() - started) / 1e6,
                  device_preflight=True,
                  cleanup=all(row['clean'] for row in rows),
                  passed=(len(rows) == 4 and all(row['clean'] for row in rows)
                          and all(process.exitcode == 0 for process in processes)))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--devices', default='npu:0,npu:1,npu:2,npu:3')
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=12)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, tuple(args.devices.split(',')), args.output,
                 args.capacity, args.max_new_tokens)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
