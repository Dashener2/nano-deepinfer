"""Short real Qwen3.5 run for PROF-001 mode comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .core import ProfileConfig, Profiler


def run(model_dir, device, mode, output, prompt_tokens=13, max_new=8, warmup=1, decode_api="item"):
    from transformers import AutoTokenizer
    from minideepinfer.engine import Request
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.pd_runtime import prefill_request
    from minideepinfer.planning import plan_step

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base = tokenizer.encode(
        "A profiling smoke test checks prefill, decode and resource cleanup.",
        add_special_tokens=False)
    prompt = tuple((base * ((prompt_tokens + len(base)-1)//len(base)))[:prompt_tokens])
    capacity = len(prompt) + max_new
    profiler = Profiler(ProfileConfig(mode=mode, output_dir=str(Path(output).parent),
                                     run_id=Path(output).stem, case_id="qwen35-prof001",
                                     repeat=0, device=device, warmup=1),
                       metadata=dict(model=Path(model_dir).name, device=device,
                                     dtype="float32", prompt_tokens=len(prompt),
                                     max_new_tokens=max_new, compute="greedy"))
    runner = ModelRunner.from_pretrained(model_dir, device, torch.float32, capacity)
    warm_runner = ModelRunner(runner.model, capacity)
    warm_slots = tuple(range(min(8, len(prompt))))
    warm_req = Request("warm", prompt[:len(warm_slots)], 1, None)
    warm_plan = plan_step(warm_req, warm_slots, 0, len(warm_slots))
    warm_begin = time.perf_counter_ns()
    for _ in range(warmup):
        warm_runner.forward_batch((warm_plan,))
        warm_runner.synchronize()
    warmup_ms = (time.perf_counter_ns() - warm_begin) / 1e6
    warm_runner.release("warm")
    del warm_runner
    pool = SlotPool(capacity)
    slots = pool.reserve("prof", capacity)
    request = Request("prof", prompt, max_new, None)
    began = time.perf_counter_ns()
    tokens = []
    try:
        with profiler:
            with profiler.stage("prefill", request_id="prof", round_id=0,
                                input_tokens=len(prompt)):
                request, first, _ = prefill_request(runner, request, slots, budget=32)
                tokens.append(first)
            for index in range(max_new - 1):
                with profiler.stage("decode", request_id="prof", round_id=index + 1,
                                    input_tokens=1):
                    step = plan_step(request, slots, request.num_cached_tokens, 1,
                                     request.output_ids[-1])
                    if decode_api == "run_batch":
                        token = runner.run_batch((step,))[0]
                    else:
                        logits = runner.forward_batch((step,))[0][-1]
                        token = int(logits.argmax().item())
                        runner.synchronize()
                    request.num_cached_tokens += 1
                    request.output_ids.append(token)
                    tokens.append(token)
            profiler.mark("commit", request_id="prof", round_id=max_new)
        runner.synchronize()
        status = "passed"
    except Exception as error:
        status = "failed"
        profiler.metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        runner.release("prof")
        pool.release("prof")
    service_end = time.perf_counter_ns()
    elapsed_ms = (service_end - began) / 1e6
    intervals = [(e['host_start_ns'], e['host_end_ns']) for e in profiler.events
                 if e['stage'] in ('prefill','decode')]
    phase_sum_ms = sum((end-start)/1e6 for start,end in intervals)
    union_ns = sum(end-start for start,end in sorted(intervals)
                   if not intervals or True)
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    phase_union_ms = sum(end-start for start,end in merged)/1e6
    report_path = profiler.write(output)
    report = profiler.report()
    report.update(status=status, output_tokens=tokens, elapsed_ms=elapsed_ms,
                  service_elapsed_ms=elapsed_ms, phase_sum_ms=phase_sum_ms,
                  phase_union_ms=phase_union_ms, service_start_ns=began,
                  service_end_ns=service_end,
                  warmup_runs=warmup, warmup_ms=warmup_ms, decode_api=decode_api,
                  clean=(pool.free_count == capacity and not runner._prefixes
                         and not runner.cache.linear_states),
                  output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                  report_path=str(report_path))
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="npu:4")
    parser.add_argument("--mode", choices=("off", "light", "timeline"), required=True)
    parser.add_argument('--prompt-tokens', type=int, default=13)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--decode-api', choices=('item', 'run_batch'), default='item')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.device, args.mode, args.output,
                 args.prompt_tokens, args.max_new_tokens, args.warmup, args.decode_api)
    print(json.dumps({key: result[key] for key in ("status", "mode", "elapsed_ms", "clean", "output_tokens")}))
