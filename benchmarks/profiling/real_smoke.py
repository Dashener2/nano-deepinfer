"""Short real Qwen3.5 run for PROF-001 mode comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .core import ProfileConfig, Profiler


def run(model_dir, device, mode, output):
    from transformers import AutoTokenizer
    from minideepinfer.engine import Request
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.pd_runtime import prefill_request
    from minideepinfer.planning import plan_step

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt = tuple(tokenizer.encode(
        "A profiling smoke test checks prefill, decode and resource cleanup.",
        add_special_tokens=False))
    max_new = 8
    capacity = len(prompt) + max_new
    profiler = Profiler(ProfileConfig(mode=mode, output_dir=str(Path(output).parent),
                                     run_id=Path(output).stem, case_id="qwen35-prof001",
                                     repeat=0, device=device, warmup=1),
                       metadata=dict(model=Path(model_dir).name, device=device,
                                     dtype="float32", prompt_tokens=len(prompt),
                                     max_new_tokens=max_new, compute="greedy"))
    runner = ModelRunner.from_pretrained(model_dir, device, torch.float32, capacity)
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
                    logits = runner.forward_batch((step,))[0][-1]
                    token = int(logits.argmax().item())
                    request.num_cached_tokens += 1
                    request.output_ids.append(token)
                    runner.synchronize()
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
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    report_path = profiler.write(output)
    report = profiler.report()
    report.update(status=status, output_tokens=tokens, elapsed_ms=elapsed_ms,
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.device, args.mode, args.output)
    print(json.dumps({key: result[key] for key in ("status", "mode", "elapsed_ms", "clean", "output_tokens")}))
