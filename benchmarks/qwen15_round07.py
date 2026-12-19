"""MOE-031 fair single-device Qwen1.5-MoE baseline."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch
from transformers import AutoTokenizer
from minideepinfer import BatchEngine
from minideepinfer.model_runner import ModelRunner


def p95(values):
    if len(values) < 2:
        return values[0] if values else None
    return quantiles(values, n=100, method="inclusive")[94]


def metrics(rows, total_seconds):
    delivery = {}
    for row in rows:
        for output in row["outputs"]:
            if output["token_id"] is not None:
                delivery.setdefault(output["request_id"], []).append(row["elapsed_ms"])
    ttft = [times[0] for times in delivery.values() if times]
    itl = [b - a for times in delivery.values() for a, b in zip(times, times[1:])]
    tokens = sum(len(times) for times in delivery.values())
    return dict(ttft_p50=median(ttft) if ttft else None, ttft_p95=p95(ttft),
                itl_p50=median(itl) if itl else None, itl_p95=p95(itl),
                output_tokens=tokens, global_tokens_per_s=tokens / total_seconds)


def run_case(runner, case, prompts, max_new_tokens, warmup=False):
    engine = BatchEngine(runner, case["capacity"], 4, case["budget"], case["chunked"])
    requests = [engine.submit(prompts[key], max_new_tokens, None) for key in case["requests"]]
    runner.synchronize()
    started = perf_counter()
    observed = []
    while any(request.finish_reason is None for request in requests):
        outputs = engine.step()
        runner.synchronize()
        observed.append(dict(elapsed_ms=(perf_counter() - started) * 1000,
                             outputs=[dict(request_id=o.request_id, phase=o.phase,
                                           token_id=o.token_id, finish_reason=o.finish_reason)
                                      for o in outputs]))
    elapsed = perf_counter() - started
    return dict(name=case["name"], capacity=case["capacity"], warmup=warmup, seconds=elapsed, rounds=observed,
                requests=[dict(key=key, output_ids=list(request.output_ids),
                               finish_reason=request.finish_reason)
                          for key, request in zip(case["requests"], requests)],
                free_slots=engine.cache.free_count, live_prefixes=len(runner._prefixes),
                **metrics(observed, elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-file", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    runner = ModelRunner.from_pretrained(args.model, "npu:0", torch.bfloat16, 1024)
    warmup = [run_case(runner, case, manifest["prompts"], case["max_new_tokens"], True) for case in manifest["cases"]]
    measured = []
    for repeat in range(args.repeats):
        for case in manifest["cases"]:
            row = run_case(runner, case, manifest["prompts"], case["max_new_tokens"])
            row["repeat"] = repeat
            measured.append(row)
    summary = {}
    for case in manifest["cases"]:
        rows = [row for row in measured if row["name"] == case["name"]]
        summary[case["name"]] = dict(
            repeats=len(rows), seconds_median=median(r["seconds"] for r in rows),
            global_tokens_per_s_median=median(r["global_tokens_per_s"] for r in rows),
            ttft_p50_median=median(r["ttft_p50"] for r in rows),
            ttft_p95_median=median(r["ttft_p95"] for r in rows),
            itl_p50_median=median(r["itl_p50"] for r in rows if r["itl_p50"] is not None),
            itl_p95_median=median(r["itl_p95"] for r in rows if r["itl_p95"] is not None),
            all_cleanup=all(r["free_slots"] == r["capacity"] and r["live_prefixes"] == 0 for r in rows),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    expected = {}
    for row in measured:
        for request in row["requests"]:
            expected.setdefault(request["key"], request["output_ids"])
    torch.save({"prompts": manifest["prompts"], "expected_sequences": expected}, args.reference_file)
    args.output.write_text(json.dumps(dict(mode="single_device", model=args.model, device="npu:0",
        dtype="bfloat16", repeats=args.repeats, manifest=manifest, warmup=warmup,
        measured=measured, summary=summary, reference_file=str(args.reference_file),
        peak_allocated=torch.npu.max_memory_allocated(),
        torch=torch.__version__, transformers=__import__("transformers").__version__),
        ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
