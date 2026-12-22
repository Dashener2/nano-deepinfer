"""BENCH-002F final independent Decode and mixed-load pairings."""

import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from benchmarks.bench_002c import drive_round, fixed_tokens
from benchmarks.bench_002d import workload
from benchmarks.metrics import percentile


def pure_workload():
    return [
        dict(name=f"decode{i}", prompt_ids=fixed_tokens(8, 100 + i), max_new_tokens=65, arrival_round=0)
        for i in range(3)
    ]


def run_trial(model, work, mode, *, mixed=False):
    from minideepinfer.model_runner import ModelRunner

    runner = ModelRunner(model, 512)
    with gdn_mode(mode):
        return drive_round(runner, work, chunked_prefill=mixed)


@contextmanager
def gdn_mode(mode):
    if mode not in ("G0", "G1"):
        raise ValueError(mode)
    key = "QWEN35_GDN_BATCHED"
    old = os.environ.get(key)
    try:
        os.environ[key] = "1" if mode == "G1" else "0"
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def steady_rate(row):
    deliveries = [r["delivery_ms"] for r in row["requests"].values()]
    first = deliveries[0]
    if len(first) != 65 or any(t != first for t in deliveries):
        raise ValueError("expected synchronous 65-token deliveries")
    return len(deliveries) * 64000 / (first[-1] - first[0])


def pure_trial(model, mode):
    row = run_trial(model, pure_workload(), mode, mixed=False)
    intervals = {k: v["itl_ms"] for k, v in row["requests"].items()}
    return dict(
        mode=mode,
        output_tokens=row["output_tokens"],
        elapsed_ms=row["elapsed_ms"],
        tok_s=steady_rate(row),
        full_tok_s=row["output_tokens_per_s"],
        requests=row["requests"],
        rounds=row["rounds"],
        p95={k: percentile(v, 0.95) for k, v in intervals.items()},
        max={k: max(v) for k, v in intervals.items()},
        intervals=intervals,
        outputs=row["outputs"],
        clean=row["clean"],
        lengths_ok=row["lengths_ok"],
        forward_calls=row["forward_calls"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="npu:1")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    import torch

    from minideepinfer.model_runner import ModelRunner

    torch.set_num_threads(1)
    model = ModelRunner.from_pretrained(a.model, a.device, torch.float32, 512).model
    for _ in range(a.warmup):
        for mode in ("G0", "G1"):
            run_trial(model, pure_workload() if not a.mixed else workload(3), mode, mixed=a.mixed)
    trials = []
    for i in range(a.repeats):
        order = ("G0", "G1") if i % 2 == 0 else ("G1", "G0")
        for mode in order:
            trials.append(
                pure_trial(model, mode)
                if not a.mixed
                else dict(mode=mode, **run_trial(model, workload(3), mode, mixed=True))
            )
    report = dict(
        bench="BENCH-002F",
        mode="pure_decode" if not a.mixed else "mixed",
        device=a.device,
        dtype="float32",
        workload=pure_workload() if not a.mixed else workload(3),
        workload_sha256=hashlib.sha256(
            json.dumps(pure_workload() if not a.mixed else workload(3), sort_keys=True).encode()
        ).hexdigest(),
        warmup=a.warmup,
        repeats=a.repeats,
        trials=trials,
        source="benchmarks/bench_002f.py",
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print([(t["mode"], t.get("tok_s"), t.get("p95")) for t in trials])


if __name__ == "__main__":
    main()
