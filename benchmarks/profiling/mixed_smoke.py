"""Short mixed-prefill/decode replay with request/round profiler stages."""

import argparse
import json
from pathlib import Path
import time

import torch

from .core import ProfileConfig, Profiler


class TimedRunner:
    def __init__(self, inner, profiler):
        self.inner = inner
        self.profiler = profiler
        self.round = 0

    def run_batch(self, steps):
        prefill = sum(len(step.input_ids) for step in steps if step.phase == "prefill")
        decode = sum(len(step.input_ids) for step in steps if step.phase == "decode")
        request_ids = [step.request_id for step in steps]
        try:
            with self.profiler.stage(
                    "run_batch", round_id=self.round, request_ids=request_ids,
                    input_tokens=prefill + decode, prefill_tokens=prefill,
                    decode_tokens=decode, mixed=bool(prefill and decode)):
                return self.inner.run_batch(steps)
        finally:
            self.round += 1

    def __getattr__(self, name):
        return getattr(self.inner, name)


def run(model_dir, device, workload_path, output, policy, count=6, mode="light"):
    from transformers import AutoTokenizer
    from minideepinfer.benchmark_arrivals_time import drive_time, validate_workload
    from minideepinfer.model_runner import ModelRunner

    raw = json.loads(Path(workload_path).read_text())
    workload = validate_workload(raw["requests"][:count])
    capacity, budget, max_num_seqs = 512, 16, 3
    profiler = Profiler(ProfileConfig(mode=mode, output_dir=str(Path(output).parent),
                                     run_id=Path(output).stem, case_id="mixed-azure",
                                     device=device, repeat=0),
                        metadata=dict(model=Path(model_dir).name, workload=str(workload_path),
                                      workload_sha256=raw.get("workload_content_sha256"),
                                      requests=len(workload), policy=policy,
                                      capacity=capacity, token_budget=budget,
                                      max_num_seqs=max_num_seqs, dtype="float32"))
    model = ModelRunner.from_pretrained(model_dir, device, torch.float32, capacity).model
    runner = ModelRunner(model, capacity)
    timed = TimedRunner(runner, profiler)
    began = time.perf_counter_ns()
    with profiler:
        trial = drive_time(timed, workload, capacity=capacity, max_num_seqs=max_num_seqs,
                           token_budget=budget, chunked_prefill=True, prefill_policy=policy)
        profiler.mark("complete", round_id=timed.round, output_tokens=trial["output_tokens"])
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    events = profiler.events
    max_round = max((e.get("round_id", 0) for e in events), default=0)
    profiler.write(output)
    report = profiler.report()
    report.update(status="passed" if trial["clean"] and trial["lengths_ok"] else "failed",
                  policy=policy, elapsed_ms=elapsed_ms, trial=trial,
                  round_events=len([e for e in events if e["stage"] == "run_batch"]),
                  max_round=max_round, clean=trial["clean"], lengths_ok=trial["lengths_ok"])
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=("fifo", "round_robin"), default="fifo")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--mode", choices=("light", "timeline"), default="light")
    args = parser.parse_args()
    result = run(args.model, args.device, args.workload, args.output, args.policy, args.count, args.mode)
    print(json.dumps({key: result[key] for key in ("status", "policy", "elapsed_ms", "round_events", "clean", "lengths_ok")}))
