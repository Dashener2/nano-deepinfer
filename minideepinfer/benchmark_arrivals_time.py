"""Time-driven arrivals: shared workload, original vs round-robin prefill."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import time
from time import perf_counter_ns

CORPUS = (
    "A fixed arrival benchmark records when a request was scheduled, when it "
    "entered the queue, when it obtained cache resources, and when its first "
    "token was committed. A long prefill must not hide the waiting time of a "
    "short request that arrived during that step. "
)

SPEC = (
    dict(name="B", prompt_tokens=12, max_new_tokens=24, arrival_ms=0),
    dict(name="A", prompt_tokens=160, max_new_tokens=12, arrival_ms=200),
    dict(name="C", prompt_tokens=16, max_new_tokens=20, arrival_ms=450),
    dict(name="D", prompt_tokens=8, max_new_tokens=16, arrival_ms=800),
    dict(name="E", prompt_tokens=96, max_new_tokens=12, arrival_ms=1100),
)


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def build_workload(tokenizer):
    return [dict(entry, prompt_ids=list(prompt_ids(tokenizer, entry["prompt_tokens"])))
            for entry in SPEC]


def validate_workload(workload):
    if not workload:
        raise ValueError("provide at least one request")
    names = [entry["name"] for entry in workload]
    if len(set(names)) != len(names):
        raise ValueError("request names must be unique")
    for entry in workload:
        if (type(entry["arrival_ms"]) not in (int, float) or entry["arrival_ms"] < 0
                or type(entry["max_new_tokens"]) is not int or entry["max_new_tokens"] < 1
                or not entry["prompt_ids"]
                or any(type(token) is not int or token < 0 for token in entry["prompt_ids"])):
            raise ValueError("invalid request in workload")
    return sorted(workload, key=lambda entry: (entry["arrival_ms"], entry["name"]))


def drive_time(runner, workload, *, capacity, max_num_seqs, token_budget,
               chunked_prefill, prefill_policy="fifo", clock=perf_counter_ns,
               sleep=time.sleep):
    """Run one workload with scheduled arrival timestamps and shared accounting."""
    from .batch_engine import BatchEngine
    from .engine import Status

    pending = validate_workload(workload)
    if type(token_budget) is not int or token_budget < max_num_seqs:
        raise ValueError("token budget must be an integer >= max_num_seqs")
    engine = BatchEngine(runner, capacity, max_num_seqs, token_budget, chunked_prefill,
                         prefill_policy=prefill_policy)
    records, rounds, captured = {}, [], []
    original_run_batch = runner.run_batch
    batch_start = [None]

    def capture(steps):
        stamp = clock()
        batch_start[0] = stamp
        captured.append(tuple(steps))
        for step in steps:
            record = records[step.request_id]
            if record["admit_ns"] is None:
                record["admit_ns"] = stamp
                record["admit_round"] = completed
        return original_run_batch(steps)

    runner.run_batch = capture
    start_ns = clock()
    completed = 0

    def active():
        return any(record["request"].status in (Status.WAITING, Status.RUNNING)
                   for record in records.values())

    try:
        while pending or active():
            now = clock()
            due = [entry for entry in pending
                   if start_ns + entry["arrival_ms"] * 1e6 <= now]
            for entry in due:
                pending.remove(entry)
                stamp = clock()
                request = engine.submit(entry["prompt_ids"], entry["max_new_tokens"])
                records[request.request_id] = dict(
                    name=entry["name"], scheduled_ns=start_ns + entry["arrival_ms"] * 1e6,
                    enqueue_ns=stamp, enqueue_round=completed, admit_ns=None,
                    admit_round=None, commit_ns=[], finish_ns=None,
                    prompt_tokens=len(entry["prompt_ids"]), request=request)
            if not due and pending and not active():
                target = start_ns + pending[0]["arrival_ms"] * 1e6
                delay = (target - clock()) / 1e9
                if delay > 0:
                    sleep(delay)
                continue
            captured.clear()
            batch_start[0] = None
            step_start = clock()
            outputs = engine.step()
            ended = clock()
            if not outputs:
                if pending and not active():
                    continue
                raise RuntimeError("waiting requests cannot be admitted")
            if len(captured) != 1:
                raise RuntimeError("one engine step must issue exactly one batch")
            steps = captured[0]
            schedule_ms = ((batch_start[0] - step_start) / 1e6
                           if batch_start[0] is not None else None)
            for output in outputs:
                record = records[output.request_id]
                if output.token_id is not None:
                    record["commit_ns"].append(ended)
                if output.finish_reason is not None and record["finish_ns"] is None:
                    record["finish_ns"] = ended
            rounds.append(dict(
                index=completed, wall_ms=(ended - step_start) / 1e6, schedule_ms=schedule_ms,
                prefill_tokens=sum(len(step.input_ids) for step in steps if step.phase == "prefill"),
                decode_tokens=sum(len(step.input_ids) for step in steps if step.phase == "decode"),
                steps=[dict(request=records[step.request_id]["name"], phase=step.phase,
                            input_tokens=len(step.input_ids),
                            positions=[step.positions[0], step.positions[-1]],
                            last_prompt_chunk=step.is_last_prompt_chunk) for step in steps],
                tokens={records[output.request_id]["name"]: output.token_id for output in outputs
                        if output.token_id is not None},
                waiting=len(engine._waiting), running=len(engine._running),
                free_slots=engine.cache.free_count,
            ))
            completed += 1
    finally:
        runner.run_batch = original_run_batch

    end_ns = clock()
    if any(record["admit_ns"] is None or not record["commit_ns"] for record in records.values()):
        raise RuntimeError("a request never received a plan or output")
    names_in_round = [{step["request"] for step in row["steps"]} for row in rounds]
    requests = {}
    for record in records.values():
        scheduled = record["scheduled_ns"]
        times = record["commit_ns"]
        requests[record["name"]] = dict(
            prompt_tokens=record["prompt_tokens"],
            scheduled_arrival_ms=(scheduled - start_ns) / 1e6,
            enqueue_ms=(record["enqueue_ns"] - scheduled) / 1e6,
            admit_ms=(record["admit_ns"] - scheduled) / 1e6,
            queue_wait_ms=(record["admit_ns"] - record["enqueue_ns"]) / 1e6,
            wait_rounds=record["admit_round"] - record["enqueue_round"],
            ttft_ms=(times[0] - scheduled) / 1e6,
            e2e_ms=(times[-1] - scheduled) / 1e6,
            itl_ms=[(b - a) / 1e6 for a, b in zip(times, times[1:])],
            max_itl_ms=max(((b - a) / 1e6 for a, b in zip(times, times[1:])), default=0.0),
            output_tokens=len(times), finish=record["request"].finish_reason,
            short=record["prompt_tokens"] < 64,
            max_stall_rounds=max_stall(names_in_round, record["name"]),
        )
    elapsed_ms = (end_ns - start_ns) / 1e6
    total_tokens = sum(row["output_tokens"] for row in requests.values())
    clean = (engine.cache.free_count == capacity
             and not getattr(runner, "_prefixes", {})
             and not getattr(getattr(runner, "cache", None), "linear_states", {}))
    lengths_ok = all(record["request"].finish_reason == "length"
                     and len(record["request"].output_ids) == record["request"].max_new_tokens
                     for record in records.values())
    return dict(
        policy=prefill_policy, token_budget=token_budget, chunked_prefill=chunked_prefill,
        max_num_seqs=max_num_seqs, capacity=capacity, elapsed_ms=elapsed_ms,
        output_tokens=total_tokens, output_tokens_per_s=total_tokens * 1000 / elapsed_ms,
        forward_calls=len(rounds), mixed_rounds=sum(
            1 for row in rounds if row["prefill_tokens"] and row["decode_tokens"]),
        requests=requests, outputs={record["name"]: list(record["request"].output_ids)
                                    for record in records.values()},
        finish_reasons={record["name"]: record["request"].finish_reason
                        for record in records.values()},
        rounds=rounds, free_slots=engine.cache.free_count, clean=clean,
        lengths_ok=lengths_ok,
        max_schedule_ms=max((row["schedule_ms"] for row in rounds
                             if row["schedule_ms"] is not None), default=0.0),
        total_schedule_ms=sum(row["schedule_ms"] for row in rounds
                              if row["schedule_ms"] is not None),
    )


def max_stall(names_in_round, name):
    present = [index for index, names in enumerate(names_in_round) if name in names]
    if not present:
        return 0
    longest = current = 0
    for index in range(present[0], present[-1] + 1):
        if name in names_in_round[index]:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def summarize(trials, policy):
    group = [trial for trial in trials if trial["policy"] == policy]
    if not group:
        return {}
    def values(field, short=None):
        return [row[field] for trial in group for row in trial["requests"].values()
                if short is None or row["short"] == short]
    return dict(
        trials=len(group),
        median_elapsed_ms=median(trial["elapsed_ms"] for trial in group),
        median_output_tokens_per_s=median(trial["output_tokens_per_s"] for trial in group),
        median_ttft_ms=median(values("ttft_ms")),
        max_ttft_ms=max(values("ttft_ms")),
        median_short_ttft_ms=median(values("ttft_ms", True)) if values("ttft_ms", True) else None,
        max_short_ttft_ms=max(values("ttft_ms", True)) if values("ttft_ms", True) else None,
        median_long_ttft_ms=median(values("ttft_ms", False)) if values("ttft_ms", False) else None,
        max_long_ttft_ms=max(values("ttft_ms", False)) if values("ttft_ms", False) else None,
        max_enqueue_ms=max(values("enqueue_ms")),
        median_queue_wait_ms=median(values("queue_wait_ms")),
        max_queue_wait_ms=max(values("queue_wait_ms")),
        median_max_itl_ms=median(row["max_itl_ms"] for trial in group
                                 for row in trial["requests"].values()),
        max_itl_ms=max(values("max_itl_ms")),
        median_wait_rounds=median(values("wait_rounds")),
        max_wait_rounds=max(values("wait_rounds")),
        median_max_stall_rounds=median(values("max_stall_rounds")),
        max_stall_rounds=max(values("max_stall_rounds")),
        median_forward_calls=median(trial["forward_calls"] for trial in group),
        median_mixed_rounds=median(trial["mixed_rounds"] for trial in group),
        median_schedule_ms=median(trial["total_schedule_ms"] for trial in group),
        max_schedule_ms=max(trial["max_schedule_ms"] for trial in group),
    )


def run(model_directory, device="npu:0", repeats=3, policies=("fifo", "round_robin"),
        output=None, workload_path=None, workload_out=None,
        capacity=512, max_num_seqs=3, token_budget=16):
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("repeats must be between 1 and 5")
    if len(set(policies)) != len(policies) or any(
            policy not in ("fifo", "round_robin") for policy in policies):
        raise ValueError("policies must be fifo and/or round_robin")
    import torch
    from transformers import AutoTokenizer
    from .model_runner import ModelRunner

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    if workload_path:
        data = json.loads(Path(workload_path).read_text(encoding="utf-8"))
        workload = data["requests"] if isinstance(data, dict) else data
    else:
        workload = build_workload(tokenizer)
    workload = validate_workload(workload)
    if workload_out:
        path = Path(workload_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(model=Path(model_directory).name, requests=workload),
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    budget = token_budget
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32, capacity).model
    if device.startswith("npu"):
        torch.npu.synchronize(device)
    warm = ModelRunner(model, capacity)
    warm_engine = __import__("minideepinfer.batch_engine", fromlist=["BatchEngine"]).BatchEngine(
        warm, capacity, 1, 8, True)
    warm_engine.submit(tuple(workload[0]["prompt_ids"][:8]), 1)
    list(warm_engine.run())

    trials = []
    for repeat in range(repeats):
        order = tuple(policies) if repeat % 2 == 0 else tuple(reversed(policies))
        for policy in order:
            runner = ModelRunner(model, capacity)
            trial = drive_time(runner, workload, capacity=capacity, max_num_seqs=max_num_seqs,
                               token_budget=budget, chunked_prefill=True,
                               prefill_policy=policy)
            trial.update(repeat=repeat)
            trials.append(trial)
    baseline = next((trial for trial in trials if trial["policy"] == "fifo"), None)
    for trial in trials:
        trial["outputs_match_fifo"] = (baseline is None or trial["outputs"] == baseline["outputs"])
    checks = dict(
        driver_completed=all(trial["lengths_ok"] for trial in trials),
        resources_clean=all(trial["clean"] for trial in trials),
        outputs_match_fifo=all(trial["outputs_match_fifo"] for trial in trials),
        numerical_logits="not_run",
    )
    report = dict(
        model=Path(model_directory).name, device=device, dtype="float32",
        python=platform.python_version(), torch=torch.__version__,
        repeats=repeats, capacity=capacity, max_num_seqs=max_num_seqs,
        token_budget=budget, chunked_prefill=True, eos_disabled=True,
        workload=workload,
        scope="fixed-time offline arrivals on one process; time.sleep models idle gaps; "
              "requests arriving during a step are enqueued after it but keep their scheduled "
              "timestamp; greedy FP32; no HTTP, p99 or numerical-logit claim",
        checks=checks, trials=trials,
        summary={policy: summarize(trials, policy) for policy in policies},
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
            ("benchmark_arrivals_time.py", "batch_engine.py", "model_runner.py",
             "planning.py", "engine.py", "kv_cache.py", "hybrid_cache.py", "tensor_cache.py",
             "models/qwen3_5.py", "models/qwen2.py")},
    )
    if device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    report["mechanical_passed"] = checks["driver_completed"] and checks["resources_clean"]
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".partial")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policies", default="fifo,round_robin")
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--workload-out", type=Path)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=3)
    parser.add_argument("--token-budget", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("outputs/arrivals-time.json"))
    args = parser.parse_args()
    policies = tuple(value for value in args.policies.split(",") if value)
    report = run(args.model, args.device, args.repeats, policies, args.output,
                 args.workload, args.workload_out, args.capacity,
                 args.max_num_seqs, args.token_budget)
    for policy, row in report["summary"].items():
        print(f"{policy}: short TTFT {row['median_short_ttft_ms']:.1f} / {row['max_short_ttft_ms']:.1f} ms; "
              f"long TTFT {row['median_long_ttft_ms']:.1f} / {row['max_long_ttft_ms']:.1f} ms; "
              f"max ITL {row['max_itl_ms']:.1f} ms; throughput {row['median_output_tokens_per_s']:.1f} tok/s; "
              f"forwards {row['median_forward_calls']:.0f}; schedule {row['median_schedule_ms']:.1f} ms")
    print(f"mechanical_passed={report['mechanical_passed']}; outputs_match_fifo="
          f"{report['checks']['outputs_match_fifo']}; numerical_logits={report['checks']['numerical_logits']}")


if __name__ == "__main__":
    main()
