"""Compare chunked-prefill budgets with logical arrivals on the sync BatchEngine.

The upstream scheduler already mixes prefill and decode in one forward. This
driver keeps that implementation unchanged and observes it: requests are
submitted between steps, every plan and commit is timestamped, and the report
separates first-token latency from decode spacing.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

CORPUS = (
    "A KV cache stores keys and values from earlier tokens so later decoding can reuse them. "
    "Chunked prefill splits a long prompt into smaller pieces. "
    "A scheduler decides which requests run in each step. "
)

# Short first, so a decode is already running when the long prompt arrives.
WORKLOAD = (
    dict(name="B", prompt_tokens=12, max_new_tokens=24, arrival=0),
    dict(name="A", prompt_tokens=160, max_new_tokens=12, arrival=2),
    dict(name="C", prompt_tokens=48, max_new_tokens=16, arrival=8),
    dict(name="D", prompt_tokens=8, max_new_tokens=12, arrival=18),
)

VARIANTS = (
    dict(name="budget_8", token_budget=8, chunked_prefill=True),
    dict(name="budget_16", token_budget=16, chunked_prefill=True),
    dict(name="budget_32", token_budget=32, chunked_prefill=True),
    dict(name="whole_prompt", token_budget=512, chunked_prefill=False),
)


def prompt_ids(tokenizer, count, cache={}):
    """Slice a deterministic corpus to an exact token count."""
    if "ids" not in cache:
        cache["ids"] = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = cache["ids"]
    while len(ids) < count:
        ids = ids + cache["ids"]
    cache["ids"] = ids
    return tuple(ids[:count])


def workload_ids(tokenizer):
    return [dict(entry, prompt_ids=prompt_ids(tokenizer, entry["prompt_tokens"])) for entry in WORKLOAD]


def validate_workload(workload):
    if not workload:
        raise ValueError("provide at least one request")
    names = [entry["name"] for entry in workload]
    if len(set(names)) != len(names):
        raise ValueError("request names must be unique")
    for entry in workload:
        if (type(entry["arrival"]) is not int or entry["arrival"] < 0
                or type(entry["max_new_tokens"]) is not int or entry["max_new_tokens"] < 1
                or not entry["prompt_ids"]
                or any(type(token) is not int or token < 0 for token in entry["prompt_ids"])):
            raise ValueError("arrival and output limits must be nonnegative/positive integers")
    return sorted(workload, key=lambda entry: entry["arrival"])


def metrics(records, rounds, start_ns, end_ns):
    requests = {}
    for name, record in records.items():
        times = record["commit_ns"]
        if not times:
            raise ValueError(f"{name} produced no token")
        ttft = (times[0] - record["submit_ns"]) / 1e6
        e2e = (times[-1] - record["submit_ns"]) / 1e6
        requests[name] = dict(
            submit_round=record["submit_round"], first_token_round=record["first_token_round"],
            output_tokens=len(times), ttft_ms=ttft, e2e_ms=e2e,
            tpot_ms=(e2e - ttft) / (len(times) - 1) if len(times) > 1 else None,
            itl_ms=[(b - a) / 1e6 for a, b in zip(times, times[1:])],
        )
    elapsed_ms = (end_ns - start_ns) / 1e6
    return dict(
        elapsed_ms=elapsed_ms,
        output_tokens_per_s=sum(len(record["commit_ns"]) for record in records.values()) * 1000 / elapsed_ms,
        round_count=len(rounds), requests=requests,
    )


def drive(runner, workload, *, capacity, max_num_seqs, token_budget, chunked_prefill, clock=perf_counter_ns):
    """Submit arrivals between synchronous steps and record plans, commits and latency."""
    from .batch_engine import BatchEngine
    from .engine import Status

    pending = validate_workload(workload)
    if type(token_budget) is not int or token_budget < max_num_seqs:
        raise ValueError("token budget must be an integer >= max_num_seqs")
    engine = BatchEngine(runner, capacity, max_num_seqs, token_budget, chunked_prefill)
    records, rounds, batches = {}, [], []
    original_run_batch = runner.run_batch

    def capture(steps):
        batches.append(tuple(steps))
        return original_run_batch(steps)

    runner.run_batch = capture
    completed = 0
    start_ns = None
    try:
        while pending or any(record["request"].status in (Status.WAITING, Status.RUNNING)
                             for record in records.values()):
            while pending and pending[0]["arrival"] <= completed:
                entry = pending.pop(0)
                stamp = clock()
                if start_ns is None:
                    start_ns = stamp
                request = engine.submit(entry["prompt_ids"], entry["max_new_tokens"])
                records[request.request_id] = dict(
                    name=entry["name"], submit_ns=stamp, submit_round=completed,
                    commit_ns=[], first_token_round=None, request=request)
            if not pending and all(record["request"].status not in (Status.WAITING, Status.RUNNING)
                                   for record in records.values()):
                break
            batches.clear()
            began = clock()
            outputs = engine.step()
            ended = clock()
            if not outputs:
                if pending and not any(record["request"].status in (Status.WAITING, Status.RUNNING)
                                       for record in records.values()):
                    completed = pending[0]["arrival"]
                    continue
                raise RuntimeError("waiting requests cannot be admitted")
            if len(batches) != 1:
                raise RuntimeError("one engine step must issue exactly one batch")
            steps = batches[0]
            for output in outputs:
                record = records[output.request_id]
                if output.token_id is not None:
                    record["commit_ns"].append(ended)
                    if record["first_token_round"] is None:
                        record["first_token_round"] = completed
            rounds.append(dict(
                index=completed, wall_ms=(ended - began) / 1e6,
                input_tokens=sum(len(step.input_ids) for step in steps),
                prefill_tokens=sum(len(step.input_ids) for step in steps if step.phase == "prefill"),
                decode_tokens=sum(len(step.input_ids) for step in steps if step.phase == "decode"),
                steps=[dict(request=records[step.request_id]["name"], phase=step.phase,
                            input_tokens=len(step.input_ids),
                            positions=[step.positions[0], step.positions[-1]],
                            last_prompt_chunk=step.is_last_prompt_chunk) for step in steps],
                tokens={records[output.request_id]["name"]: output.token_id for output in outputs
                        if output.token_id is not None},
                free_slots=engine.cache.free_count, waiting=len(engine._waiting),
                running=len(engine._running),
            ))
            completed += 1
    finally:
        runner.run_batch = original_run_batch

    end_ns = clock()
    final = {record["name"]: dict(commit_ns=record["commit_ns"], submit_ns=record["submit_ns"],
                                  submit_round=record["submit_round"],
                                  first_token_round=record["first_token_round"])
             for record in records.values()}
    clean = (engine.cache.free_count == capacity
             and not getattr(runner, "_prefixes", {})
             and not getattr(getattr(runner, "cache", None), "linear_states", {}))
    lengths_ok = all(record["request"].finish_reason == "length"
                     and len(record["request"].output_ids) == record["request"].max_new_tokens
                     for record in records.values())
    mixed = sum(1 for row in rounds if row["prefill_tokens"] and row["decode_tokens"])
    return dict(
        token_budget=token_budget, chunked_prefill=chunked_prefill,
        max_num_seqs=max_num_seqs, capacity=capacity,
        **metrics(final, rounds, start_ns, end_ns),
        forward_calls=len(rounds), mixed_rounds=mixed,
        prefill_input_tokens=sum(row["prefill_tokens"] for row in rounds),
        decode_input_tokens=sum(row["decode_tokens"] for row in rounds),
        outputs={record["name"]: list(record["request"].output_ids) for record in records.values()},
        finish_reasons={record["name"]: record["request"].finish_reason for record in records.values()},
        free_slots=engine.cache.free_count, clean=clean, lengths_ok=lengths_ok,
        rounds=rounds,
    )


def compare_outputs(trials):
    """Token agreement against the whole-prompt variant, per request and position."""
    baseline = next(trial for trial in trials if not trial["chunked_prefill"])
    budgets = sorted({trial["token_budget"] for trial in trials if trial["chunked_prefill"]})
    rows = {}
    for name, expected in baseline["outputs"].items():
        row = {}
        for budget in budgets:
            group = [trial for trial in trials
                     if trial["chunked_prefill"] and trial["token_budget"] == budget]
            divergences = [next((i for i, (a, b) in enumerate(zip(expected, trial["outputs"][name]))
                                 if a != b), None) for trial in group]
            first = next((value for value in divergences if value is not None), None)
            row[budget] = dict(prefix_match=len(expected) if first is None else first,
                               first_divergence=first,
                               exact=all(trial["outputs"][name] == expected for trial in group),
                               repeats=len(group))
        rows[name] = row
    return rows


def summarize(trials):
    summary = {}
    for budget in sorted({trial["token_budget"] for trial in trials}):
        group = [trial for trial in trials if trial["token_budget"] == budget]
        def med(field):
            return median(trial["requests"][name][field] for trial in group for name in trial["requests"])
        summary[str(budget)] = dict(
            median_elapsed_ms=median(trial["elapsed_ms"] for trial in group),
            median_output_tokens_per_s=median(trial["output_tokens_per_s"] for trial in group),
            median_mean_ttft_ms=med("ttft_ms"), median_mean_tpot_ms=med("tpot_ms"),
            median_ttft_ms={name: median(trial["requests"][name]["ttft_ms"] for trial in group)
                            for name in group[0]["requests"]},
            median_itl_ms={name: median(value for trial in group
                                        for value in trial["requests"][name]["itl_ms"])
                           for name in group[0]["requests"]},
            median_max_itl_ms={name: median(max(trial["requests"][name]["itl_ms"]) for trial in group)
                               for name in group[0]["requests"]},
            median_forward_calls=median(trial["forward_calls"] for trial in group),
            median_mixed_rounds=median(trial["mixed_rounds"] for trial in group),
        )
    return summary


def run(model_directory=None, device="cpu", repeats=3, output=None):
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("repeats must be between 1 and 3")
    import torch
    from .model_runner import ModelRunner, select_device
    from .models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM

    torch.set_num_threads(1)
    load_start = perf_counter_ns()
    if model_directory:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
        workload = workload_ids(tokenizer)
        model = ModelRunner.from_pretrained(model_directory, device, torch.float32, 512).model
        name = Path(model_directory).name
        raw_corpus = CORPUS
    else:
        torch.manual_seed(2036)
        config = Qwen3_5Config(97, 32, 48, 4, 2, 1, 16, 2, 4, 8, 8,
                               ("linear_attention",) * 3 + ("full_attention",),
                               max_position_embeddings=512, partial_rotary_factor=0.5)
        model = Qwen3_5ForCausalLM(config).to(select_device(device)).eval()
        workload = [dict(entry, prompt_ids=tuple(2 + (i % 90) for i in range(entry["prompt_tokens"])))
                    for entry in WORKLOAD]
        name, raw_corpus = "tiny-random-Qwen3.5", None
    if str(next(model.parameters()).device).startswith("npu"):
        torch.npu.synchronize()
    sources = ("benchmark_schedule.py", "batch_engine.py", "model_runner.py", "planning.py",
               "engine.py", "kv_cache.py", "hybrid_cache.py", "tensor_cache.py",
               "models/qwen3_5.py", "models/qwen2.py")
    report = dict(
        model=name, device=device, dtype="float32", python=platform.python_version(),
        torch=torch.__version__, setup_model_and_tokenization_ms=(perf_counter_ns() - load_start) / 1e6,
        raw_corpus=raw_corpus, repeats=repeats, capacity=512, max_num_seqs=3,
        scope="offline pre-tokenized requests with logical round arrivals; batch commit timestamps "
              "after device synchronization, including same-batch peers and cleanup; no HTTP, "
              "tokenizer time, profiler or P99 claim",
        eos_disabled=True, workload=[dict(entry, prompt_ids=list(entry["prompt_ids"])) for entry in workload],
        variants=list(VARIANTS), trials=[], summary={}, output_agreement={},
        source_sha256={"minideepinfer/" + path: hashlib.sha256((Path(__file__).parent / path).read_bytes()).hexdigest()
                       for path in sources},
    )
    if device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    if model_directory:
        report["checkpoint_config_sha256"] = hashlib.sha256(
            (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    save(output, report)

    from .batch_engine import BatchEngine
    warmup = ModelRunner(model, 512)
    warmup_engine = BatchEngine(warmup, 512, 1, 8, True)
    warmup_engine.submit(tuple(workload[0]["prompt_ids"][:8]), 1)
    list(warmup_engine.run())
    if str(next(model.parameters()).device).startswith("npu"):
        torch.npu.synchronize()

    try:
        for repeat in range(repeats):
            for variant in VARIANTS:
                runner = ModelRunner(model, report["capacity"])
                trial = drive(runner, workload, capacity=report["capacity"],
                              max_num_seqs=report["max_num_seqs"],
                              token_budget=variant["token_budget"],
                              chunked_prefill=variant["chunked_prefill"])
                trial["repeat"] = repeat
                trial["variant"] = variant["name"]
                report["trials"].append(trial)
                save(output, report)
        report["summary"] = summarize(report["trials"])
        report["output_agreement"] = compare_outputs(report["trials"])
        report["passed"] = all(trial["clean"] and trial["lengths_ok"] and trial["mixed_rounds"] > 0
                               for trial in report["trials"])
        report["outputs_exact"] = all(
            row[budget]["exact"] for row in report["output_agreement"].values()
            for budget in row)
        report["status"] = "completed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save(output, report)
        raise
    save(output, report)
    return report


def save(path, report):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="local Qwen3.5 weights; omit for a tiny random model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("outputs/schedule.json"))
    args = parser.parse_args()
    report = run(args.model, args.device, args.repeats, args.output)
    for budget, row in report["summary"].items():
        ttfts = ", ".join(f"{name}={value:.1f}ms" for name, value in row["median_ttft_ms"].items())
        max_itls = ", ".join(f"{name}={value:.1f}ms" for name, value in row["median_max_itl_ms"].items())
        print(f"budget {budget}: TTFT {ttfts}; max ITL {max_itls}; "
              f"mixed rounds {row['median_mixed_rounds']}; {row['median_output_tokens_per_s']:.1f} tok/s")
    print(f"passed={report['passed']}; exact outputs={report['outputs_exact']}")


if __name__ == "__main__":
    main()
