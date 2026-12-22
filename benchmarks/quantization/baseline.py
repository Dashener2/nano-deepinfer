"""QUANT-002 FP32/BF16 paired baselines and layer-wide Linear inventory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path
from statistics import median
from typing import Any

import torch

from . import (MODEL, RESULTS, error_metrics, fixed_tokens, percentile,
               runtime_environment, sha256_file, sha256_obj, write_json)

SCENARIOS = {
    "single128": dict(length=128, count=65, batch=1, capacity=512, budget=256, chunked=False),
    "batch3_128": dict(length=128, count=65, batch=3, capacity=1024, budget=512, chunked=False),
    "single2048": dict(length=2048, count=33, batch=1, capacity=2304, budget=128, chunked=True),
}
SCENARIO_ORDER = ("single128", "batch3_128", "single2048")


def scenario_spec(name: str) -> dict[str, Any]:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name}")
    spec = dict(SCENARIOS[name])
    spec["prompts"] = [fixed_tokens(spec["length"], i) for i in range(spec["batch"])]
    spec["prompt_sha256"] = sha256_obj(spec["prompts"])
    return spec


def make_engine(model, spec: dict[str, Any]):
    from minideepinfer.batch_engine import BatchEngine
    from minideepinfer.model_runner import ModelRunner
    runner = ModelRunner(model, spec["capacity"])
    engine = BatchEngine(
        runner, spec["capacity"], spec["batch"], spec["budget"], spec["chunked"],
        prefill_policy="fifo", prefill_token_limit=None,
    )
    return runner, engine


def collect_reference(model, spec: dict[str, Any]) -> list[tuple[int, ...]]:
    from minideepinfer.engine import Status
    outputs = []
    single = dict(spec)
    single["batch"] = 1
    for prompt in spec["prompts"]:
        case = dict(single)
        case["prompts"] = [prompt]
        runner, engine = make_engine(model, case)
        request = engine.submit(prompt, spec["count"], None)
        for _ in range(100000):
            if not engine.step():
                break
        if (request.status != Status.FINISHED or request.finish_reason != "length"
                or len(request.output_ids) != spec["count"]):
            raise RuntimeError("reference request did not finish cleanly")
        if engine.cache.free_count != case["capacity"] or runner._prefixes or runner.cache.linear_states:
            raise RuntimeError("reference cleanup failed")
        outputs.append(tuple(request.output_ids))
    return outputs


def run_trial(model, spec: dict[str, Any], reference: list[tuple[int, ...]], device: str) -> dict[str, Any]:
    from minideepinfer.engine import Status
    npu = torch.npu
    npu.synchronize(device)
    base = npu.memory_allocated(device)
    npu.reset_peak_memory_stats(device)
    runner, engine = make_engine(model, spec)
    npu.synchronize(device)
    started = time.perf_counter_ns()
    captured_steps = []
    original_run_batch = runner.run_batch

    def capture_run_batch(steps):
        captured_steps.append([
            {"request_id": step.request_id, "phase": step.phase,
             "input_tokens": len(step.input_ids),
             "last_prompt_chunk": step.is_last_prompt_chunk}
            for step in steps
        ])
        return original_run_batch(steps)

    runner.run_batch = capture_run_batch
    requests = [engine.submit(prompt, spec["count"], None) for prompt in spec["prompts"]]
    deliveries = {item.request_id: [] for item in requests}
    rounds = []
    while True:
        outputs = engine.step()
        if not outputs:
            break
        stamp = time.perf_counter_ns()
        for output in outputs:
            if output.token_id is not None:
                deliveries[output.request_id].append(stamp)
        steps = captured_steps.pop(0) if captured_steps else []
        rounds.append({
            "wall_ms": (stamp - started) / 1e6,
            "steps": steps,
            "outputs": [
                {"request_id": output.request_id, "phase": output.phase,
                 "token_id": output.token_id, "finish_reason": output.finish_reason}
                for output in outputs
            ],
        })
    npu.synchronize(device)
    ended = time.perf_counter_ns()
    outputs = [list(request.output_ids) for request in requests]
    matches = [list(map(int, out)) == list(ref) for out, ref in zip(outputs, reference)]
    first_differences = [
        next((i for i, (a, b) in enumerate(zip(o, r)) if a != b),
             None if len(o) == len(r) else min(len(o), len(r)))
        for o, r in zip(outputs, reference)
    ]
    complete = all(
        request.status == Status.FINISHED and request.finish_reason == "length"
        and len(request.output_ids) == spec["count"] for request in requests
    )
    clean = (engine.cache.free_count == spec["capacity"]
             and not runner._prefixes and not runner.cache.linear_states
             and not engine._running and not engine._waiting)
    if not complete or not clean:
        raise RuntimeError("invalid request completion or cleanup")
    after_bytes = npu.memory_allocated(device)
    peak = npu.max_memory_allocated(device)
    per_request = {}
    for request in requests:
        stamps = deliveries[request.request_id]
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        per_request[request.request_id] = {
            "deliveries_ns": stamps,
            "output_tokens": len(stamps),
            "ttft_ms": (stamps[0] - started) / 1e6 if stamps else None,
            "e2e_ms": (stamps[-1] - started) / 1e6 if stamps else None,
            "itl_ms": gaps,
            "tpot_ms": (sum(gaps) / len(gaps)) if gaps else None,
            "itl_p50_ms": percentile(gaps, .50) if gaps else None,
            "itl_p95_ms": percentile(gaps, .95) if gaps else None,
            "max_itl_ms": max(gaps) if gaps else None,
            "finish_reason": request.finish_reason,
        }
    all_stamps = [stamps for stamps in deliveries.values() if stamps]
    first = min(s[0] for s in all_stamps)
    last = max(s[-1] for s in all_stamps)
    gap_sets = [[(b - a) / 1e6 for a, b in zip(s, s[1:])] for s in all_stamps]
    intervals = [g for group in gap_sets for g in group]
    total_tokens = sum(len(s) for s in deliveries.values())
    steady_intervals = total_tokens - len(requests)
    metrics = {
        "ttft_ms": median(item["ttft_ms"] for item in per_request.values()),
        "e2e_ms": (ended - started) / 1e6,
        "tpot_ms": median(item["tpot_ms"] for item in per_request.values() if item["tpot_ms"] is not None),
        "itl_median_ms": percentile(intervals, .50),
        "itl_p95_ms": percentile(intervals, .95),
        "max_itl_ms": max(intervals),
        "itl_count": len(intervals),
        "steady_decode_tps": steady_intervals * 1e9 / (last - first),
        "steady_tpot_ms": (last - first) / 1e6 / max(1, spec["count"] - 1),
        "full_tps": total_tokens * 1e9 / (ended - started),
        "full_tokens": total_tokens,
        "prefill_rounds": sum(1 for row in rounds if any(s["phase"] == "prefill" for s in row["steps"])),
        "decode_rounds": sum(1 for row in rounds if any(s["phase"] == "decode" for s in row["steps"])),
        "mixed_rounds": sum(1 for row in rounds
                            if {s["phase"] for s in row["steps"]} == {"prefill", "decode"}),
        "request_count": len(requests),
        "delivery_count": total_tokens,
    }
    return {
        "scenario": None,
        "metrics": metrics,
        "per_request": per_request,
        "rounds": rounds,
        "outputs": outputs,
        "output_match": all(matches),
        "output_matches": matches,
        "output_first_differences": first_differences,
        "complete": complete,
        "resources_clean": clean,
        "free_slots": engine.cache.free_count,
        "capacity": spec["capacity"],
        "base_allocated": base,
        "peak_allocated": peak,
        "incremental_peak": peak - base,
        "after_release_allocated": after_bytes,
        "starts_ns": started,
        "ends_ns": ended,
    }


def category(path: str) -> str:
    if path.endswith("lm_head"):
        return "lm_head"
    if ".mlp.gate_proj" in path:
        return "ffn_gate"
    if ".mlp.up_proj" in path:
        return "ffn_up"
    if ".mlp.down_proj" in path:
        return "ffn_down"
    if ".self_attn.q_proj" in path:
        return "full_attn_q"
    if ".self_attn.k_proj" in path:
        return "full_attn_k"
    if ".self_attn.v_proj" in path:
        return "full_attn_v"
    if ".self_attn.o_proj" in path:
        return "full_attn_o"
    if ".linear_attn.in_proj_qkv" in path:
        return "gdn_qkv"
    if ".linear_attn.in_proj_z" in path:
        return "gdn_z"
    if ".linear_attn.in_proj_a" in path:
        return "gdn_a"
    if ".linear_attn.in_proj_b" in path:
        return "gdn_b"
    if ".linear_attn.out_proj" in path:
        return "gdn_out"
    return "other_linear"


def collect_catalog(model, dtype_name: str, device: str) -> dict[str, Any]:
    from minideepinfer.batch_engine import BatchEngine
    from minideepinfer.model_runner import ModelRunner

    modules = [(name, module) for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear)]
    records: dict[str, dict[str, Any]] = {}
    for name, module in modules:
        records[name] = {
            "path": name,
            "category": category(name),
            "layer": (int(re.search(r"layers\.(\d+)", name).group(1))
                      if re.search(r"layers\.(\d+)", name) else None),
            "weight_shape": list(module.weight.shape),
            "N": int(module.weight.shape[0]),
            "K": int(module.weight.shape[1]),
            "weight_dtype": str(module.weight.dtype),
            "param_count": int(module.weight.numel()),
            "storage_bytes": int(module.weight.numel() * module.weight.element_size()),
            "weight_contiguous": bool(module.weight.is_contiguous()),
            "weight_stride": list(module.weight.stride()),
            "data_ptr": int(module.weight.data_ptr()),
            "single128_prefill_calls": 0,
            "single128_decode_calls": 0,
            "long2048_prefill_calls": 0,
            "single128_prefill_inputs": [],
            "single128_decode_inputs": [],
            "long2048_prefill_inputs": [],
        }
    phase = {"value": "prefill"}
    handles = []
    for name, module in modules:
        def make_hook(path):
            def hook(_module, inputs, _output):
                x = inputs[0]
                rec = records[path]
                if phase["value"] == "prefill":
                    rec["single128_prefill_calls"] += 1
                    bucket = "single128_prefill_inputs"
                elif phase["value"] == "decode":
                    rec["single128_decode_calls"] += 1
                    bucket = "single128_decode_inputs"
                else:
                    rec["long2048_prefill_calls"] += 1
                    bucket = "long2048_prefill_inputs"
                row = {"shape": list(x.shape), "dtype": str(x.dtype),
                       "stride": list(x.stride()), "contiguous": bool(x.is_contiguous())}
                if not any(old["shape"] == row["shape"] and old["stride"] == row["stride"]
                           for old in rec[bucket]):
                    rec[bucket].append(row)
            return hook
        handles.append(module.register_forward_hook(make_hook(name)))
    try:
        spec = dict(SCENARIOS["single128"])
        spec["prompts"] = [fixed_tokens(128)]
        runner = ModelRunner(model, spec["capacity"])
        engine = BatchEngine(runner, spec["capacity"], 1, spec["budget"], False)
        req = engine.submit(spec["prompts"][0], 65, None)
        phase["value"] = "prefill"
        step_index = 0
        while True:
            if step_index == 1:
                phase["value"] = "decode"
            outputs = engine.step()
            if not outputs:
                break
            step_index += 1
        if engine.cache.free_count != spec["capacity"] or runner._prefixes or runner.cache.linear_states:
            raise RuntimeError("catalog single128 cleanup failed")
        phase["value"] = "long"
        spec2 = dict(SCENARIOS["single2048"])
        spec2["prompts"] = [fixed_tokens(2048)]
        runner2 = ModelRunner(model, spec2["capacity"])
        engine2 = BatchEngine(runner2, spec2["capacity"], 1, spec2["budget"], True)
        req2 = engine2.submit(spec2["prompts"][0], 1, None)
        while engine2.step():
            pass
        if engine2.cache.free_count != spec2["capacity"] or runner2._prefixes or runner2.cache.linear_states:
            raise RuntimeError("catalog long cleanup failed")
    finally:
        for handle in handles:
            handle.remove()

    try:
        all_params = list(model.named_parameters(remove_duplicate=False))
    except TypeError:
        all_params = list(model.named_parameters())
    pointer_names: dict[int, list[str]] = {}
    for name, param in all_params:
        pointer_names.setdefault(int(param.data_ptr()), []).append(name)
    for name, rec in records.items():
        names = pointer_names.get(rec["data_ptr"], [])
        rec["shared_storage_names"] = names
        rec["tied_to"] = next((item for item in names if item != name), None)
        rec["tied"] = len(names) > 1
        rec["single128_prefill_M"] = sorted({row["shape"][0] for row in rec["single128_prefill_inputs"]})
        rec["single128_decode_M"] = sorted({row["shape"][0] for row in rec["single128_decode_inputs"]})
        rec["long2048_prefill_M"] = sorted({row["shape"][0] for row in rec["long2048_prefill_inputs"]})
    rows = list(records.values())
    unique_storage = {}
    for rec in rows:
        unique_storage.setdefault(rec["data_ptr"], rec["storage_bytes"])
    total_params = sum(int(p.numel()) for p in model.parameters())
    total_bytes = sum(int(p.numel() * p.element_size()) for p in model.parameters())
    linear_module_params = sum(r["param_count"] for r in rows)
    linear_unique_storage = sum(unique_storage.values())
    return {
        "dtype": dtype_name,
        "rows": rows,
        "summary": {
            "linear_modules": len(rows),
            "linear_module_params_including_tied": linear_module_params,
            "linear_unique_weight_storage_bytes": linear_unique_storage,
            "model_unique_params": total_params,
            "model_unique_storage_bytes": total_bytes,
            "non_linear_unique_params": total_params - linear_module_params,
            "tied_linear_modules": [r["path"] for r in rows if r["tied"]],
            "ffn_modules": len([r for r in rows if r["category"].startswith("ffn_")]),
            "attention_projection_modules": len([r for r in rows if "attn" in r["category"]
                                                 or r["category"].startswith("gdn_")]),
        },
    }


def export_catalog(catalog: dict[str, Any], csv_path: Path) -> None:
    fields = ["path", "layer", "category", "M_prefill", "M_decode", "M_long_prefill",
              "K", "N", "weight_dtype", "param_count", "storage_bytes", "tied", "tied_to",
              "single128_prefill_calls", "single128_decode_calls", "long2048_prefill_calls",
              "prefill_input_shapes", "decode_input_shapes", "prefill_input_layout",
              "decode_input_layout", "weight_contiguous", "weight_stride"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in catalog["rows"]:
            pre = row["single128_prefill_inputs"][0] if row["single128_prefill_inputs"] else None
            dec = row["single128_decode_inputs"][0] if row["single128_decode_inputs"] else None
            writer.writerow({
                "path": row["path"], "layer": row["layer"], "category": row["category"],
                "M_prefill": ",".join(map(str, row["single128_prefill_M"])),
                "M_decode": ",".join(map(str, row["single128_decode_M"])),
                "M_long_prefill": ",".join(map(str, row["long2048_prefill_M"])),
                "K": row["K"], "N": row["N"], "weight_dtype": row["weight_dtype"],
                "param_count": row["param_count"], "storage_bytes": row["storage_bytes"],
                "tied": row["tied"], "tied_to": row["tied_to"] or "",
                "single128_prefill_calls": row["single128_prefill_calls"],
                "single128_decode_calls": row["single128_decode_calls"],
                "long2048_prefill_calls": row["long2048_prefill_calls"],
                "prefill_input_shapes": json.dumps(row["single128_prefill_inputs"], separators=(",", ":")),
                "decode_input_shapes": json.dumps(row["single128_decode_inputs"], separators=(",", ":")),
                "prefill_input_layout": json.dumps(pre if pre else {}),
                "decode_input_layout": json.dumps(dec if dec else {}),
                "weight_contiguous": row["weight_contiguous"],
                "weight_stride": "x".join(map(str, row["weight_stride"])),
            })


def summarize_baseline(trials: list[dict[str, Any]], scenarios: list[str]) -> dict[str, Any]:
    summary = {}
    for scenario in scenarios:
        by_dtype = {}
        for dtype in ("float32", "bfloat16"):
            rows = [row for row in trials if row["dtype"] == dtype and row["scenario"] == scenario
                    and row["group"] >= 0]
            if len(rows) != 5:
                raise RuntimeError(f"expected five formal trials for {scenario}/{dtype}, got {len(rows)}")
            metrics = {}
            for key in rows[0]["metrics"]:
                vals = [row["metrics"][key] for row in rows]
                metrics[key] = {"median": median(vals), "min": min(vals), "max": max(vals)}
            by_dtype[dtype] = {
                "trials": len(rows),
                "output_match_all": all(r["output_match"] for r in rows),
                "output_first_differences": sorted({
                    d for r in rows for d in r["output_first_differences"] if d is not None
                }),
                "metrics": metrics,
            }
        summary[scenario] = {
            "dtypes": by_dtype,
            "paired_bf16_vs_fp32": {
                key: {
                    "median": median([
                        row["metrics"][key] / next(
                            other["metrics"][key] for other in trials
                            if other["dtype"] == "float32" and other["scenario"] == scenario
                            and other["group"] == row["group"])
                        for row in trials if row["dtype"] == "bfloat16" and row["scenario"] == scenario
                        and row["group"] >= 0
                    ]) for key in ("steady_decode_tps", "full_tps", "ttft_ms", "itl_p95_ms")
                }
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--output", type=Path, default=RESULTS / "quant002-baseline.json")
    parser.add_argument("--catalog-output", type=Path, default=RESULTS / "quant002-layers.json")
    parser.add_argument("--csv", type=Path, default=RESULTS / "quant002-layers.csv")
    parser.add_argument("--baseline-csv", type=Path, default=RESULTS / "quant002-baseline.csv")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    os.environ["QWEN35_GDN_BATCHED"] = "0"
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(2026)
    env = runtime_environment(args.device)
    from minideepinfer.model_runner import ModelRunner

    models = {
        "float32": ModelRunner.from_pretrained(args.model, args.device, torch.float32, 1).model,
        "bfloat16": ModelRunner.from_pretrained(args.model, args.device, torch.bfloat16, 1).model,
    }
    for model in models.values():
        model.eval()
    torch.npu.synchronize(args.device)
    catalog_fp32 = collect_catalog(models["float32"], "float32", args.device)
    catalog_bf16 = collect_catalog(models["bfloat16"], "bfloat16", args.device)
    catalog = {"task": "QUANT-002", "environment": env, "gdn_batched": False,
               "capture_note": "single128 captures one 128-token prefill and 64 decode calls; "
                               "long2048 captures 16 chunked prefill calls of 128 tokens",
               "dtypes": {"float32": catalog_fp32, "bfloat16": catalog_bf16}}
    write_json(args.catalog_output, catalog)
    export_catalog(catalog["dtypes"]["bfloat16"], args.csv)
    references = {}
    for dtype in ("float32", "bfloat16"):
        for scenario in SCENARIO_ORDER:
            spec = scenario_spec(scenario)
            references[dtype, scenario] = collect_reference(models[dtype], spec)
    trials = []
    for scenario in SCENARIO_ORDER:
        spec = scenario_spec(scenario)
        for warmup in range(args.warmups):
            for dtype in ("float32", "bfloat16"):
                row = run_trial(models[dtype], spec, references[dtype, scenario], args.device)
                row.update(dtype=dtype, scenario=scenario, group=-1 - warmup, order=warmup,
                           warmup=True)
                trials.append(row)
        for group in range(args.repeats):
            order = ("float32", "bfloat16") if group % 2 == 0 else ("bfloat16", "float32")
            for position, dtype in enumerate(order):
                row = run_trial(models[dtype], spec, references[dtype, scenario], args.device)
                row.update(dtype=dtype, scenario=scenario, group=group, order=group * 2 + position,
                           warmup=False)
                trials.append(row)
                print("baseline", scenario, group, order, dtype,
                      round(row["metrics"]["itl_p95_ms"], 2),
                      round(row["metrics"]["steady_decode_tps"], 2), flush=True)
    report = {
        "task": "QUANT-002",
        "environment": env,
        "gdn_batched": False,
        "dtypes": ["float32", "bfloat16"],
        "sampling": "greedy", "eos": None, "threads": torch.get_num_threads(),
        "capacity_budget": {k: {x: SCENARIOS[k][x] for x in ("capacity", "budget", "chunked", "count", "batch")}
                            for k in SCENARIO_ORDER},
        "scenarios": {k: {x: v for x, v in scenario_spec(k).items() if x != "prompts"} for k in SCENARIO_ORDER},
        "workload_sha256": {k: scenario_spec(k)["prompt_sha256"] for k in SCENARIO_ORDER},
        "trials": trials,
        "source_sha256": {
            str(p): sha256_file(p) for p in (
                "benchmarks/quantization/__init__.py", "benchmarks/quantization/baseline.py",
                "minideepinfer/model_runner.py", "minideepinfer/models/qwen3_5.py") if Path(p).exists()
        },
        "model_config_sha256": sha256_file(Path(args.model) / "config.json"),
        "model_weight_sha256": {p.name: sha256_file(p) for p in sorted(Path(args.model).glob("*.safetensors"))},
    }
    report["summary"] = summarize_baseline(trials, list(SCENARIO_ORDER))
    # Write a readable per-trial CSV.
    fields = ["scenario", "dtype", "group", "order", "warmup", "ttft_ms", "e2e_ms", "steady_decode_tps",
              "full_tps", "tpot_ms", "itl_median_ms", "itl_p95_ms", "max_itl_ms", "itl_count",
              "prefill_rounds", "decode_rounds", "mixed_rounds", "peak_allocated", "incremental_peak",
              "complete", "resources_clean", "output_match"]
    with args.baseline_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in trials:
            rec = {k: row[k] for k in ("scenario", "dtype", "group", "order", "warmup",
                                      "peak_allocated", "incremental_peak", "complete",
                                      "resources_clean", "output_match")}
            rec.update(row["metrics"])
            writer.writerow({k: rec.get(k) for k in fields})
    write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2)[:12000])


if __name__ == "__main__":
    main()
