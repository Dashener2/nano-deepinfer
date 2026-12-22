"""QUANT-002 short-window trace and exact linear-call device attribution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from . import MODEL, RESULTS, fixed_tokens, runtime_environment, sha256_file, write_json
from .baseline import SCENARIOS, category, make_engine

TRACE_DIR = Path("/tmp/quant_round01_traces/models")
ELEMENT_TOKENS = ("mul", "add", "reduce", "mean", "pow", "silu", "sqrt", "div", "cast",
                  "copy", "cat", "slice", "softmax", "sigmoid", "expand", "index", "scan",
                  "select", "gather", "transpose", "contiguous", "repeat", "neg", "exp", "sub", "stack")


def classify_event(name: str) -> str:
    low = name.lower()
    if "matmul" in low or low.startswith("aclnnmm") or "_mm_" in low:
        return "matmul"
    if any(token in low for token in ELEMENT_TOKENS):
        return "elementwise_reduction"
    return "other_unattributed"


def parse_trace(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    device = []
    cpu_count = 0
    for event in events:
        if event.get("ph") != "X":
            continue
        if event.get("cat") == "cpu_op":
            cpu_count += 1
            continue
        name = str(event.get("name", ""))
        if not name or name in ("Computing", "Free", "enqueue", "dequeue"):
            continue
        ts, dur = float(event.get("ts", 0)), float(event.get("dur", 0))
        if dur <= 0:
            continue
        device.append((ts, ts + dur, name, dur))
    device.sort()
    categories: dict[str, dict[str, Any]] = {}
    intervals = []
    for ts, end, name, dur in device:
        cat = classify_event(name)
        row = categories.setdefault(cat, {"count": 0, "sum_us": 0.0, "names": {}})
        row["count"] += 1
        row["sum_us"] += dur
        row["names"][name] = row["names"].get(name, 0) + 1
        intervals.append((ts, end))
    union_ms = 0.0
    if intervals:
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                union_ms += (cur_e - cur_s) / 1000.0
                cur_s, cur_e = s, e
        union_ms += (cur_e - cur_s) / 1000.0
    span_ms = ((intervals[-1][1] - intervals[0][0]) / 1000.0) if intervals else 0.0
    sum_ms = sum(item[3] for item in device) / 1000.0
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "cpu_op_events": cpu_count,
        "device_event_count": len(device),
        "device_span_ms": span_ms,
        "device_union_ms": union_ms,
        "device_sum_ms": sum_ms,
        "device_gap_ms": max(0.0, span_ms - union_ms),
        "categories": {k: {"count": v["count"], "sum_ms": v["sum_us"] / 1000.0,
                           "top_names": sorted(v["names"].items(), key=lambda x: -x[1])[:8]}
                       for k, v in categories.items()},
        "matmul_events": [
            {"ts": ts, "name": name, "us": dur}
            for ts, end, name, dur in device
            if "MatMulCommon" in name
        ],
    }


def linear_hooks(model):
    calls = []
    path_by_id = {id(module): name for name, module in model.named_modules()
                  if isinstance(module, torch.nn.Linear)}
    handles = []
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        path = path_by_id[id(module)]
        def hook(_module, inputs, _output, path=path):
            x = inputs[0]
            calls.append({
                "path": path, "category": category(path),
                "layer": int(path.split("layers.")[1].split(".")[0]) if "layers." in path else None,
                "M": int(x.shape[0]), "K": int(x.shape[1]),
                "input_dtype": str(x.dtype), "input_shape": list(x.shape),
                "input_contiguous": bool(x.is_contiguous()),
            })
        handles.append(module.register_forward_hook(hook))
    return calls, handles


def attach_linear_events(parsed: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    events = parsed.pop("matmul_events")
    if len(events) != len(calls):
        return {"matched": False, "expected": len(calls), "found": len(events),
                "limitation": "device MatMulCommon event count does not equal linear call count"}
    for call, event in zip(calls, events):
        call["device_us"] = event["us"]
        call["device_name"] = event["name"]
        call["device_ts"] = event["ts"]
    by_category: dict[str, dict[str, Any]] = {}
    by_layer: dict[int, dict[str, Any]] = {}
    for call in calls:
        cat = call["category"]
        row = by_category.setdefault(cat, {"calls": 0, "sum_us": 0.0})
        row["calls"] += 1
        row["sum_us"] += call["device_us"]
        if call["layer"] is not None:
            row = by_layer.setdefault(call["layer"], {"calls": 0, "sum_us": 0.0, "ffn_us": 0.0,
                                                      "attention_us": 0.0, "head_us": 0.0})
            row["calls"] += 1
            row["sum_us"] += call["device_us"]
            if cat.startswith("ffn_"):
                row["ffn_us"] += call["device_us"]
            elif cat.startswith("gdn_") or cat.startswith("full_attn_"):
                row["attention_us"] += call["device_us"]
    return {
        "matched": True, "expected": len(calls), "found": len(events),
        "calls": calls,
        "by_category": by_category,
        "by_layer": by_layer,
        "linear_matmul_sum_us": sum(c["device_us"] for c in calls),
        "ffn_matmul_sum_us": sum(c["device_us"] for c in calls if c["category"].startswith("ffn_")),
        "other_projection_sum_us": sum(c["device_us"] for c in calls
                                       if not c["category"].startswith("ffn_")),
    }


def trace_window(model, device: str, phase: str, steps: int, dtype: str) -> dict[str, Any]:
    import torch_npu
    spec = dict(SCENARIOS["single128"])
    spec["prompts"] = [fixed_tokens(128)]
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    path = TRACE_DIR / f"{dtype}_{phase}.json"
    runner, engine = make_engine(model, spec)
    request = engine.submit(spec["prompts"][0], spec["count"], None)
    if phase == "decode":
        engine.step()
        torch.npu.synchronize(device)
    calls, handles = linear_hooks(model)
    torch.npu.synchronize(device)
    profiler = torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False, profile_memory=False, with_stack=False)
    profiler.__enter__()
    profiled_rounds = []
    try:
        round_count = 1 if phase == "prefill" else steps
        for _ in range(round_count):
            profiled_rounds.append(engine.step())
        torch.npu.synchronize(device)
    finally:
        profiler.__exit__(None, None, None)
        for handle in handles:
            handle.remove()
    profiler.export_chrome_trace(str(path))
    # Complete remaining work outside the profiled window and verify cleanup.
    while engine.step():
        pass
    torch.npu.synchronize(device)
    cleanup = (engine.cache.free_count == spec["capacity"]
               and not runner._prefixes and not runner.cache.linear_states)
    parsed = parse_trace(path)
    associated = attach_linear_events(parsed, calls)
    if associated["matched"]:
        layer_rows = []
        for index, layer in enumerate(model.model.layers):
            item = associated["by_layer"].get(index, {"calls": 0, "sum_us": 0.0, "ffn_us": 0.0,
                                                      "attention_us": 0.0})
            layer_rows.append({
                "phase": phase, "layer": index,
                "kind": "linear_attention" if layer.linear else "full_attention",
                "linear_calls": item["calls"],
                "linear_matmul_ms": item["sum_us"] / 1000.0,
                "ffn_matmul_ms": item["ffn_us"] / 1000.0,
                "attention_projection_ms": item["attention_us"] / 1000.0,
                "other_projection_ms": (item["sum_us"] - item["ffn_us"] - item["attention_us"]) / 1000.0,
            })
        associated["layer_rows"] = layer_rows
    return {
        "phase": phase, "rounds": 1 if phase == "prefill" else steps,
        "phase_outputs": sum(len(x) for x in profiled_rounds),
        "runner_cleanup": cleanup,
        "trace": parsed,
        "linear_association": associated,
        "limitation": None if associated["matched"] else associated.get("limitation"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    from minideepinfer.model_runner import ModelRunner
    model = ModelRunner.from_pretrained(args.model, args.device,
                                       getattr(torch, args.dtype), 1).model
    model.eval()
    env = runtime_environment(args.device)
    report = {"task": "QUANT-002", "dtype": args.dtype, "environment": env,
              "gdn_batched": False, "windows": {}, "hotspots_csv": None}
    layer_rows = []
    for phase in ("prefill", "decode"):
        report["windows"][phase] = trace_window(model, args.device, phase, args.steps, args.dtype)
        win = report["windows"][phase]
        if win["linear_association"].get("matched"):
            layer_rows.extend(win["linear_association"]["layer_rows"])
        print(args.dtype, phase, win["trace"]["device_event_count"],
              round(win["trace"]["device_union_ms"], 2),
              win["linear_association"].get("matched"),
              win["linear_association"].get("linear_matmul_sum_us"), flush=True)
    csv_path = args.output.with_name(f"quant002-hotspots-{args.dtype}.csv")
    report["hotspots_csv"] = str(csv_path)
    if layer_rows:
        fields = ["phase", "layer", "kind", "linear_calls", "linear_matmul_ms",
                  "ffn_matmul_ms", "attention_projection_ms", "other_projection_ms"]
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(layer_rows)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
