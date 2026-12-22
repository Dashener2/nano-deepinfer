"""QUANT-003 BF16/W8A16/W8A8 complete-path microbenchmark and crossover scan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import median
from typing import Any

import torch
import torch.nn.functional as F

from . import (MODEL, RESULTS, error_metrics, load_captured_ffn_inputs, runtime_environment,
               saturation_metrics, sha256_file, sha256_obj, symmetric_quantize, write_json)

M_VALUES = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512)
WINDOW_ITERS = {1: 100, 2: 80, 3: 60, 4: 50, 8: 40, 16: 30, 32: 20,
                64: 20, 128: 10, 256: 5, 512: 5}
PATHS = ("FP32", "BF16", "W8A16", "W8A8_core", "W8A8_full")
PROJECTIONS = (
    ("gate_proj", "gate_in"),
    ("up_proj", "up_in"),
    ("down_proj", "down_in"),
)


def tensor_hash(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def make_inputs(captured: dict[str, Any], x_key: str, m: int) -> tuple[torch.Tensor, str]:
    base = captured[x_key].detach().cpu().to(torch.bfloat16)
    if m <= base.shape[0]:
        x = base[:m].contiguous()
        source = "real_captured_prefix"
    else:
        repeats = (m + base.shape[0] - 1) // base.shape[0]
        x = base.repeat((repeats, 1))[:m].contiguous()
        source = "cyclic_repeat_real_rows_synthetic_extrapolation"
    return x, source


def sync(device: str) -> None:
    torch.npu.synchronize(device)


def measure_window(fn, device: str, iters: int, *, check_output: bool = False) -> dict[str, Any]:
    sync(device)
    torch.npu.reset_peak_memory_stats(device)
    base = torch.npu.memory_allocated(device)
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    t0 = time.perf_counter_ns()
    last = None
    for _ in range(iters):
        last = fn()
    t1 = time.perf_counter_ns()
    end.record()
    sync(device)
    wall_ns = t1 - t0
    device_ms = start.elapsed_time(end)
    result = {
        "iters": iters,
        "wall_ns": wall_ns,
        "wall_us_per_iter": wall_ns / 1000.0 / iters,
        "device_ms": device_ms,
        "device_us_per_iter": device_ms * 1000.0 / iters,
        "peak_allocated": torch.npu.max_memory_allocated(device),
        "base_allocated": base,
        "finite_last": bool(torch.isfinite(last.float()).all()) if isinstance(last, torch.Tensor) else None,
    }
    if check_output and isinstance(last, torch.Tensor):
        result["output_dtype"] = str(last.dtype)
        result["output_shape"] = list(last.shape)
        result["output_sha256"] = tensor_hash(last)
    return result


def build_path(model, projection: str, w_bf16: torch.Tensor, w_fp32: torch.Tensor,
               wq_t: torch.Tensor, sw_f32: torch.Tensor, sw_bf16: torch.Tensor,
               x_bf16: torch.Tensor, x_fp32: torch.Tensor,
               xq: torch.Tensor, sx: torch.Tensor) -> dict[str, Any]:
    import torch_npu
    def fp32():
        return F.linear(x_fp32, w_fp32)
    def bf16():
        return F.linear(x_bf16, w_bf16)
    def w8a16():
        return torch_npu.npu_weight_quant_batchmatmul(x_bf16, wq_t, sw_bf16)
    def w8a8_core():
        return torch_npu.npu_quant_matmul(xq, wq_t, sw_f32, pertoken_scale=sx,
                                          output_dtype=torch.bfloat16)
    def w8a8_full():
        xxq, sxx = torch_npu.npu_dynamic_quant(x_bf16)
        return torch_npu.npu_quant_matmul(xxq, wq_t, sw_f32, pertoken_scale=sxx,
                                          output_dtype=torch.bfloat16)
    return {"FP32": fp32, "BF16": bf16, "W8A16": w8a16,
            "W8A8_core": w8a8_core, "W8A8_full": w8a8_full}


def numeric_for_paths(fns: dict[str, Any], ref_fp32: torch.Tensor,
                      ref_bf16: torch.Tensor) -> dict[str, Any]:
    outputs = {}
    metrics = {}
    for name in PATHS:
        try:
            out = fns[name]()
            torch.npu.synchronize()
            outputs[name] = out
            metrics[name] = {
                "success": True,
                "output_dtype": str(out.dtype),
                "output_shape": list(out.shape),
                "finite": bool(torch.isfinite(out.float()).all()),
                "vs_fp32": error_metrics(out, ref_fp32),
                "vs_bf16": error_metrics(out, ref_bf16),
            }
        except Exception as error:
            metrics[name] = {"success": False, "error_type": type(error).__name__,
                             "error": str(error)[:1200]}
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--output", type=Path, default=RESULTS / "quant003-bench.json")
    parser.add_argument("--csv", type=Path, default=RESULTS / "quant003-results.csv")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-m", type=int, default=512)
    args = parser.parse_args()
    os.environ["QWEN35_GDN_BATCHED"] = "0"
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(2026)
    env = runtime_environment(args.device)
    captured = load_captured_ffn_inputs(args.model, args.device, torch.bfloat16)
    model = captured["model"]
    input_dir = Path("/tmp/quant_round01_inputs")
    input_dir.mkdir(parents=True, exist_ok=True)
    input_file = input_dir / "layer0_ffn_inputs.pt"
    torch.save({k: captured[k] for k in ("gate_in", "up_in", "down_in")}, input_file)
    report: dict[str, Any] = {
        "task": "QUANT-003", "environment": env, "model": args.model, "device": args.device,
        "dtype": "bfloat16", "sampling": "fixed_full_linear_no_sampling", "gdn_batched": False,
        "m_values": [m for m in M_VALUES if m <= args.max_m],
        "window_iters": {str(m): WINDOW_ITERS[m] for m in M_VALUES if m <= args.max_m},
        "protocol": {"warmups": args.warmups, "repeats": args.repeats, "paths": list(PATHS),
                     "order": "rotating by formal group", "profiling": "off during formal timing"},
        "captured_input": {"path": str(input_file), "bytes": input_file.stat().st_size,
                           "sha256": sha256_file(input_file),
                           "captured_shapes": {k: list(captured[k].shape) for k in ("gate_in", "up_in", "down_in")}},
        "weights": {}, "cells": [], "failures": [],
        "source_sha256": {str(p): sha256_file(p) for p in (
            "benchmarks/quantization/__init__.py", "benchmarks/quantization/bench.py",
            "minideepinfer/models/qwen3_5.py", "minideepinfer/model_runner.py") if Path(p).exists()},
        "model_config_sha256": sha256_file(Path(args.model) / "config.json"),
        "model_weight_sha256": {p.name: sha256_file(p) for p in sorted(Path(args.model).glob("*.safetensors"))},
    }
    for projection, x_key in PROJECTIONS:
        module = getattr(model.model.layers[0].mlp, projection)
        w_nk = module.weight.detach().cpu().to(torch.bfloat16)
        w_bf16 = module.weight.detach()
        sync(args.device)
        weight_base = torch.npu.memory_allocated(args.device)
        torch.npu.reset_peak_memory_stats(args.device)
        t0 = time.perf_counter_ns()
        w_fp32 = w_nk.float().to(args.device)
        wq_cpu, sw_cpu = symmetric_quantize(w_nk)
        wq = wq_cpu.to(args.device)
        sw_f32 = sw_cpu.to(args.device).float()
        sw_bf16 = sw_cpu.to(args.device).to(torch.bfloat16)
        wq_t = wq.transpose(0, 1)
        sync(args.device)
        weight_prepack_ms = (time.perf_counter_ns() - t0) / 1e6
        weight_resident = torch.npu.memory_allocated(args.device) - weight_base
        weight_peak = torch.npu.max_memory_allocated(args.device) - weight_base
        packed_weight = {
            "original_weight_retained": True,
            "original_weight_bytes": int(w_nk.numel() * w_nk.element_size()),
            "fp32_weight_copy_bytes": int(w_fp32.numel() * w_fp32.element_size()),
            "w8a8_weight_bytes": int(wq.numel() * wq.element_size()),
            "w8a8_weight_scale_bytes": int(sw_f32.numel() * sw_f32.element_size()),
            "w8a16_weight_scale_bytes": int(sw_bf16.numel() * sw_bf16.element_size()),
            "weight_layout": "wq[N,K] stored, transpose(0,1) view passed as [K,N]",
            "prepack_ms": weight_prepack_ms,
            "resident_delta_bytes": int(weight_resident),
            "prepack_peak_delta_bytes": int(weight_peak),
        }
        report["weights"][projection] = {
            "weight_shape_NK": list(w_nk.shape), "input_key": x_key,
            "weight_dtype_source": "bfloat16", "weight_sha256": tensor_hash(w_nk),
            "weights": {"N": int(w_nk.shape[0]), "K": int(w_nk.shape[1]),
                        "source_params": int(w_nk.numel()), "bf16_bytes": int(w_nk.numel() * 2),
                        "fp32_copy_bytes": int(w_nk.numel() * 4)},
            "packed_weight": packed_weight,
        }
        for m in report["m_values"]:
            x_cpu, input_source = make_inputs(captured, x_key, m)
            x_bf16 = x_cpu.to(args.device)
            x_fp32 = x_cpu.float().to(args.device)
            sync(args.device)
            act_base = torch.npu.memory_allocated(args.device)
            act_t0 = time.perf_counter_ns()
            xq, sx = __import__("torch_npu").npu_dynamic_quant(x_bf16)
            sync(args.device)
            activation_prepack_ms = (time.perf_counter_ns() - act_t0) / 1e6
            activation_resident = torch.npu.memory_allocated(args.device) - act_base
            ref_fp32 = F.linear(x_fp32, w_fp32)
            ref_bf16 = F.linear(x_bf16, w_bf16)
            torch.npu.synchronize(args.device)
            fns = build_path(model, projection, w_bf16, w_fp32, wq_t, sw_f32, sw_bf16,
                             x_bf16, x_fp32, xq, sx)
            numeric = numeric_for_paths(fns, ref_fp32, ref_bf16)
            packed = dict(packed_weight)
            packed.update({
                "activation_quant_prepacked": True,
                "activation_prepack_ms": activation_prepack_ms,
                "activation_prepack_resident_bytes": int(activation_resident),
            })
            cell = {
                "projection": projection, "M": m, "N": int(w_nk.shape[0]),
                "K": int(w_nk.shape[1]), "input_source": input_source,
                "input_sha256": tensor_hash(x_cpu),
                "input_shape": list(x_cpu.shape), "window_iters": WINDOW_ITERS[m],
                "packed": packed, "numeric": numeric, "warmups": {}, "trials": {},
            }
            for path in PATHS:
                if not numeric[path]["success"]:
                    report["failures"].append({"projection": projection, "M": m, "path": path,
                                               "error": numeric[path].get("error")})
                    cell["warmups"][path] = []
                    cell["trials"][path] = []
                    continue
                fn = fns[path]
                warm = []
                for w in range(args.warmups):
                    measurement = measure_window(fn, args.device, WINDOW_ITERS[m])
                    measurement.update(warmup=w, order=w, path=path, excluded=True)
                    warm.append(measurement)
                cell["warmups"][path] = warm
                trials = []
                for group in range(args.repeats):
                    order = list(PATHS[group % len(PATHS):] + PATHS[:group % len(PATHS)])
                    position = order.index(path)
                    measurement = measure_window(fn, args.device, WINDOW_ITERS[m], check_output=(group == 0))
                    measurement.update(group=group, order=order, position=position, path=path)
                    trials.append(measurement)
                cell["trials"][path] = trials
            report["cells"].append(cell)
            print(projection, m, flush=True)
        del w_fp32, wq, sw_f32, sw_bf16
        torch.npu.synchronize(args.device)
    write_json(args.output, report)
    fields = ["projection", "M", "N", "K", "path", "success", "warmups", "trials",
              "wall_us_per_iter_median", "wall_us_per_iter_min", "wall_us_per_iter_max",
              "device_us_per_iter_median", "device_us_per_iter_min", "device_us_per_iter_max",
              "ratio_wall_vs_bf16_median", "ratio_device_vs_bf16_median",
              "vs_bf16_max_abs", "vs_fp32_max_abs"]
    bf16_med = {}
    for cell in report["cells"]:
        vals = [t["wall_us_per_iter"] for t in cell["trials"].get("BF16", [])]
        dev = [t["device_us_per_iter"] for t in cell["trials"].get("BF16", [])]
        bf16_med[cell["projection"], cell["M"]] = (
            median(vals) if vals else None, median(dev) if dev else None)
    rows = []
    for cell in report["cells"]:
        for path in PATHS:
            trials = cell["trials"][path]
            if not trials:
                rows.append({"projection": cell["projection"], "M": cell["M"],
                             "N": cell["N"], "K": cell["K"], "path": path, "success": False})
                continue
            walls = [t["wall_us_per_iter"] for t in trials]
            devs = [t["device_us_per_iter"] for t in trials]
            bw, bd = bf16_med[cell["projection"], cell["M"]]
            num = cell["numeric"][path]
            rows.append({
                "projection": cell["projection"], "M": cell["M"], "N": cell["N"],
                "K": cell["K"], "path": path, "success": True,
                "warmups": len(cell["warmups"][path]), "trials": len(trials),
                "wall_us_per_iter_median": median(walls), "wall_us_per_iter_min": min(walls),
                "wall_us_per_iter_max": max(walls),
                "device_us_per_iter_median": median(devs), "device_us_per_iter_min": min(devs),
                "device_us_per_iter_max": max(devs),
                "ratio_wall_vs_bf16_median": (bw / median(walls)) if bw else None,
                "ratio_device_vs_bf16_median": (bd / median(devs)) if bd else None,
                "vs_bf16_max_abs": num["vs_bf16"]["max_abs"],
                "vs_fp32_max_abs": num["vs_fp32"]["max_abs"],
            })
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("cells", len(report["cells"]), "failures", len(report["failures"]))


if __name__ == "__main__":
    main()
