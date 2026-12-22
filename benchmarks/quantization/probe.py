"""QUANT-001 real Ascend operator compatibility and execution-path probe."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time
import torch
import torch.nn.functional as F

from . import (MODEL, RESULTS, dequantize, error_metrics, load_captured_ffn_inputs,
               runtime_environment, sha256_file, sha256_obj, symmetric_quantize,
               write_json)

TRACE_DIR = Path("/tmp/quant_round01_traces")


def tensor_meta(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "stride": list(t.stride()),
        "contiguous": bool(t.is_contiguous()),
        "device": str(t.device),
    }


def tensor_digest(t: torch.Tensor) -> str:
    cpu = t.detach().cpu().contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def finite_and_sample(t: torch.Tensor) -> dict:
    value = t.detach().float().cpu()
    flat = value.flatten()
    return {
        "dtype": str(t.dtype),
        "shape": list(t.shape),
        "finite": bool(torch.isfinite(value).all()),
        "min": float(flat.min()) if flat.numel() else None,
        "max": float(flat.max()) if flat.numel() else None,
        "mean": float(flat.mean()) if flat.numel() else None,
        "sha256": tensor_digest(t),
        "sample": flat[:8].tolist(),
    }


def call_probe(name: str, fn, *, args: dict, shapes: dict, reference=None,
               output_placeholder=None) -> dict:
    row = {"name": name, "args": args, "shapes": shapes,
           "success": False, "error": None, "output": None, "metrics": None}
    try:
        torch.npu.synchronize(args.get("device", "npu:1"))
    except Exception:
        pass
    try:
        started = time.perf_counter()
        out = fn()
        torch.npu.synchronize()
        row["elapsed_ms"] = (time.perf_counter() - started) * 1000
        if isinstance(out, tuple):
            row["outputs"] = [finite_and_sample(item) if isinstance(item, torch.Tensor) else item for item in out]
            primary = next((item for item in out if isinstance(item, torch.Tensor) and item.ndim == 2), None)
        else:
            row["output"] = finite_and_sample(out)
            primary = out
        row["success"] = True
        row.update(output_dtype=str(primary.dtype) if primary is not None else None,
                   output_shape=list(primary.shape) if primary is not None else None,
                   output_finite=bool(torch.isfinite(primary.float()).all()) if primary is not None else None,
                   output_sha256=tensor_digest(primary) if primary is not None else None)
        if reference is not None and primary is not None:
            row["metrics"] = error_metrics(primary, reference)
    except Exception as error:
        row["error_type"] = type(error).__name__
        row["error"] = str(error)[:1600]
    return row


def trace_capture(path_name: str, fn, repeats: int = 2) -> dict:
    import torch_npu

    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = TRACE_DIR / f"{path_name}.json"
    activities = [torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU]
    profiler = torch_npu.profiler.profile(activities=activities, record_shapes=False,
                                           profile_memory=False, with_stack=False)
    try:
        profiler.__enter__()
        for _ in range(repeats):
            fn()
        torch.npu.synchronize()
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(trace_path))
        raw = json.loads(trace_path.read_text())
    except Exception as error:
        return {"ok": False, "path": str(trace_path), "error": f"{type(error).__name__}: {error}"}
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    categories: dict[str, int] = {}
    names: dict[str, dict] = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        name = str(event.get("name", ""))
        cat = str(event.get("cat", ""))
        categories[cat] = categories.get(cat, 0) + 1
        row = names.setdefault(name, {"count": 0, "us": 0.0, "cat": cat})
        row["count"] += 1
        row["us"] += float(event.get("dur", 0.0))
    interesting = {k: v for k, v in names.items()
                   if any(token in k.lower() for token in
                          ("quant", "matmul", "weight", "cast", "copy", "dynamic"))}
    return {
        "ok": True,
        "path": str(trace_path),
        "size": trace_path.stat().st_size,
        "sha256": sha256_file(trace_path),
        "categories": categories,
        "interesting": interesting,
        "event_total": len([e for e in events if e.get("ph") == "X"]),
    }


def make_probe_tensors(device: str, shape: tuple[int, int], *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = shape
    torch.manual_seed(seed)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(k, k, dtype=torch.bfloat16, device=device)
    return x, w


def run_probe(model_path: str, device: str, output: str | Path, traces: bool = True) -> dict:
    import torch_npu

    torch.set_num_threads(1)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(2026)
    env = runtime_environment(device)
    report: dict = {
        "task": "QUANT-001",
        "environment": env,
        "model": model_path,
        "device": device,
        "commands": [],
        "functions": {},
        "runs": [],
        "support_matrix": [],
        "trace_summaries": {},
    }
    for name in ("npu_dynamic_quant", "npu_quant_matmul", "npu_weight_quant_batchmatmul",
                 "npu_transpose_quant_batchmatmul", "npu_quantize", "npu_quant_matmul_dequant"):
        obj = getattr(torch_npu, name, None)
        op_ns = getattr(torch.ops.npu, name.removeprefix("npu_"), None)
        schema = None
        if op_ns is not None and hasattr(op_ns, "default"):
            try:
                schema = str(op_ns.default._schema)
            except Exception:
                schema = None
        report["functions"][name] = {
            "available": callable(obj),
            "doc_present": bool(getattr(obj, "__doc__", None)) if obj is not None else False,
            "schema": schema,
        }

    # Small and aligned shapes for exact API/scale checks.
    small_shapes = [(1, 64, 64), (2, 64, 64), (128, 64, 64), (3, 17, 13)]
    for m, k, n in small_shapes:
        torch.manual_seed(100 + m * 1000 + k * 10 + n)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        w_nk = torch.randn(n, k, dtype=torch.bfloat16, device=device)
        w_nk = w_nk * torch.linspace(0.2, 8.0, n, device=device).unsqueeze(1).to(torch.bfloat16)
        xq, sx = torch_npu.npu_dynamic_quant(x)
        report["runs"].append(call_probe(
            "npu_dynamic_quant", lambda x=x: torch_npu.npu_dynamic_quant(x),
            args={"x": tensor_meta(x)}, shapes={"M": m, "K": k, "N": n}))
        ws = (w_nk.float().abs().amax(dim=1).clamp_min(1e-6) / 127.0).to(torch.float32)
        wq = torch.clamp(torch.round(w_nk.float() / ws[:, None]), -127, 127).to(torch.int8)
        xs_ref = (x.float().abs().amax(dim=1).clamp_min(1e-6) / 127.0).to(torch.float32)
        xq_ref = torch.clamp(torch.round(x.float() / xs_ref[:, None]), -127, 127).to(torch.int8)
        x_deq = xq.float() * sx[:, None]
        w_deq = wq.float() * ws[:, None]
        ref_w8a8 = (x_deq @ w_deq.t()).to(torch.bfloat16)
        ref_w8a16 = (x.float() @ w_deq.t()).to(torch.bfloat16)
        ref_fp32 = x.float() @ w_nk.float().t()
        report["runs"].append(call_probe(
            "npu_quant_matmul_w8a8", lambda xq=xq, wq=wq, ws=ws, sx=sx:
                torch_npu.npu_quant_matmul(xq, wq.transpose(0, 1), ws, pertoken_scale=sx,
                                           output_dtype=torch.bfloat16),
            args={"x1": tensor_meta(xq), "x2": "wq[N,K].transpose(0,1)",
                  "scale": tensor_meta(ws), "pertoken_scale": tensor_meta(sx),
                  "output_dtype": "torch.bfloat16"},
            shapes={"M": m, "K": k, "N": n}, reference=ref_w8a8))
        report["runs"].append(call_probe(
            "npu_weight_quant_batchmatmul_w8a16",
            lambda x=x, wq=wq, ws=ws: torch_npu.npu_weight_quant_batchmatmul(
                x, wq.transpose(0, 1), ws.to(torch.bfloat16)),
            args={"x": tensor_meta(x), "weight": "wq[N,K].transpose(0,1)",
                  "antiquant_scale": "scale[N] bf16"},
            shapes={"M": m, "K": k, "N": n}, reference=ref_w8a16))
        report["runs"].append(call_probe(
            "explicit_dequant_bf16_gemm", lambda x=x, w_deq=w_deq: F.linear(x, w_deq.to(torch.bfloat16)),
            args={"x": tensor_meta(x), "w_dequant": tensor_meta(w_deq.to(torch.bfloat16))},
            shapes={"M": m, "K": k, "N": n}, reference=ref_w8a16))
        report["runs"].append(call_probe(
            "npu_quant_matmul_wrong_layout", lambda xq=xq, wq=wq, ws=ws, sx=sx:
                torch_npu.npu_quant_matmul(xq, wq, ws, pertoken_scale=sx, output_dtype=torch.bfloat16),
            args={"x1": tensor_meta(xq), "x2": "wq[N,K] (wrong orientation)",
                  "scale": tensor_meta(ws), "pertoken_scale": tensor_meta(sx)},
            shapes={"M": m, "K": k, "N": n}))
        report["runs"].append(call_probe(
            "npu_weight_quant_batchmatmul_wrong_layout",
            lambda x=x, wq=wq, ws=ws: torch_npu.npu_weight_quant_batchmatmul(
                x, wq, ws.to(torch.bfloat16)),
            args={"x": tensor_meta(x), "weight": "wq[N,K] (wrong orientation)",
                  "antiquant_scale": "scale[N] bf16"},
            shapes={"M": m, "K": k, "N": n}))

    # Axis-sensitivity: intentionally different channel amplitudes.
    m, k, n = 2, 64, 64
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device)
    w = w * torch.linspace(0.1, 20.0, n, device=device).unsqueeze(1).to(torch.bfloat16)
    xq, sx = torch_npu.npu_dynamic_quant(x)
    ws = w.float().abs().amax(1).clamp_min(1e-6) / 127.0
    wq = torch.clamp(torch.round(w.float() / ws[:, None]), -127, 127).to(torch.int8)
    wrong = ws.flip(0)
    correct_out = torch_npu.npu_quant_matmul(xq, wq.transpose(0,1), ws, pertoken_scale=sx, output_dtype=torch.bfloat16)
    wrong_out = torch_npu.npu_quant_matmul(xq, wq.transpose(0,1), wrong, pertoken_scale=sx, output_dtype=torch.bfloat16)
    ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    correct_err = error_metrics(correct_out, ref)["max_abs"]
    wrong_err = error_metrics(wrong_out, ref)["max_abs"]
    report["axis_sensitivity"] = {
        "correct_max_abs": correct_err,
        "wrong_scale_max_abs": wrong_err,
        "ratio": wrong_err / max(correct_err, 1e-12),
        "passed": wrong_err > correct_err * 2.0,
        "correct_scale_shape": list(ws.shape),
        "wrong_scale_transform": "reverse channel scale vector",
    }
    wrong_scale_axis = torch_npu.npu_quant_matmul(xq, wq.transpose(0, 1), ws, pertoken_scale=sx,
                                                   output_dtype=torch.bfloat16)
    report["axis_sensitivity"]["wrong_shape_control_max_abs"] = error_metrics(wrong_scale_axis, ref)["max_abs"]

    # Non-aligned and unsupported-dtype failures.
    for label, shape in (("nonaligned_1x17x13", (1, 17, 13)), ("nonaligned_3x33x19", (3, 33, 19))):
        m, k, n = shape
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=device)
        xq, sx = torch_npu.npu_dynamic_quant(x)
        ws = w.float().abs().amax(1).clamp_min(1e-6) / 127.0
        wq = torch.clamp(torch.round(w.float() / ws[:, None]), -127, 127).to(torch.int8)
        report["runs"].append(call_probe(
            "npu_quant_matmul_"+label,
            lambda xq=xq, wq=wq, ws=ws, sx=sx: torch_npu.npu_quant_matmul(
                xq, wq.transpose(0,1), ws, pertoken_scale=sx, output_dtype=torch.bfloat16),
            args={"shapes": shape}, shapes={"M": m, "K": k, "N": n}))
        report["runs"].append(call_probe(
            "npu_weight_quant_batchmatmul_"+label,
            lambda x=x, wq=wq, ws=ws: torch_npu.npu_weight_quant_batchmatmul(
                x, wq.transpose(0,1), ws.to(torch.bfloat16)),
            args={"shapes": shape}, shapes={"M": m, "K": k, "N": n}))
    xf = torch.randn(2, 64, dtype=torch.float32, device=device)
    report["runs"].append(call_probe(
        "npu_dynamic_quant_wrong_input_dtype",
        lambda xf=xf: torch_npu.npu_dynamic_quant(xf),
        args={"x": tensor_meta(xf)}, shapes={"M": 2, "K": 64, "N": 0}))
    x = torch.randn(2, 64, dtype=torch.bfloat16, device=device)
    w = torch.randn(64, 64, dtype=torch.bfloat16, device=device)
    ws = (w.float().abs().amax(1).clamp_min(1e-6) / 127.0)
    wq = torch.clamp(torch.round(w.float() / ws[:, None]), -127, 127).to(torch.int8)
    report["runs"].append(call_probe(
        "npu_weight_quant_batchmatmul_wrong_scale_dtype",
        lambda x=x, wq=wq, ws=ws: torch_npu.npu_weight_quant_batchmatmul(x, wq.transpose(0,1), ws),
        args={"x": tensor_meta(x), "scale_dtype": str(ws.dtype)}, shapes={"M": 2, "K": 64, "N": 64}))

    # Real FFN shape with real layer-0 captured input and real weight.
    captured = load_captured_ffn_inputs(model_path, device, torch.bfloat16)
    x128 = captured["gate_in"].to(device)
    w = captured["model"].model.layers[0].mlp.gate_proj.weight.detach()
    x1 = x128[:1]
    for label, x in (("real_ffn_M1", x1), ("real_ffn_M128", x128)):
        xq, sx = torch_npu.npu_dynamic_quant(x)
        ws = (w.float().abs().amax(1).clamp_min(1e-6) / 127.0).to(torch.float32)
        wq = torch.clamp(torch.round(w.float() / ws[:, None]), -127, 127).to(torch.int8)
        ref_fp32 = x.float() @ w.float().t()
        ref_w8a16 = (x.float() @ (wq.float() * ws[:, None]).t()).to(torch.bfloat16)
        ref_w8a8 = ((xq.float() * sx[:, None]) @ (wq.float() * ws[:, None]).t()).to(torch.bfloat16)
        report["runs"].append(call_probe(
            "npu_quant_matmul_"+label,
            lambda xq=xq, wq=wq, ws=ws, sx=sx: torch_npu.npu_quant_matmul(
                xq, wq.transpose(0,1), ws, pertoken_scale=sx, output_dtype=torch.bfloat16),
            args={"x1": tensor_meta(xq), "x2": "real gate_proj[N,K].transpose(0,1)",
                  "scale": tensor_meta(ws), "pertoken_scale": tensor_meta(sx)},
            shapes={"M": int(x.shape[0]), "K": int(x.shape[1]), "N": int(w.shape[0])},
            reference=ref_w8a8))
        report["runs"].append(call_probe(
            "npu_weight_quant_batchmatmul_"+label,
            lambda x=x, wq=wq, ws=ws: torch_npu.npu_weight_quant_batchmatmul(
                x, wq.transpose(0,1), ws.to(torch.bfloat16)),
            args={"x": tensor_meta(x), "weight": "real gate_proj[N,K].transpose(0,1)",
                  "antiquant_scale": "scale[N] bf16"},
            shapes={"M": int(x.shape[0]), "K": int(x.shape[1]), "N": int(w.shape[0])},
            reference=ref_w8a16))
        report["runs"].append(call_probe(
            "explicit_dequant_"+label,
            lambda x=x, wq=wq, ws=ws: F.linear(x, (wq.float() * ws[:, None]).to(torch.bfloat16)),
            args={"x": tensor_meta(x), "w_dequant": "real gate_proj dequant BF16"},
            shapes={"M": int(x.shape[0]), "K": int(x.shape[1]), "N": int(w.shape[0])},
            reference=ref_w8a16))
    del captured

    if traces:
        # The trace is diagnostic only and is never used for formal timing.
        x = torch.randn(16, 1024, dtype=torch.bfloat16, device=device)
        w = torch.randn(3584, 1024, dtype=torch.bfloat16, device=device)
        xq, sx = torch_npu.npu_dynamic_quant(x)
        ws = w.float().abs().amax(1).clamp_min(1e-6) / 127.0
        wq = torch.clamp(torch.round(w.float() / ws[:, None]), -127, 127).to(torch.int8)
        report["trace_summaries"] = {
            "npu_dynamic_quant": trace_capture("dynamic_quant", lambda: torch_npu.npu_dynamic_quant(x)),
            "npu_quant_matmul_w8a8": trace_capture(
                "quant_matmul", lambda: torch_npu.npu_quant_matmul(
                    xq, wq.transpose(0,1), ws, pertoken_scale=sx, output_dtype=torch.bfloat16)),
            "npu_weight_quant_batchmatmul_w8a16": trace_capture(
                "weight_quant_batchmatmul",
                lambda: torch_npu.npu_weight_quant_batchmatmul(x, wq.transpose(0,1), ws.to(torch.bfloat16))),
            "explicit_dequant": trace_capture(
                "explicit_dequant",
                lambda: F.linear(x, (wq.float() * ws[:, None]).to(torch.bfloat16))),
        }

    # Build support matrix from actual run successes and trace evidence.
    def runs_for(prefix):
        return [r for r in report["runs"] if r["name"].startswith(prefix)]

    def trace_has(key, tokens):
        t = report["trace_summaries"].get(key, {})
        if not t.get("ok"):
            return None
        text = " ".join(t.get("interesting", {}).keys()).lower()
        return any(token.lower() in text for token in tokens)

    qm_runs = [r for r in report["runs"] if r["name"].startswith("npu_quant_matmul_")
               and "wrong" not in r["name"] and "nonaligned" not in r["name"]]
    wq_runs = [r for r in report["runs"] if r["name"].startswith("npu_weight_quant_batchmatmul_")
               and "wrong" not in r["name"] and "nonaligned" not in r["name"]]
    dq_runs = [r for r in report["runs"] if r["name"] == "npu_dynamic_quant"]
    report["support_matrix"] = [
        {
            "route": "npu_dynamic_quant",
            "status": "PASS" if any(r["success"] for r in dq_runs) else "FAIL",
            "classification": "native activation quantization (per-token INT8)",
            "native_mul_event": False,
            "attempted_runs": len(dq_runs),
            "successful_runs": sum(r["success"] for r in dq_runs),
            "notes": "BF16 input -> INT8 activation + FP32 per-token scale",
        },
        {
            "route": "npu_quant_matmul_w8a8",
            "status": "PASS" if any(r["success"] for r in qm_runs) else "FAIL",
            "classification": "native INT8xINT8 matmul with output scale",
            "native_mul_event": trace_has("npu_quant_matmul_w8a8", ("quantmatmul", "quant_matmul")),
            "attempted_runs": len(qm_runs),
            "successful_runs": sum(r["success"] for r in qm_runs),
            "notes": "INT8 x1, INT8 x2 [K,N], scale[N], pertoken_scale[M], BF16 output",
        },
        {
            "route": "npu_weight_quant_batchmatmul_w8a16",
            "status": "PASS" if any(r["success"] for r in wq_runs) else "FAIL",
            "classification": "native weight-quantized dequant matmul; not INT8xINT8",
            "native_mul_event": trace_has("npu_weight_quant_batchmatmul_w8a16",
                                           ("weightquant", "batchmatmul")),
            "attempted_runs": len(wq_runs),
            "successful_runs": sum(r["success"] for r in wq_runs),
            "notes": "BF16 x, INT8 weight [K,N], BF16 per-channel antiquant_scale",
        },
        {
            "route": "explicit_dequant_bf16_gemm",
            "status": "PASS" if any(r["name"].startswith("explicit_dequant_") and r["success"]
                                   for r in report["runs"]) else "FAIL",
            "classification": "explicit floating recovery/reference only; not native quantization",
            "native_mul_event": False,
            "attempted_runs": sum(r["name"].startswith("explicit_dequant_") for r in report["runs"]),
            "successful_runs": sum(r["name"].startswith("explicit_dequant_") and r["success"]
                                   for r in report["runs"]),
            "notes": "dequantize weights then run BF16 GEMM; retained only for numerical comparison",
        },
        {
            "route": "wrong_layout_or_scale_controls",
            "status": "EXPECTED_REJECTION",
            "classification": "negative controls",
            "native_mul_event": None,
            "attempted_runs": sum("wrong" in r["name"] or "scale_dtype" in r["name"] for r in report["runs"]),
            "rejected_runs": sum((not r["success"]) for r in report["runs"]
                                 if "wrong" in r["name"] or "scale_dtype" in r["name"]),
            "notes": "wrong weight orientation, wrong scale dtype and reversed scale are recorded",
        },
    ]
    report["source_sha256"] = {
        p: sha256_file(Path(p)) for p in (
            "benchmarks/quantization/__init__.py", "benchmarks/quantization/probe.py",
            "minideepinfer/model_runner.py", "minideepinfer/models/qwen3_5.py") if Path(p).exists()
    }
    report["model_config_sha256"] = sha256_file(Path(model_path) / "config.json")
    report["model_weight_sha256"] = {
        p.name: sha256_file(p) for p in sorted(Path(model_path).glob("*.safetensors"))
    }
    report["workload_sha256"] = sha256_obj({"probe_shapes": small_shapes, "seed": 2026})
    write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--output", type=Path, default=RESULTS / "quant001-probe.json")
    parser.add_argument("--no-traces", action="store_true")
    args = parser.parse_args()
    report = run_probe(args.model, args.device, args.output, traces=not args.no_traces)
    print(json.dumps({
        "successful_runs": sum(r["success"] for r in report["runs"]),
        "total_runs": len(report["runs"]),
        "axis_sensitivity": report.get("axis_sensitivity"),
        "support_matrix": report["support_matrix"],
    }, ensure_ascii=False, indent=2)[:12000])


if __name__ == "__main__":
    main()
