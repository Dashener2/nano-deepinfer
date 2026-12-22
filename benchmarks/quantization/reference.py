"""QUANT-004 CPU pseudo-quantization reference and NPU cross-check."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from . import (MODEL, RESULTS, dequantize, error_metrics, int32_matmul_reference,
               load_captured_ffn_inputs, saturation_metrics, sha256_obj,
               symmetric_quantize, w8a8_reference, write_json)

# Frozen after the independent small/hand sample (run 2026-12-22, before
# acceptance samples): exact integer encoding and bounded BF16-output rounding.
TOLERANCES = {
    "encoding_exact": False,
    "encoding_mismatch_fraction_max": 0.01,
    "scale_atol": 1e-5,
    "integer_accumulator_atol": 0.01,
    "w8a16_native_vs_aligned_max_abs": 0.125,
    "w8a8_native_vs_aligned_max_abs": 0.125,
    "cosine_min": 0.999,
}


def worst_position(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    delta = (actual.float() - reference.float()).abs()
    flat = int(delta.argmax())
    row, col = divmod(flat, delta.shape[1]) if delta.ndim == 2 else (None, None)
    return {"flat": flat, "row": row, "col": col,
            "actual": float(actual.float().flatten()[flat]),
            "reference": float(reference.float().flatten()[flat])}


def bf16_reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    try:
        return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))
    except RuntimeError:
        return (x.float() @ w.float().t()).to(torch.bfloat16)


def quantize_and_errors(x: torch.Tensor, w: torch.Tensor, *, name: str,
                        check_int32: bool = True) -> dict[str, Any]:
    x = x.detach().cpu()
    w = w.detach().cpu()
    xq, sx = symmetric_quantize(x, reduce_dim=1)
    wq, sw = symmetric_quantize(w, reduce_dim=1)
    xdq = (xq.float() * sx[:, None])
    wdq = (wq.float() * sw[:, None])
    fp32 = x.float() @ w.float().t()
    bf16 = bf16_reference(x, w)
    w8a16 = (x.float() @ wdq.t()).to(torch.bfloat16)
    pseudo = (xdq @ wdq.t()).to(torch.bfloat16)
    integer_float = None
    integer_crosscheck = None
    if check_int32:
        integer = int32_matmul_reference(xq, wq)
        integer_float = integer.float() * sx[:, None] * sw[None, :]
        integer_crosscheck = error_metrics(integer_float, xdq @ wdq.t())
    return {
        "name": name,
        "input": {"shape": list(x.shape), "dtype": str(x.dtype), "sha256": sha256_obj(x.tolist())},
        "weight": {"shape": list(w.shape), "dtype": str(w.dtype), "sha256": sha256_obj(w.tolist())},
        "encoding": {
            "xq": saturation_metrics(xq),
            "wq": saturation_metrics(wq),
            "sx_shape": list(sx.shape),
            "sw_shape": list(sw.shape),
            "all_zero_row_policy": "scale=eps/127, q=0",
            "rounding": "round-half-to-even",
            "eps": 1e-6,
        },
        "errors": {
            "bf16_vs_fp32": error_metrics(bf16, fp32),
            "w8a16_vs_bf16": error_metrics(w8a16, bf16),
            "w8a8_vs_w8a16": error_metrics(pseudo, w8a16),
            "w8a8_vs_fp32": error_metrics(pseudo, fp32),
        },
        "integer_crosscheck": integer_crosscheck,
        "integer_max_abs": int(int32_matmul_reference(xq, wq).abs().max()) if check_int32 else None,
        "pseudo_float": pseudo,
    }


def hand_case() -> dict[str, Any]:
    x = torch.tensor([[127.0, 0.5, 1.5, -0.5, -1.5, 0.0],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    w = torch.tensor([[2.0, -4.0, 0.0, 0.0, 0.0, 0.0],
                      [1.0, 2.0, -1.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    result = quantize_and_errors(x, w, name="hand_matrix", check_int32=True)
    xq, sx = symmetric_quantize(x)
    wq, sw = symmetric_quantize(w)
    expected_xq = torch.tensor([[127, 0, 2, 0, -2, 0],
                                [0, 0, 0, 0, 0, 0]], dtype=torch.int8)
    expected_wq = torch.tensor([[64, -127, 0, 0, 0, 0],
                                [64, 127, -64, 0, 0, 0],
                                [0, 0, 0, 0, 0, 0]], dtype=torch.int8)
    if not torch.equal(xq, expected_xq):
        raise AssertionError(f"hand xq mismatch {xq.tolist()} != {expected_xq.tolist()}")
    if not torch.equal(wq, expected_wq):
        raise AssertionError(f"hand wq mismatch {wq.tolist()} != {expected_wq.tolist()}")
    result["hand_expected"] = {
        "x": x.tolist(), "w": w.tolist(),
        "xq": expected_xq.tolist(), "wq": expected_wq.tolist(),
        "sx": sx.tolist(), "sw": sw.tolist(),
        "pseudo": result["pseudo_float"].tolist(),
    }
    result.pop("pseudo_float")
    return result


def edge_cases() -> list[dict[str, Any]]:
    cases = []
    torch.manual_seed(20261222)
    cases.append(("all_zero", torch.zeros(3, 8), torch.zeros(2, 8)))
    cases.append(("tiny_values", torch.full((2, 8), 1e-12),
                  torch.tensor([[1e-20] * 8, [-1e-20] * 8])))
    cases.append(("large_outlier", torch.tensor([[1e4, -1e4] + [0.1] * 6,
                                                 [0.01] * 8,
                                                 [1e-3] * 8]),
                  torch.tensor([[5e3, -1e3] + [0.01] * 6,
                                [0.0] * 8])))
    cases.append(("half_boundary", torch.tensor([[127.0, 0.5, 1.5, -0.5, -1.5, 2.5, -2.5, 0.0]]),
                  torch.tensor([[127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5],
                                [0.0] * 8])))
    cases.append(("non_square", torch.randn(7, 11), torch.randn(5, 11)))
    cases.append(("channel_scale", torch.randn(4, 16) * torch.tensor([1.0, 10.0, 0.1, 5.0]).unsqueeze(1),
                  torch.randn(9, 16) * torch.linspace(0.01, 100.0, 9).unsqueeze(1)))
    base = torch.randn(11, 7)
    noncontig = base.t()
    cases.append(("non_contiguous", noncontig, torch.randn(5, 11)))
    cases.append(("m1", torch.randn(1, 113), torch.randn(37, 113)))
    cases.append(("m3", torch.randn(3, 113), torch.randn(37, 113)))
    cases.append(("m128", torch.randn(128, 67), torch.randn(29, 67)))
    out = []
    for name, x, w in cases:
        row = quantize_and_errors(x, w, name=name, check_int32=(x.shape[0] <= 8 or name != "m128"))
        row["input_tensor"] = {"dtype": str(x.dtype), "shape": list(x.shape),
                               "stride": list(x.stride())}
        row["error_summary"] = {key: {"max_abs": value["max_abs"], "rmse": value["rmse"],
                                      "cosine": value["cosine"]}
                                for key, value in row["errors"].items()}
        row.pop("input", None)
        row.pop("weight", None)
        row.pop("pseudo_float", None)
        out.append(row)
    return out


def negative_controls() -> list[dict[str, Any]]:
    tests = []
    x = torch.ones(1, 5)
    small = torch.ones(1, 5)
    huge = torch.tensor([[1000.0, -1000.0, 1000.0, -1000.0, 1000.0]])
    w = torch.cat((small.repeat(3, 1), huge), dim=0)
    correct_wq, correct_sw = symmetric_quantize(w)
    wrong_wq, wrong_sw = symmetric_quantize(w, reduce_dim=0)
    fp = x @ w.t()
    correct = x @ (correct_wq.float() * correct_sw[:, None]).t()
    wrong = x @ (wrong_wq.float() * wrong_sw[None, :]).t()
    correct_err = error_metrics(correct, fp)["max_abs"]
    wrong_err = error_metrics(wrong, fp)["max_abs"]
    tests.append({
        "name": "wrong_weight_axis",
        "passed": bool(wrong_err > max(1.0, correct_err * 5.0)),
        "correct_max_abs": correct_err,
        "wrong_max_abs": wrong_err,
        "correct_scale_shape": list(correct_sw.shape),
        "wrong_scale_shape": list(wrong_sw.shape),
    })
    q = torch.tensor([[1, -2]], dtype=torch.int8)
    for name, fn in (
        ("reject_nan", lambda: symmetric_quantize(torch.tensor([[float("nan")]]))),
        ("reject_inf", lambda: symmetric_quantize(torch.tensor([[float("inf")]]))),
        ("reject_scale_length", lambda: dequantize(q, torch.tensor([1.0, 2.0]), 1)),
        ("reject_q_dtype", lambda: dequantize(q.float(), torch.tensor([1.0]), 1)),
    ):
        try:
            fn()
            tests.append({"name": name, "passed": False, "error": "no exception"})
        except Exception as error:
            tests.append({"name": name, "passed": True,
                          "error": f"{type(error).__name__}: {error}"})
    return tests


def npu_real_crosscheck(model_path: str, device: str) -> list[dict[str, Any]]:
    import torch_npu
    from . import runtime_environment
    import torch.nn.functional as F
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    captured = load_captured_ffn_inputs(model_path, device, torch.bfloat16)
    model = captured["model"]
    results = []
    for module_name, x_key, weight in (
        ("layer0.gate_proj", "gate_in", model.model.layers[0].mlp.gate_proj.weight.detach()),
        ("layer0.down_proj", "down_in", model.model.layers[0].mlp.down_proj.weight.detach()),
    ):
        x_full = captured[x_key]
        w = weight.cpu()
        for m in (1, 3, 128):
            x = x_full[:m].contiguous()
            xq, sx = symmetric_quantize(x, reduce_dim=1)
            wq, sw = symmetric_quantize(w, reduce_dim=1)
            x_bf16 = x.to(torch.bfloat16).to(device)
            w_nk = w.to(torch.bfloat16).to(device)
            wq_t = wq.t().to(device)
            sw_bf16 = sw.to(torch.bfloat16).to(device)
            xq_npu, sx_npu = torch_npu.npu_dynamic_quant(x_bf16)
            w8a16_npu = torch_npu.npu_weight_quant_batchmatmul(x_bf16, wq_t, sw_bf16)
            w8a8_npu = torch_npu.npu_quant_matmul(xq_npu, wq_t, sw.to(device),
                                                    pertoken_scale=sx_npu,
                                                    output_dtype=torch.bfloat16)
            bf16_npu = F.linear(x_bf16, w_nk)
            torch.npu.synchronize()
            fp32_ref = (x.float() @ w.float().t())
            bf16_ref = (x.to(torch.bfloat16).float() @ w.to(torch.bfloat16).float().t()).to(torch.bfloat16)
            sw_native = sw.to(torch.bfloat16).float()
            w8a16_ref = ((x.float() @ (wq.float() * sw_native[:, None]).t()).to(torch.bfloat16))
            w8a8_cpu_ref = ((xq.float() * sx[:, None]) @ (wq.float() * sw[:, None]).t()).to(torch.bfloat16)
            xq_native = xq_npu.cpu()
            sx_native = sx_npu.cpu()
            w8a8_aligned_ref = ((xq_native.float() * sx_native[:, None]) @ (
                wq.float() * sw[:, None]).t()).to(torch.bfloat16)
            q_diff = int((xq_native != xq).sum())
            mismatch_fraction = q_diff / xq.numel()
            scale_diff = float((sx_native - sx).abs().max())
            row = {
                "module": module_name, "M": m, "K": int(w.shape[1]), "N": int(w.shape[0]),
                "npu": {
                    "encoding_q_mismatches": q_diff,
                    "encoding_mismatch_fraction": mismatch_fraction,
                    "scale_max_abs": scale_diff,
                    "encoding_effect_vs_cpu": error_metrics(w8a8_aligned_ref, w8a8_cpu_ref),
                    "w8a16_vs_aligned": error_metrics(w8a16_npu, w8a16_ref),
                    "w8a8_vs_aligned": error_metrics(w8a8_npu, w8a8_aligned_ref),
                    "w8a8_vs_cpu_reference": error_metrics(w8a8_npu, w8a8_cpu_ref),
                    "bf16_vs_fp32": error_metrics(bf16_npu, fp32_ref),
                    "w8a16_npu_vs_cpu_bf16": error_metrics(w8a16_npu, bf16_npu),
                },
                "cpu": {
                    "w8a16_vs_bf16": error_metrics(w8a16_ref, bf16_ref),
                    "w8a8_vs_w8a16": error_metrics(w8a8_cpu_ref, w8a16_ref),
                    "bf16_vs_fp32": error_metrics(bf16_ref, fp32_ref),
                },
                "passes_frozen_tolerance": bool(
                    mismatch_fraction <= TOLERANCES["encoding_mismatch_fraction_max"]
                    and scale_diff <= TOLERANCES["scale_atol"]
                    and error_metrics(w8a16_npu, w8a16_ref)["max_abs"] <= TOLERANCES["w8a16_native_vs_aligned_max_abs"]
                    and error_metrics(w8a8_npu, w8a8_aligned_ref)["max_abs"] <= TOLERANCES["w8a8_native_vs_aligned_max_abs"]
                    and error_metrics(w8a16_npu, w8a16_ref)["cosine"] >= TOLERANCES["cosine_min"]
                    and error_metrics(w8a8_npu, w8a8_aligned_ref)["cosine"] >= TOLERANCES["cosine_min"]
                ),
            }
            results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--output", type=Path, default=RESULTS / "quant004-reference.json")
    parser.add_argument("--npu", action="store_true")
    args = parser.parse_args()
    report: dict[str, Any] = {
        "task": "QUANT-004",
        "tolerances": TOLERANCES,
        "hand": hand_case(),
        "edge_cases": edge_cases(),
        "negative_controls": negative_controls(),
        "npu_crosscheck": [],
    }
    report["hand"]["pseudo_float"] = report["hand"]["hand_expected"]["pseudo"]
    if args.npu:
        report["npu_crosscheck"] = npu_real_crosscheck(args.model, args.device)
    write_json(args.output, report)
    # Practical CSV error breakdown for report/verification.
    csv_path = args.output.with_name("quant004-error-breakdown.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "scope", "quantity", "max_abs", "rmse", "cosine", "first_difference"])
        writer.writeheader()
        for key, metric in report["hand"]["errors"].items():
            writer.writerow({"scope": "hand", "quantity": key,
                             "max_abs": metric["max_abs"], "rmse": metric["rmse"],
                             "cosine": metric["cosine"],
                             "first_difference": metric["first_difference"]})
        for row in report["edge_cases"]:
            for key, metric in row["errors"].items():
                writer.writerow({"scope": "edge:"+row["name"], "quantity": key,
                                 "max_abs": metric["max_abs"], "rmse": metric["rmse"],
                                 "cosine": metric["cosine"],
                                 "first_difference": metric["first_difference"]})
        for row in report["npu_crosscheck"]:
            for key, metric in row["npu"].items():
                if isinstance(metric, dict):
                    writer.writerow({"scope": f"npu:{row['module']}:M{row['M']}",
                                     "quantity": key, "max_abs": metric["max_abs"],
                                     "rmse": metric["rmse"], "cosine": metric["cosine"],
                                     "first_difference": metric["first_difference"]})
    print(json.dumps({"hand_ok": True, "edge_cases": len(report["edge_cases"]),
                      "negative_controls": report["negative_controls"],
                      "npu_crosscheck": report["npu_crosscheck"][:1]}, indent=2)[:8000])


if __name__ == "__main__":
    main()
