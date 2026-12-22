"""QUANT-001..004 independent CPU-only verifier and corruption demo."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

RESULTS = Path("docs/new_job/quantization/round01/results")
REQUIRED_PATHS = ("FP32", "BF16", "W8A16", "W8A8_core", "W8A8_full")
PATHS = REQUIRED_PATHS
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
M_VALUES = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512)
SCENARIOS = {
    "single128": dict(count=65, batch=1),
    "batch3_128": dict(count=65, batch=3),
    "single2048": dict(count=33, batch=1),
}
FROZEN_TOLERANCES = {
    "encoding_exact": False,
    "encoding_mismatch_fraction_max": 0.01,
    "scale_atol": 1e-5,
    "integer_accumulator_atol": 0.01,
    "w8a16_native_vs_aligned_max_abs": 0.125,
    "w8a8_native_vs_aligned_max_abs": 0.125,
    "cosine_min": 0.999,
}
NUMERIC_MAX_ABS = 0.25
NUMERIC_COSINE_MIN = 0.999


class VerificationError(AssertionError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def load(path: Path) -> Any:
    require(path.exists(), f"missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    require(bool(ordered), "empty percentile input")
    pos = q * (len(ordered) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def close(a: float, b: float, *, rel: float = 1e-6, abs_tol: float = 1e-5) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_tol)


def recompute_hand(x: list[list[float]], w: list[list[float]]) -> dict[str, Any]:
    eps = 1e-6
    def quant(matrix):
        q, scales = [], []
        for row in matrix:
            scale = max(max((abs(v) for v in row), default=0.0), eps) / 127.0
            scales.append(scale)
            q.append([max(-127, min(127, int(round(v / scale)))) for v in row])
        return q, scales
    xq, sx = quant(x)
    wq, sw = quant(w)
    out = []
    for i in range(len(x)):
        row = []
        for j in range(len(w)):
            row.append(sum((xq[i][k] * sx[i]) * (wq[j][k] * sw[j]) for k in range(len(x[0]))))
        out.append(row)
    return {"xq": xq, "wq": wq, "sx": sx, "sw": sw, "pseudo": out}


def validate_quant001(results: Path) -> dict[str, Any]:
    data = load(results / "quant001-probe.json")
    require(data.get("task") == "QUANT-001", "quant001 task label")
    functions = data["functions"]
    for name in ("npu_dynamic_quant", "npu_quant_matmul", "npu_weight_quant_batchmatmul"):
        require(functions.get(name, {}).get("available") is True, f"function unavailable: {name}")
    traces = data["trace_summaries"]
    def has_event(key: str, token: str) -> bool:
        trace = traces.get(key, {})
        if not trace.get("ok"):
            return False
        return any(token.lower() in str(name).lower()
                   for name, row in trace.get("interesting", {}).items()
                   if isinstance(row, dict) and row.get("cat") != "cpu_op")
    require(has_event("npu_quant_matmul_w8a8", "QuantBatchMatmulV3"),
            "W8A8 native device event not evidenced")
    require(has_event("npu_weight_quant_batchmatmul_w8a16", "WeightQuantBatchMatmulV2"),
            "W8A16 native device event not evidenced")
    support = {row["route"]: row for row in data["support_matrix"]}
    require(support["npu_quant_matmul_w8a8"]["native_mul_event"] is True,
            "W8A8 support matrix must report native event")
    require(support["npu_weight_quant_batchmatmul_w8a16"]["native_mul_event"] is True,
            "W8A16 support matrix must report native event")
    require(bool(data.get("axis_sensitivity", {}).get("passed")),
            "axis sensitivity check did not pass")
    require(data["axis_sensitivity"]["ratio"] >= 2.0, "axis sensitivity ratio too small")
    rejected = [r for r in data["runs"] if not r["success"]]
    require(len(rejected) >= 3, "expected explicit negative controls to be rejected")
    require(any("wrong_layout" in r["name"] for r in rejected), "wrong layout was not rejected")
    require(any("wrong_scale_dtype" in r["name"] for r in rejected), "wrong scale dtype was not rejected")
    real = [r for r in data["runs"] if r["name"].startswith("npu_quant_matmul_real_ffn_")
            or r["name"].startswith("npu_weight_quant_batchmatmul_real_ffn_")]
    require(len(real) == 4 and all(r["success"] and r["output_finite"] for r in real),
            "real FFN probe must execute and be finite")
    return {
        "support": {k: v["status"] for k, v in support.items()},
        "successful_runs": sum(r["success"] for r in data["runs"]),
        "total_runs": len(data["runs"]),
        "rejected_controls": len(rejected),
        "axis_ratio": data["axis_sensitivity"]["ratio"],
    }


def validate_quant002(results: Path) -> dict[str, Any]:
    data = load(results / "quant002-baseline.json")
    require(data["task"] == "QUANT-002", "quant002 task label")
    require(set(data["scenarios"]) == set(SCENARIOS), "baseline scenario set mismatch")
    require(data.get("gdn_batched") is False, "baseline GDN switch must be consistently off")
    trials = data["trials"]
    metrics_summary = {}
    for scenario, spec in SCENARIOS.items():
        for dtype in ("float32", "bfloat16"):
            rows = [r for r in trials if r["scenario"] == scenario and r["dtype"] == dtype]
            warm = [r for r in rows if r["group"] < 0]
            formal = [r for r in rows if r["group"] >= 0]
            require(len(warm) >= 2 and len(formal) == 5,
                    f"{scenario}/{dtype}: warmup/formal count")
            require(sorted(r["group"] for r in formal) == [0, 1, 2, 3, 4],
                    f"{scenario}/{dtype}: formal groups")
            for group in range(5):
                row = next(r for r in formal if r["group"] == group)
                expected_first = "float32" if group % 2 == 0 else "bfloat16"
                require(row["order"] == group * 2 + (0 if dtype == expected_first else 1),
                        f"{scenario}/{dtype}: AB/BA order")
            for row in rows:
                m = row["metrics"]
                pr = row["per_request"]
                require(len(pr) == spec["batch"], f"{scenario}/{dtype}: request count")
                stamps = []
                ttfts = []
                gaps = []
                for request, item in pr.items():
                    s = item["deliveries_ns"]
                    require(len(s) == spec["count"], f"{scenario}/{dtype}: delivery count")
                    require(all(s[i] < s[i + 1] for i in range(len(s) - 1)),
                            f"{scenario}/{dtype}: delivery clock order")
                    require(s[0] >= row["starts_ns"] and s[-1] <= row["ends_ns"],
                            f"{scenario}/{dtype}: delivery bounds")
                    gaps.extend((b - a) / 1e6 for a, b in zip(s, s[1:]))
                    ttfts.append((s[0] - row["starts_ns"]) / 1e6)
                    stamps.append(s)
                total = spec["batch"] * spec["count"]
                first = min(s[0] for s in stamps)
                last = max(s[-1] for s in stamps)
                steady = (total - spec["batch"]) * 1e9 / (last - first)
                full = total * 1e9 / (row["ends_ns"] - row["starts_ns"])
                checks = {
                    "ttft_ms": median(ttfts),
                    "e2e_ms": (row["ends_ns"] - row["starts_ns"]) / 1e6,
                    "itl_median_ms": percentile(gaps, .5),
                    "itl_p95_ms": percentile(gaps, .95),
                    "max_itl_ms": max(gaps),
                    "itl_count": len(gaps),
                    "steady_decode_tps": steady,
                    "full_tps": full,
                    "full_tokens": total,
                    "delivery_count": total,
                    "request_count": spec["batch"],
                }
                for key, expected in checks.items():
                    require(close(m[key], expected, rel=1e-7, abs_tol=1e-6),
                            f"{scenario}/{dtype}: {key} mismatch {m[key]} != {expected}")
                require(row["complete"] and row["resources_clean"],
                        f"{scenario}/{dtype}: terminal or cleanup failure")
            matches = [r["output_match"] for r in formal]
            if not (scenario == "batch3_128" and dtype == "bfloat16"):
                require(all(matches), f"{scenario}/{dtype}: output mismatch not expected")
            else:
                require(not all(matches), "BF16 batch3 divergence must be recorded, not claimed matched")
                require(any(0 in r["output_first_differences"] for r in formal),
                        "BF16 batch3 first difference missing")
            # Recompute summary medians/min/max.
            reported = data["summary"][scenario]["dtypes"][dtype]["metrics"]
            for key, summary_row in reported.items():
                vals = [r["metrics"][key] for r in formal]
                require(close(summary_row["median"], median(vals), rel=1e-7, abs_tol=1e-6),
                        f"{scenario}/{dtype}: summary median {key}")
                require(close(summary_row["min"], min(vals), rel=1e-7, abs_tol=1e-6),
                        f"{scenario}/{dtype}: summary min {key}")
                require(close(summary_row["max"], max(vals), rel=1e-7, abs_tol=1e-6),
                        f"{scenario}/{dtype}: summary max {key}")
            metrics_summary[f"{scenario}/{dtype}"] = {
                "itl_p95_ms": data["summary"][scenario]["dtypes"][dtype]["metrics"]["itl_p95_ms"]["median"],
                "ttft_ms": data["summary"][scenario]["dtypes"][dtype]["metrics"]["ttft_ms"]["median"],
                "steady_decode_tps": data["summary"][scenario]["dtypes"][dtype]["metrics"]["steady_decode_tps"]["median"],
                "full_tps": data["summary"][scenario]["dtypes"][dtype]["metrics"]["full_tps"]["median"],
                "output_match_all": all(matches),
            }
    catalog = load(results / "quant002-layers.json")
    for dtype in ("float32", "bfloat16"):
        cat = catalog["dtypes"][dtype]
        require(len(cat["rows"]) == 187, f"{dtype}: expected 187 Linear modules")
        require(cat["summary"]["tied_linear_modules"] == ["lm_head"], f"{dtype}: tied lm_head missing")
        require(cat["summary"]["ffn_modules"] == 72, f"{dtype}: FFN count")
        require(cat["summary"]["model_unique_params"] == 752393024, f"{dtype}: model total params")
        for row in cat["rows"]:
            require(row["single128_prefill_calls"] >= 1 and row["single128_decode_calls"] >= 1,
                    f"{dtype}: missing observed linear calls {row['path']}")
    for dtype in ("float32", "bfloat16"):
        profile = load(results / f"quant002-profile-{dtype}.json")
        for phase, expected_calls in (("prefill", 187), ("decode", 187 * 8)):
            win = profile["windows"][phase]
            require(win["runner_cleanup"] is True, f"{dtype}/{phase}: cleanup")
            assoc = win["linear_association"]
            require(assoc.get("matched") is True and assoc.get("expected") == expected_calls
                    and assoc.get("found") == expected_calls,
                    f"{dtype}/{phase}: linear event association")
            require(win["trace"]["device_union_ms"] > 0 and win["trace"]["device_event_count"] > 0,
                    f"{dtype}/{phase}: empty trace")
            require(any(k == "matmul" for k in win["trace"]["categories"]),
                    f"{dtype}/{phase}: no matmul device events")
            require(len(assoc.get("layer_rows", [])) == 24, f"{dtype}/{phase}: layer rows")
    return metrics_summary


def validate_quant003(results: Path) -> dict[str, Any]:
    data = load(results / "quant003-bench.json")
    require(data["task"] == "QUANT-003", "quant003 task label")
    require(data["protocol"]["warmups"] == 2 and data["protocol"]["repeats"] == 5,
            "quant003 protocol must use 2 warmups and 5 formal groups")
    require(tuple(data["m_values"]) == M_VALUES, "quant003 M shape set mismatch")
    cells = data["cells"]
    require(len(cells) == len(PROJECTIONS) * len(M_VALUES),
            "quant003 matrix is incomplete")
    by_key = {}
    for cell in cells:
        key = (cell["projection"], cell["M"])
        require(key not in by_key, f"duplicate cell {key}")
        by_key[key] = cell
        require(cell["window_iters"] > 0, "missing window iterations")
        require(bool(cell.get("packed", {}).get("weight_layout")), "missing weight layout evidence")
        require(cell["packed"].get("prepack_ms", 0) > 0, "missing weight prepack cost")
        for path in REQUIRED_PATHS:
            warm = cell["warmups"].get(path, [])
            trials = cell["trials"].get(path, [])
            require(len(warm) == 2 and all(w.get("excluded") for w in warm),
                    f"{key}/{path}: warmup records")
            require(len(trials) == 5, f"{key}/{path}: formal records")
            require(sorted(t["group"] for t in trials) == [0, 1, 2, 3, 4],
                    f"{key}/{path}: formal groups")
            numeric = cell["numeric"].get(path, {})
            require(numeric.get("success") is True and numeric.get("finite") is True,
                    f"{key}/{path}: numeric not successful")
            for metric in ("vs_fp32", "vs_bf16"):
                require(metric in numeric and math.isfinite(numeric[metric]["max_abs"]),
                        f"{key}/{path}: numeric metric missing")
            for trial in trials:
                order = REQUIRED_PATHS[trial["group"] % 5:] + REQUIRED_PATHS[:trial["group"] % 5]
                require(trial["order"] == list(order), f"{key}/{path}: rotation order")
                require(trial["order"][trial["position"]] == path,
                        f"{key}/{path}: position mismatch")
                require(trial["iters"] == cell["window_iters"], f"{key}/{path}: window iters")
                recomputed_wall = trial["wall_ns"] / 1000.0 / trial["iters"]
                require(close(trial["wall_us_per_iter"], recomputed_wall, rel=1e-9, abs_tol=1e-9),
                        f"{key}/{path}: wall timing recompute")
                recomputed_device = trial["device_ms"] * 1000.0 / trial["iters"]
                require(close(trial["device_us_per_iter"], recomputed_device,
                              rel=1e-9, abs_tol=1e-9),
                        f"{key}/{path}: device timing recompute")
    require(set(by_key) == {(p, m) for p in PROJECTIONS for m in M_VALUES},
            "missing M=3 or other required matrix cell")
    with (results / "quant003-results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(PROJECTIONS) * len(M_VALUES) * len(REQUIRED_PATHS),
            "quant003 csv row count")
    paired = {}
    for projection in PROJECTIONS:
        for path in REQUIRED_PATHS:
            ms = []
            for m in M_VALUES:
                cell = by_key[(projection, m)]
                cand = {t["group"]: t["wall_us_per_iter"] for t in cell["trials"][path]}
                base = {t["group"]: t["wall_us_per_iter"] for t in cell["trials"]["BF16"]}
                ratios = [base[g] / cand[g] for g in range(5)]
                wins = sum(r > 1.0 for r in ratios)
                ms.append({"M": m, "median_ratio": median(ratios), "min": min(ratios),
                           "max": max(ratios), "wins": wins})
            crossover = None
            for i in range(1, len(ms)):
                if all(ms[j]["median_ratio"] > 1.0 and ms[j]["wins"] >= 4
                       for j in (i - 1, i)):
                    crossover = ms[i]["M"]
                    break
            paired[f"{projection}/{path}"] = ms
    # Cross-check CSV timing columns against raw JSON.
    row_by = {(r["projection"], int(r["M"]), r["path"]): r for r in rows}
    for (projection, m), cell in by_key.items():
        for path in REQUIRED_PATHS:
            row = row_by[(projection, m, path)]
            require(row["warmups"] == "2" and row["trials"] == "5",
                    f"{projection}/{m}/{path}: csv counts")
            walls = [t["wall_us_per_iter"] for t in cell["trials"][path]]
            require(close(float(row["wall_us_per_iter_median"]), median(walls),
                          rel=1e-9, abs_tol=1e-9), "csv wall median mismatch")
    numeric_pass_all = all(
        cell["numeric"][path]["success"] and cell["numeric"][path]["finite"]
        and cell["numeric"][path]["vs_bf16"]["max_abs"] <= NUMERIC_MAX_ABS
        and cell["numeric"][path]["vs_bf16"]["cosine"] >= NUMERIC_COSINE_MIN
        for cell in cells for path in REQUIRED_PATHS
    )
    return {"cells": len(cells), "paired": paired,
            "numeric_pass_all": numeric_pass_all}


def validate_quant004(results: Path) -> dict[str, Any]:
    data = load(results / "quant004-reference.json")
    require(data["task"] == "QUANT-004", "quant004 task label")
    require(data["tolerances"] == FROZEN_TOLERANCES, "frozen tolerance changed")
    hand = data["hand"]
    expected = hand["hand_expected"]
    recomputed = recompute_hand(expected["x"], expected["w"])
    require(expected["xq"] == recomputed["xq"], "hand xq mismatch")
    require(expected["wq"] == recomputed["wq"], "hand wq mismatch")
    for a, b in zip(expected["sx"], recomputed["sx"]):
        require(close(a, b, rel=1e-7, abs_tol=1e-7), "hand sx scale mismatch")
    for a, b in zip(expected["sw"], recomputed["sw"]):
        require(close(a, b, rel=1e-7, abs_tol=1e-7), "hand sw scale mismatch")
    scaled_expected = [[(recomputed["xq"][i][k] * recomputed["sx"][i]) *
                        (recomputed["wq"][j][k] * recomputed["sw"][j])
                        for k in range(len(recomputed["xq"][0]))]
                       for j in range(len(recomputed["wq"]))
                       for i in range(len(recomputed["xq"]))]
    # Compare the recomputed pseudo matrix flatten ordering explicitly.
    pseudo = recomputed["pseudo"]
    for i in range(len(pseudo)):
        for j in range(len(pseudo[0])):
            require(close(pseudo[i][j], hand["pseudo_float"][i][j], rel=1e-3, abs_tol=0.05),
                    "hand pseudo mismatch")
    require(all(c["passed"] for c in data["negative_controls"]),
            "negative control failed")
    names = {c["name"] for c in data["negative_controls"]}
    require({"wrong_weight_axis", "reject_nan", "reject_inf",
             "reject_scale_length", "reject_q_dtype"} <= names,
            "negative control coverage")
    edge_names = {e["name"] for e in data["edge_cases"]}
    required_edges = {"all_zero", "tiny_values", "large_outlier", "half_boundary",
                      "non_square", "channel_scale", "non_contiguous", "m1", "m3", "m128"}
    require(required_edges <= edge_names, "edge case coverage missing")
    for edge in data["edge_cases"]:
        require(edge["encoding"]["xq"]["min"] >= -127 and edge["encoding"]["xq"]["max"] <= 127,
                "activation encoding range")
        require(edge["encoding"]["wq"]["min"] >= -127 and edge["encoding"]["wq"]["max"] <= 127,
                "weight encoding range")
        if edge.get("integer_crosscheck") is not None:
            require(edge["integer_crosscheck"]["max_abs"] <= FROZEN_TOLERANCES["integer_accumulator_atol"],
                    f"{edge['name']}: integer accumulator mismatch")
        require(edge["integer_max_abs"] is None or edge["integer_max_abs"] < 2**31,
                f"{edge['name']}: integer range")
    npu = data.get("npu_crosscheck", [])
    require(len(npu) >= 4, "missing NPU cross-check samples")
    for row in npu:
        n = row["npu"]
        require(n["encoding_mismatch_fraction"] <= FROZEN_TOLERANCES["encoding_mismatch_fraction_max"],
                f"{row['module']}/M{row['M']}: encoding mismatch fraction")
        require(n["scale_max_abs"] <= FROZEN_TOLERANCES["scale_atol"],
                f"{row['module']}/M{row['M']}: scale mismatch")
        require(n["w8a16_vs_aligned"]["max_abs"] <= FROZEN_TOLERANCES["w8a16_native_vs_aligned_max_abs"],
                f"{row['module']}/M{row['M']}: W8A16 tolerance")
        require(n["w8a8_vs_aligned"]["max_abs"] <= FROZEN_TOLERANCES["w8a8_native_vs_aligned_max_abs"],
                f"{row['module']}/M{row['M']}: W8A8 tolerance")
        require(n["w8a16_vs_aligned"]["cosine"] >= FROZEN_TOLERANCES["cosine_min"],
                f"{row['module']}/M{row['M']}: W8A16 cosine")
        require(n["w8a8_vs_aligned"]["cosine"] >= FROZEN_TOLERANCES["cosine_min"],
                f"{row['module']}/M{row['M']}: W8A8 cosine")
        require(row["passes_frozen_tolerance"] is True,
                f"{row['module']}/M{row['M']}: frozen pass flag")
    return {"hand_ok": True, "edge_cases": len(data["edge_cases"]),
            "npu_samples": len(npu), "all_npu_pass": True}


def compute_report_metrics(results: Path) -> dict[str, Any]:
    q1 = validate_quant001(results)
    q2 = validate_quant002(results)
    q3 = validate_quant003(results)
    q4 = validate_quant004(results)
    baseline = load(results / "quant002-baseline.json")
    base_summary = {}
    for scenario in SCENARIOS:
        for dtype in ("float32", "bfloat16"):
            metrics = baseline["summary"][scenario]["dtypes"][dtype]["metrics"]
            base_summary[f"{scenario}/{dtype}"] = {
                key: metrics[key]["median"] for key in
                ("ttft_ms", "itl_p95_ms", "steady_decode_tps", "full_tps", "e2e_ms")
            }
    quant3 = load(results / "quant003-bench.json")
    best_candidates = {}
    numeric_failures = []
    raw_quant3 = load(results / "quant003-bench.json")
    for cell in raw_quant3["cells"]:
        for path in REQUIRED_PATHS:
            numeric = cell["numeric"][path]
            if (numeric["vs_bf16"]["max_abs"] > NUMERIC_MAX_ABS
                    or numeric["vs_bf16"]["cosine"] < NUMERIC_COSINE_MIN):
                numeric_failures.append({
                    "projection": cell["projection"], "M": cell["M"], "path": path,
                    "vs_bf16_max_abs": numeric["vs_bf16"]["max_abs"],
                    "vs_bf16_cosine": numeric["vs_bf16"]["cosine"],
                })
    for projection in PROJECTIONS:
        for path in REQUIRED_PATHS:
            series = q3["paired"][f"{projection}/{path}"]
            best = max(series, key=lambda row: row["median_ratio"])
            best_candidates[f"{projection}/{path}"] = best
    return {
        "quant001": q1, "quant002": q2,
        "quant003": {"cells": q3["cells"], "numeric_pass_all": q3["numeric_pass_all"],
                     "numeric_failures": numeric_failures,
                     "paired": q3["paired"], "best_candidates": best_candidates},
        "quant004": q4, "baseline_summary": base_summary,
    }


def validate_report_metrics(results: Path, report_metrics: Path) -> None:
    if not report_metrics.exists():
        raise VerificationError(f"missing report metrics: {report_metrics}")
    declared = load(report_metrics)
    computed = compute_report_metrics(results)
    require(declared == computed,
            "report-metrics.json does not match independent recomputation")
    readme = results.parent / "README.md"
    require(readme.exists() and "暂缓" in readme.read_text(encoding="utf-8"),
            "report README missing decision or evidence source")


def validate_all(results: Path, *, require_report: bool = True) -> dict[str, Any]:
    computed = compute_report_metrics(results)
    if require_report:
        validate_report_metrics(results, results / "report-metrics.json")
    return computed


def corruption_demo(results: Path) -> dict[str, Any]:
    scenarios = {
        "missing_M3": lambda root: remove_m3(root),
        "wrong_warmup": lambda root: wrong_warmup(root),
        "fake_native_hit": lambda root: fake_native_hit(root),
        "wrong_denominator": lambda root: wrong_denominator(root),
        "tampered_scale": lambda root: tampered_scale(root),
    }
    outcomes = {}
    for name, mutate in scenarios.items():
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "results"
            shutil.copytree(results, target)
            mutate(target)
            try:
                validate_all(target, require_report=False)
                outcomes[name] = {"rejected": False, "error": "accepted corrupted data"}
            except VerificationError as error:
                outcomes[name] = {"rejected": True, "error": str(error)}
    return outcomes


def remove_m3(root: Path) -> None:
    path = root / "quant003-bench.json"
    data = load(path)
    data["cells"] = [c for c in data["cells"] if c["M"] != 3]
    path.write_text(json.dumps(data))


def wrong_warmup(root: Path) -> None:
    path = root / "quant003-bench.json"
    data = load(path)
    data["cells"][0]["warmups"]["BF16"] = []
    path.write_text(json.dumps(data))


def fake_native_hit(root: Path) -> None:
    path = root / "quant001-probe.json"
    data = load(path)
    data["trace_summaries"]["npu_quant_matmul_w8a8"]["interesting"] = {}
    path.write_text(json.dumps(data))


def wrong_denominator(root: Path) -> None:
    path = root / "quant002-baseline.json"
    data = load(path)
    for row in data["trials"]:
        if row["group"] >= 0:
            row["metrics"]["steady_decode_tps"] *= 1.1
            break
    path.write_text(json.dumps(data))


def tampered_scale(root: Path) -> None:
    path = root / "quant004-reference.json"
    data = load(path)
    data["hand"]["hand_expected"]["sw"][0] += 0.1
    path.write_text(json.dumps(data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--self-test-corruptions", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test_corruptions:
            outcomes = corruption_demo(args.results)
            print(json.dumps(outcomes, ensure_ascii=False, indent=2))
            require(all(v["rejected"] for v in outcomes.values()),
                    "corruption demo accepted a corrupted copy")
        computed = validate_all(args.results)
        print(json.dumps({
            "status": "PASS",
            "quant001": computed["quant001"],
            "quant003_cells": computed["quant003"]["cells"],
            "numeric_pass_all": computed["quant003"]["numeric_pass_all"],
            "quant004": computed["quant004"],
        }, ensure_ascii=False, indent=2))
    except Exception as error:
        print(f"FAIL: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
