"""Replay actual Step traces on CPU. No torch, model or NPU needed."""

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from .bench_002h import OUT, G, calibrate, config, inputs, protocol, schedule


def fingerprint():
    files = sorted(p for root in ("benchmarks", "minideepinfer") for p in Path(root).rglob("*.py"))
    if not files:
        raise ValueError("run from repository root")
    h = hashlib.sha256()
    for p in files:
        h.update(p.as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    check(math.isfinite(a) and math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-9), f"{a} != {b}")


def replay(row, layers):
    scene, mode, g = row["scene"], row["mode"], row["gdn"]
    pure = scene.startswith("pure")
    work = {e["name"]: e for e in inputs(scene)}
    req = row["requests"]
    rounds = row["rounds"]
    check(set(req) == set(row["outputs"]) == set(work), "workload")
    check(
        row["clean"]
        and row["lengths_ok"]
        and row["free_slots"] == 512
        and rounds[-1]["free_slots"] == 512
        and not rounds[-1]["running"]
        and not rounds[-1]["waiting"],
        "resource leak",
    )
    check(
        (row["capacity"], row["max_num_seqs"], row["token_budget"]) == (512, 3, 128)
        and all(row[k] == v for k, v in config(mode).items()),
        "configuration",
    )
    check(len(rounds) == row["forward_calls"] and layers, "calls or layers")
    prompts, delivered, tokens, waited, longest = (
        Counter(),
        defaultdict(list),
        defaultdict(list),
        Counter(),
        Counter(),
    )
    budget, paths = Counter(), Counter()
    end = 0
    for i, r in enumerate(rounds):
        steps = r["steps"]
        check(r["round"] == i and end <= r["start_ms"] < r["end_ms"], "timeline")
        end = r["end_ms"]
        close(r["wall_ms"], end - r["start_ms"])
        names = {s["request"] for s in steps}
        check(0 < len(steps) == len(names) <= 3 and names <= set(work), "plans")
        n = sum(s["phase"] == "decode" for s in steps)
        k = sum(s["input_tokens"] for s in steps if s["phase"] == "prefill")
        check((n, k) == (r["decode_tokens"], r["prefill_tokens"]) and n + k <= 128, "budget")
        if pure:
            check((n, k) == ((len(work), 0) if i else (0, 8 * len(work))), "pure geometry")
        elif i == 2 and scene != "wall" and mode in ("FIFO", "OFF"):
            check(
                n == 1
                and [s["input_tokens"] for s in steps[1:]] == ([96, 31] if mode == "FIFO" else [96]),
                "FIFO/OFF geometry",
            )
        if row["prefill_token_limit"]:
            check(k <= row["prefill_token_limit"], "cap")
        if mode != "Deadline":
            check(r["decision"] is None, "unexpected deadline event")
        if mode == "Deadline" and (k or r["decision"]):
            decision = r["decision"]
            check(
                decision and decision["budget"] == k and decision["reason"]["active_decodes"] == n,
                "deadline trace",
            )
            if not n:
                # All fixed requests reserve <=103 slots. The sequence cap
                # binds first, so at most the first three unfinished jobs fit.
                runnable = [
                    key
                    for key in work
                    if req[key]["inject_round"] <= i and prompts[key] < len(work[key]["prompt_ids"])
                ][:3]
                available = sum(len(work[key]["prompt_ids"]) - prompts[key] for key in runnable)
                check(
                    decision["reason"]["reason"] == "drain_no_decode" and k == min(128, available),
                    "drain",
                )
            else:
                budget[str(k)] += 1
        warm = all(prompts[key] for key in names)
        path = (
            "disabled"
            if g == "G0"
            else "multi"
            if any(s["input_tokens"] > 1 for s in steps)
            else "batched"
            if warm
            else "cold"
        )
        check(r["paths"] == dict.fromkeys(layers, path), "GDN execution")
        paths[path] += len(layers)
        expected = set()
        for key, e in work.items():
            if 0 < len(delivered[key]) < e["max_new_tokens"]:
                check(key in names, "missed decode")
            if req[key]["inject_round"] <= i and prompts[key] < len(e["prompt_ids"]):
                waited[key] = 0 if key in names else waited[key] + 1
                longest[key] = max(longest[key], waited[key])
        for s in steps:
            key, size = s["request"], s["input_tokens"]
            length = len(work[key]["prompt_ids"])
            check(i >= req[key]["inject_round"] and size > 0, "early input")
            pos = prompts[key] + max(0, len(delivered[key]) - 1)
            check(s["positions"] == [pos, pos + size - 1], "positions")
            if prompts[key] < length:
                prompts[key] += size
                check(
                    s["phase"] == "prefill"
                    and prompts[key] <= length
                    and s["last_prompt_chunk"] == (prompts[key] == length),
                    "prefill",
                )
                check(mode != "OFF" or size == length, "OFF split")
            else:
                check(s["phase"] == "decode" and size == 1 and delivered[key], "decode")
            if prompts[key] == length:
                expected.add(key)
                delivered[key].append(end)
                tokens[key].append(r["tokens"][key])
        check(set(r["tokens"]) == expected, "deliveries")
    check(
        tokens == row["outputs"]
        and all(type(t) is int and t >= 0 for ids in tokens.values() for t in ids),
        "output mismatch",
    )
    elapsed = row["elapsed_ms"]
    check(end <= elapsed < float("inf"), "elapsed")
    total = sum(e["max_new_tokens"] for e in work.values())
    check(total == row["output_tokens"], "token count")
    close(row["output_tokens_per_s"], 1000 * total / elapsed)
    successes, new_ttft = 0, []
    for key, e in work.items():
        t, q = delivered[key], req[key]
        inject = q["inject_ms"]
        idx = q["inject_round"]
        check(
            q["finish"] == "length"
            and len(t) == e["max_new_tokens"] == q["output_tokens"]
            and prompts[key] == q["prompt_tokens"]
            and q["delivery_ms"] == t,
            "request",
        )
        if scene == "wall":
            close(inject, e["arrival_ms"])
        else:
            check(
                idx == e["arrival_round"]
                and (rounds[idx - 1]["end_ms"] if idx else 0) <= inject <= rounds[idx]["start_ms"],
                "arrival",
            )
        check(inject <= rounds[idx]["start_ms"], "clock")
        close(q["first_token_ms"], t[0] - inject)
        close(q["e2e_ms"], t[-1] - inject)
        gaps = [b - a for a, b in zip(t, t[1:])]
        check(len(gaps) == len(q["itl_ms"]), "interval count")
        for gap, recorded in zip(gaps, q["itl_ms"]):
            close(gap, recorded)
        close(q["max_itl_ms"], max(gaps))
        close(q["p95_itl_ms"], quantiles(gaps, n=100, method="inclusive")[94])
        if key.startswith("g"):
            new_ttft.append(t[0] - inject)
            successes += int(t[0] - inject <= 2000 and t[-1] - inject <= 10000)
    primary = "decode0" if pure else "decode"
    times = delivered[primary]
    rate = total * 1000 / elapsed
    if pure:
        check(all(t == times for t in delivered.values()), "synchronization")
        rate = len(work) * 64000 / (times[-1] - times[0])
        close(rate, row["steady"])
        close(rate, len(work) * 64000 / sum(req[primary]["itl_ms"]))
    tail = [r for r in rounds if r["end_ms"] > times[-1]]
    gaps = req[primary]["itl_ms"]
    return dict(
        p95=req[primary]["p95_itl_ms"],
        throughput=rate,
        worst_request_p95=max(q["p95_itl_ms"] for q in req.values()),
        full_rate=total * 1000 / elapsed,
        max_itl=max(gaps),
        over50=sum(x > 50 for x in gaps),
        over100=sum(x > 100 for x in gaps),
        new_ttft_max=max(new_ttft, default=None),
        successes=successes,
        success_rate=successes / len(new_ttft) if new_ttft else None,
        goodput=successes * 1000 / elapsed,
        waits=dict(longest),
        paths=dict(paths),
        mixed_budgets=dict(budget),
        tail_calls=len(tail),
        tail_ms=end - times[-1],
        early_prompt=sum(r["prefill_tokens"] for r in rounds if r["end_ms"] <= times[-1])
        - len(work[primary]["prompt_ids"])
        if not pure
        else 0,
    )


def summarize(values, refs):
    result = dict(
        trials=values,
        pass50=sum(r["p95"] <= 50 for r in values),
        worst=max(r["p95"] for r in values),
        paired={},
    )
    for field in ("p95", "throughput", "goodput"):
        result[field] = median(r[field] for r in values)
    for label, base in refs.items():
        metrics = {}
        for key, sign in (("p95", -1), ("throughput", 1)):
            diffs = [sign * 100 * (v[key] / b[key] - 1) for v, b in zip(values, base, strict=True)]
            metrics[key] = dict(
                median=median(diffs),
                low=min(diffs),
                high=max(diffs),
                wins=sum(x > 0 for x in diffs),
                changes=diffs,
            )
        result["paired"][label] = metrics
    return result


def verify(folder, revision=None):
    meta = json.loads((folder / "meta.json").read_text())
    check(
        meta["source"] == fingerprint()
        and re.fullmatch("[0-9a-f]{40}", meta["revision"])
        and (not revision or revision == meta["revision"]),
        "source revision",
    )
    check(
        meta["device"].startswith("npu:") and meta["dtype"] == "float32" and meta["threads"] == 1,
        "device or precision",
    )
    check(
        meta["workloads"] == json.loads(json.dumps({name: inputs(name) for name, *_ in protocol()})),
        "input manifest",
    )
    check(
        re.fullmatch("[0-9a-f]{64}", meta["model_config"]) and meta["hardware"], "model/device metadata"
    )
    costs = {g: {} for g in G}
    result = {}
    references = {}
    for scene, configs, warm, repeats in protocol():
        stats = defaultdict(list)
        calibration = []
        with gzip.open(folder / (scene + ".jsonl.gz"), "rt", encoding="utf8") as f:
            for line, expected in zip(f, schedule(configs, warm, repeats), strict=True):
                row = json.loads(line)
                group, index, g, mode = expected
                check(
                    (row["scene"], row["group"], row["index"], row["gdn"], row["mode"])
                    == (scene, *expected),
                    f"{scene} invalid order {expected}",
                )
                table = costs[g] if mode == "Deadline" else {}
                check(row["costs"] == sorted([n, k, v] for (n, k), v in table.items()), "costs")
                try:
                    metrics = replay(row, meta["layers"])
                except Exception as exc:
                    raise ValueError(f"{scene} {expected}: {exc}") from exc
                for key, ids in row["outputs"].items():
                    check(references.setdefault(key, ids) == ids, f"{scene} {expected} {key} output")
                if group >= 0:
                    stats[g, mode].append(metrics)
                    if scene == "calibration":
                        calibration.append(row)
        if calibration:
            costs = calibrate(calibration)
            check(all((1, 1) in costs[g] for g in G), "no measured single-row cost")
        result[scene] = {}
        for g, m in configs:
            refs = {"G0": stats["G0", m]}
            if not scene.startswith("pure"):
                refs.update(A=stats["G0", "FIFO"], FIFO=stats[g, "FIFO"])
            result[scene][g + "/" + m] = summarize(stats[g, m], refs)
    formal = result["formal"]
    baseline = formal["G0/FIFO"]["throughput"]
    for cutoff in (5, 10):
        best = min(
            (key for key, v in formal.items() if v["throughput"] >= baseline * (1 - cutoff / 100)),
            key=lambda key: formal[key]["p95"],
        )
        for key, v in formal.items():
            v[f"best_within_{cutoff}pct"] = key == best
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--revision")
    parser.add_argument("--write", action="store_true", help="create summary after successful replay")
    args = parser.parse_args()
    results = verify(args.output, args.revision)
    summary = args.output / "summary.json"
    if args.write:
        with summary.open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
    check(json.loads(summary.read_text()) == results, "summary mismatch")
    for scene, stats in results.items():
        for label, item in stats.items():
            print(
                scene,
                label,
                "P95 ms %.3f tok/s %.3f goodput %.3f"
                % (item["p95"], item["throughput"], item["goodput"]),
            )
    print("PASS", len(results), "scenarios")


if __name__ == "__main__":
    main()
