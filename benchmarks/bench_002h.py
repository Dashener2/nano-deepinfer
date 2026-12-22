"""Frozen BENCH-002H experiment. All times use synchronous host delivery."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from .bench_002c import drive_round
from .bench_002d import workload
from .bench_002f import gdn_mode, pure_workload, steady_rate

CAPS = (1, 2, 4, 8, 16, 64)
MODES = ("OFF", "FIFO", *(f"cap{k}" for k in CAPS), "Deadline")
G = ("G0", "G1")
OUT = Path("docs/new_job/chunked_prefill/bench-002h")


def protocol():
    for n in (1, 2, 3):
        yield f"pure{n}", [(g, "OFF") for g in G], 2, 5
    yield "calibration", [(g, m) for g in G for m in MODES], 1, 3
    yield "formal", [(g, m) for g in G for m in ("OFF", "FIFO", "cap16", "Deadline")], 2, 5
    for name in ("wall", "stress"):
        yield name, [("G0", "FIFO"), ("G0", "Deadline")], 2, 5


def schedule(configs, warmup, repeats):
    for group in range(-warmup, repeats):
        shift = group % len(configs)
        for index, (g, mode) in enumerate(configs[shift:] + configs[:shift]):
            yield group, index, g, mode


def inputs(scene):
    if scene.startswith("pure"):
        return pure_workload()[: int(scene[-1])]
    work = workload(6 if scene == "stress" else 3)
    if scene == "stress":
        # Six pairs arrive before the 40-token resident completes.
        for entry in work[1:]:
            entry["arrival_round"] = 2 + 6 * ((entry["arrival_round"] - 2) // 10)
    if scene == "wall":
        for entry in work:
            entry["arrival_ms"] = 50 * entry["arrival_round"]
    return work


def config(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return dict(
        chunked_prefill=mode != "OFF",
        prefill_token_limit=int(mode[3:]) if mode.startswith("cap") else None,
        prefill_policy="deadline" if mode == "Deadline" else "fifo",
    )


def calibrate(rows):
    # Only completed steps with one prefill request. Freeze before formal runs.
    samples = {}
    for row in rows:
        if row["mode"] == "Deadline" or row["group"] < 0:
            continue
        for step in row["rounds"]:
            n, k = step["decode_tokens"], step["prefill_tokens"]
            if n and k in CAPS and len(step["steps"]) == n + 1:
                samples.setdefault((row["gdn"], n, k), []).append(step["wall_ms"])
    return {
        g: {(n, k): median(values) for (engine, n, k), values in samples.items() if engine == g}
        for g in G
    }


@contextmanager
def observe(model, events):
    from minideepinfer.models.qwen3_5 import GatedDeltaNet

    layers = [m for m in model.modules() if isinstance(m, GatedDeltaNet)]
    if not layers:
        raise ValueError("expected Qwen3.5 GDN layers")

    def record(layer, path):
        if str(layer) in events:
            raise RuntimeError("repeated layer")
        events[str(layer)] = path

    try:
        for layer in layers:
            layer.path_observer = record
        yield
    finally:
        for layer in layers:
            del layer.path_observer


def trial(model, scene, group, index, gdn, mode, costs):
    from minideepinfer.model_runner import ModelRunner

    events = {}
    runner = ModelRunner(model, 512)
    table = costs[gdn] if mode == "Deadline" else {}
    with gdn_mode(gdn), observe(model, events):
        row = drive_round(
            runner, inputs(scene), **config(mode), deadline_costs=table, path_events=events
        )
    row.update(
        scene=scene,
        group=group,
        index=index,
        gdn=gdn,
        mode=mode,
        costs=sorted([n, k, v] for (n, k), v in table.items()),
    )
    if scene.startswith("pure"):
        row["steady"] = steady_rate(row)
    return row


def main():
    import torch

    from minideepinfer.model_runner import ModelRunner

    from .verify_002h import fingerprint

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="npu:1")
    parser.add_argument("--revision", help="host SHA when .git is not mounted")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    rev = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    torch.set_num_threads(1)
    model = ModelRunner.from_pretrained(args.model, args.device, torch.float32, 512).model
    model.eval()
    if not args.device.startswith("npu:"):
        raise ValueError("formal trials require NPU")
    manifest = {name: inputs(name) for name, *_ in protocol()}
    meta = dict(
        workloads=manifest,
        model_config=hashlib.sha256((Path(args.model) / "config.json").read_bytes()).hexdigest(),
        hardware=(
            torch.npu.get_device_name(int(args.device.split(":")[-1]))
            if hasattr(torch.npu, "get_device_name")
            else args.device
        ),
        revision=rev,
        source=fingerprint(),
        device=args.device,
        model=args.model,
        torch=str(torch.__version__),
        python=platform.python_version(),
        dtype="float32",
        threads=torch.get_num_threads(),
        layers=[str(i) for i, kind in enumerate(model.config.layer_types) if kind == "linear_attention"],
    )
    with (dest / "meta.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
    costs = {g: {} for g in G}
    for scene, configs, warm, repeats in protocol():
        calibration = []
        with gzip.open(dest / (scene + ".jsonl.gz"), "xt", encoding="utf8") as out:
            for params in schedule(configs, warm, repeats):
                row = trial(model, scene, *params, costs)
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                out.flush()
                if scene == "calibration":
                    calibration.append(row)
                print(scene, *params, round(row["elapsed_ms"], 2), flush=True)
        if calibration:
            costs = calibrate(calibration)


if __name__ == "__main__":
    main()
