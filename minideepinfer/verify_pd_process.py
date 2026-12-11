"""Independent-process 1P1D: spawn resident P/D workers, explicit wire protocol."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import time

import torch

from .model_runner import ModelRunner
from .pd_process import (ProcessProxy, collect_status, decode_process_main,
                         get_ready, prefill_process_main)
from .pd_runtime import PDCoordinator, local_reference
from .pd_state import model_identity


def prompt_ids(tokenizer, count=96):
    text = ("A prefill worker computes the prompt state. A decode worker imports that state "
            "and continues generating while the prefill worker starts the next request. ")
    base = tokenizer.encode(text, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def workload(tokenizer):
    return [
        dict(name="A", prompt_ids=prompt_ids(tokenizer, 96), max_new_tokens=12,
             eos_token_id=None, arrival_ms=0),
        dict(name="B", prompt_ids=prompt_ids(tokenizer, 64), max_new_tokens=10,
             eos_token_id=None, arrival_ms=0),
        dict(name="C", prompt_ids=prompt_ids(tokenizer, 32), max_new_tokens=8,
             eos_token_id=None, arrival_ms=300),
    ]


def run(model_directory, p_device="npu:0", d_device="npu:1", capacity=512, budget=32,
        max_inflight=2, max_inflight_bytes=64 * 1024 * 1024, output=None,
        cancel_after=None, capacity_stress=False, corrupt_state=False,
        fault_worker=None, fault_after_ms=800):
    from transformers import AutoTokenizer
    from .models.qwen3_5 import Qwen3_5Config

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    if capacity_stress:
        work = [dict(name=f"L{i}", prompt_ids=prompt_ids(tokenizer, 200), max_new_tokens=32,
                     eos_token_id=None, arrival_ms=i * 20) for i in range(4)]
    else:
        work = workload(tokenizer)
    config = Qwen3_5Config.from_dict(json.loads((Path(model_directory) / "config.json").read_text()))
    model_id = model_identity(model_directory)
    context = multiprocessing.get_context("spawn")
    events, ready, status = context.Queue(), context.Queue(), context.Queue()
    p_inbox, d_inbox = context.Queue(), context.Queue()
    p_proc = context.Process(target=prefill_process_main,
                             args=(model_directory, p_device, capacity, budget,
                                   p_inbox, events, ready, status), daemon=True)
    d_proc = context.Process(target=decode_process_main,
                             args=(model_directory, d_device, capacity,
                                   d_inbox, events, ready, status), daemon=True)
    started = time.perf_counter_ns()
    p_proc.start(); d_proc.start()
    try:
        workers = get_ready(ready, timeout=120)
        if any(workers[name]["model_id"] != model_id for name in ("prefill", "decode")):
            raise RuntimeError("worker model identity does not match the parent checkpoint")
    except Exception:
        p_proc.terminate(); d_proc.terminate()
        p_proc.join(); d_proc.join()
        raise
    startup_ms = (time.perf_counter_ns() - started) / 1e6
    p_proxy, d_proxy = ProcessProxy(p_inbox, p_proc), ProcessProxy(d_inbox, d_proc)
    stopped = __import__("threading").Event()
    def watch():
        while not stopped.wait(0.1):
            if not p_proc.is_alive():
                events.put(dict(event="worker_failed", worker="prefill", pid=p_proc.pid,
                                error=f"prefill exited with code {p_proc.exitcode}", unsafe=True))
            if not d_proc.is_alive():
                events.put(dict(event="worker_failed", worker="decode", pid=d_proc.pid,
                                error=f"decode exited with code {d_proc.exitcode}", unsafe=True))
    watcher = __import__("threading").Thread(target=watch, daemon=True)
    watcher.start()
    status_rows = {}

    def clean():
        rows = collect_status(status, timeout=20)
        status_rows.update(rows)
        return (rows.get("prefill", {}).get("clean", False),
                rows.get("decode", {}).get("clean", False))

    reference_model = {}

    def reference(prompt, max_new, eos):
        if "runner" not in reference_model:
            reference_model["runner"] = ModelRunner.from_pretrained(
                model_directory, p_device, torch.float32, capacity)
        return local_reference(reference_model["runner"].model, prompt, max_new, eos, capacity)

    state_filter = None
    if corrupt_state:
        def state_filter(packet):
            return {"meta": packet["meta"], "payload": packet["payload"][:-4]}
    coordinator = PDCoordinator(
        None, None, model_id, capacity=capacity, capture_logits=True,
        max_inflight=max_inflight, max_inflight_bytes=max_inflight_bytes, budget=budget,
        prefill_worker=p_proxy, decode_worker=d_proxy, events=events,
        model_config=config, reference_fn=reference, clean_fn=clean, state_filter=state_filter)
    coordinator.start()
    fault_stop = __import__("threading").Event()
    fault = [None]
    if fault_worker:
        def inject():
            if fault_stop.wait(fault_after_ms / 1000):
                return
            target = p_proc if fault_worker == "prefill" else d_proc
            fault[0] = f"terminated {fault_worker} pid {target.pid}"
            target.terminate()
        __import__("threading").Thread(target=inject, daemon=True).start()
    try:
        report = coordinator.run(work, cancel_after=cancel_after, timeout_seconds=300)
    finally:
        fault_stop.set()
        stopped.set()
        watcher.join(timeout=2)
    report.update(
        model=Path(model_directory).name, p_device=p_device, d_device=d_device,
        dtype="float32", python=platform.python_version(), torch=torch.__version__,
        protocol_version=1, model_id=model_id, capacity=capacity, budget=budget,
        startup_ms=startup_ms,
        workers=workers, worker_status=status_rows,
        p_pid=p_proc.pid, d_pid=d_proc.pid,
        fault_injection=fault[0], corrupt_state=corrupt_state,
        scope="independent P/D processes on two logical Ascend devices; host-staged "
              "versioned state protocol; no RDMA or multi P/D claim",
        workload=work,
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
            ("verify_pd_process.py", "pd_process.py", "pd_codec.py", "pd_runtime.py",
             "pd_state.py", "model_runner.py", "planning.py", "engine.py", "kv_cache.py",
             "hybrid_cache.py", "tensor_cache.py", "models/qwen3_5.py")},
    )
    if p_device.startswith("npu") or d_device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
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
    parser.add_argument("--p-device", default="npu:0")
    parser.add_argument("--d-device", default="npu:1")
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--max-inflight-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--cancel", help="request name to cancel")
    parser.add_argument("--cancel-after-ms", type=int, default=900)
    parser.add_argument("--capacity-stress", action="store_true")
    parser.add_argument("--corrupt-state", action="store_true")
    parser.add_argument("--fault-worker", choices=("prefill", "decode"))
    parser.add_argument("--fault-after-ms", type=int, default=800)
    parser.add_argument("--output", type=Path, default=Path("outputs/pd-process.json"))
    args = parser.parse_args()
    cancel_after = {args.cancel: args.cancel_after_ms} if args.cancel else None
    report = run(args.model, args.p_device, args.d_device, args.capacity, args.budget,
                 args.max_inflight, args.max_inflight_bytes, args.output, cancel_after,
                 args.capacity_stress, args.corrupt_state, args.fault_worker,
                 args.fault_after_ms)
    for name, row in report["requests"].items():
        print(f"{name}: {row['status']} tokens={row['output_tokens']} "
              f"match={row.get('output_match')} logits={row.get('first_logits_max_abs')} "
              f"release_ack={row.get('release_ack')}")
    print(f"p_pid={report['p_pid']} d_pid={report['d_pid']} "
          f"startup={report['startup_ms']:.1f}ms passed={report['passed']} "
          f"clean={report['clean_prefill'] and report['clean_decode']}")
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if report.get("passed") else 1)


if __name__ == "__main__":
    main()
