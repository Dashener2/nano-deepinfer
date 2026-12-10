"""Real Qwen3.5 multi-request asynchronous 1P1D with resident worker threads."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch

from .model_runner import ModelRunner
from .pd_runtime import PDCoordinator
from .pd_state import model_identity

CORPUS = (
    "Prefill creates the model state and the first output token. Decode continues from the "
    "transferred state while a second request is still being prefilled. "
)


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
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


def capacity_workload(tokenizer):
    return [
        dict(name=f"L{index}", prompt_ids=prompt_ids(tokenizer, 200), max_new_tokens=32,
             eos_token_id=None, arrival_ms=index * 20)
        for index in range(3)
    ]


def run(model_directory, p_device="npu:0", d_device="npu:1", capacity=512, budget=32,
        max_inflight=2, max_inflight_bytes=64 * 1024 * 1024, output=None,
        cancel_after=None, capacity_stress=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    work = capacity_workload(tokenizer) if capacity_stress else workload(tokenizer)
    model_id = model_identity(model_directory)
    p_runner = ModelRunner.from_pretrained(model_directory, p_device, torch.float32, capacity)
    d_runner = ModelRunner.from_pretrained(model_directory, d_device, torch.float32, capacity)
    for device in (p_device, d_device):
        if device.startswith("npu"):
            torch.npu.synchronize(device)
    coordinator = PDCoordinator(p_runner, d_runner, model_id, capacity=capacity,
                                capture_logits=True, max_inflight=max_inflight,
                                max_inflight_bytes=max_inflight_bytes, budget=budget)
    coordinator.start()
    report = coordinator.run(work, cancel_after=cancel_after, timeout_seconds=300)
    report.update(
        model=Path(model_directory).name, p_device=p_device, d_device=d_device,
        dtype="float32", python=platform.python_version(), torch=torch.__version__,
        protocol_version=1, model_id=model_id, budget=budget,
        scope="single-process resident P/D worker threads on two logical Ascend devices; "
              "host-staged state; greedy FP32; no RDMA or multi-node claim",
        workload=work,
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
            ("verify_pd_multi.py", "pd_runtime.py", "pd_state.py", "model_runner.py",
             "planning.py", "engine.py", "kv_cache.py", "hybrid_cache.py",
             "tensor_cache.py", "models/qwen3_5.py")},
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
    parser.add_argument("--cancel-after-ms", type=int, default=1000)
    parser.add_argument("--capacity-stress", action="store_true",
                        help="three 200-token requests; force D reservation pressure")
    parser.add_argument("--output", type=Path, default=Path("outputs/pd-multi.json"))
    args = parser.parse_args()
    cancel_after = {args.cancel: args.cancel_after_ms} if args.cancel else None
    report = run(args.model, args.p_device, args.d_device, args.capacity, args.budget,
                 args.max_inflight, args.max_inflight_bytes, args.output, cancel_after,
                 args.capacity_stress)
    for name, row in report["requests"].items():
        print(f"{name}: status={row['status']} tokens={row['output_tokens']} "
              f"p_prefill={row['p_prefill_ms']}ms transfer={row['transfer_ms']}ms "
              f"ttft={row['first_delivery_ms']}ms match={row.get('output_match')} "
              f"logits={row.get('first_logits_max_abs')}")
    print(f"overlaps={report['overlaps'][:3]}")
    print(f"max_d_batch={report['max_d_batch']} peak_bytes={report['peak_state_bytes']} "
          f"clean={report['clean_prefill'] and report['clean_decode']} "
          f"passed={report['passed']}")


if __name__ == "__main__":
    main()
