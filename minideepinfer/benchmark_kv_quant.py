"""Measure INT8 full-attention KV storage against the FP32 baseline."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

CORPUS = (
    "The KV cache stores projected keys and values so later decode steps do not "
    "recompute the whole prefix. Quantizing that storage trades precision for "
    "memory and must be checked against the FP32 path. "
)


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def logits_check(model, prompt, capacity):
    import torch
    from .engine import Step
    from .model_runner import ModelRunner

    checks = {}
    for name, quantize in (("fp32", False), ("int8", True)):
        runner = ModelRunner(model, capacity, quantize_kv=quantize)
        slots = tuple(range(len(prompt)))
        step = Step("check", "prefill", prompt, tuple(range(len(prompt))), slots, slots)
        logits = runner.forward_batch((step,))[0][-1].float().cpu()
        linear = sum(tensor.numel() * tensor.element_size()
                     for pair in getattr(runner.cache, "linear_states", {}).values()
                     for tensor in pair)
        checks[name] = dict(logits=logits, bytes=runner.cache.memory_bytes(), linear_bytes=linear)
        runner.release("check")
    baseline, quant = checks["fp32"]["logits"], checks["int8"]["logits"]
    delta = (quant - baseline).abs()
    return dict(
        max_abs=float(delta.max()), mean_abs=float(delta.mean()),
        top1_agreement=float((quant.argmax() == baseline.argmax()).item()),
        fp32_bytes=checks["fp32"]["bytes"], int8_bytes=checks["int8"]["bytes"],
        fp32_linear_bytes=checks["fp32"]["linear_bytes"],
        int8_linear_bytes=checks["int8"]["linear_bytes"],
        fp32_total_bytes=checks["fp32"]["bytes"] + checks["fp32"]["linear_bytes"],
        int8_total_bytes=checks["int8"]["bytes"] + checks["int8"]["linear_bytes"],
        reduction=checks["fp32"]["bytes"] / checks["int8"]["bytes"],
        total_reduction=(checks["fp32"]["bytes"] + checks["fp32"]["linear_bytes"])
        / (checks["int8"]["bytes"] + checks["int8"]["linear_bytes"]),
    )


def generate(model, prompt, max_new_tokens, capacity, quantize):
    import torch
    from .engine import Engine
    from .model_runner import ModelRunner

    runner = ModelRunner(model, capacity, quantize_kv=quantize)
    engine = Engine(runner, capacity)
    start = perf_counter_ns()
    request = engine.submit(prompt, max_new_tokens)
    for _ in engine.run():
        pass
    if str(runner.device).startswith("npu"):
        torch.npu.synchronize(runner.device)
    elapsed = (perf_counter_ns() - start) / 1e6
    return dict(tokens=list(request.output_ids), elapsed_ms=elapsed,
                bytes=runner.cache.memory_bytes(), finish=request.finish_reason)


def run(model_directory, device="cpu", repeats=3, output=None,
        prompt_tokens=128, max_new_tokens=24, capacity=256):
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("repeats must be between 1 and 3")
    import torch
    from transformers import AutoTokenizer
    from .model_runner import ModelRunner
    from .engine import Engine

    torch.set_num_threads(1)
    load_start = perf_counter_ns()
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    prompt = prompt_ids(tokenizer, prompt_tokens)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32, capacity).model
    if device.startswith("npu"):
        torch.npu.synchronize(device)
    load_ms = (perf_counter_ns() - load_start) / 1e6

    warm = ModelRunner(model, capacity)
    warm_engine = Engine(warm, capacity)
    warm_engine.submit(prompt[:8], 1)
    list(warm_engine.run())

    fixed = logits_check(model, prompt, capacity)
    trials = []
    for repeat in range(repeats):
        order = (("fp32", False), ("int8", True)) if repeat % 2 == 0 else (("int8", True), ("fp32", False))
        row = {"repeat": repeat}
        for name, quantize in order:
            row[name] = generate(model, prompt, max_new_tokens, capacity, quantize)
        row["tokens_match"] = row["fp32"]["tokens"] == row["int8"]["tokens"]
        first = next((i for i, (a, b) in enumerate(zip(row["fp32"]["tokens"], row["int8"]["tokens"]))
                      if a != b), None)
        row["first_divergence"] = first
        trials.append(row)

    sources = ("benchmark_kv_quant.py", "tensor_cache.py", "hybrid_cache.py", "model_runner.py",
               "engine.py", "planning.py", "models/qwen3_5.py", "models/qwen2.py")
    report = dict(
        model=Path(model_directory).name, device=device, dtype="float32",
        python=platform.python_version(), torch=torch.__version__, load_ms=load_ms,
        repeats=repeats, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens,
        capacity=capacity, eos_disabled=True, prompt_ids=list(prompt),
        scope="single-request FP32 eager greedy; INT8 only full-attention K/V; "
              "linear-attention conv/recurrent states stay FP32; no P99 or serving claim",
        fixed_logits=fixed,
        fp32_bytes=fixed["fp32_bytes"], int8_bytes=fixed["int8_bytes"],
        fp32_linear_bytes=fixed["fp32_linear_bytes"], int8_linear_bytes=fixed["int8_linear_bytes"],
        fp32_total_bytes=fixed["fp32_total_bytes"], int8_total_bytes=fixed["int8_total_bytes"],
        reduction=fixed["reduction"], total_reduction=fixed["total_reduction"], trials=trials,
        median=dict(
            fp32_ms=median(trial["fp32"]["elapsed_ms"] for trial in trials),
            int8_ms=median(trial["int8"]["elapsed_ms"] for trial in trials),
            fp32_ms_per_token=median(trial["fp32"]["elapsed_ms"] / max_new_tokens for trial in trials),
            int8_ms_per_token=median(trial["int8"]["elapsed_ms"] / max_new_tokens for trial in trials),
        ),
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in sources},
    )
    if device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    report["passed"] = all(trial["fp32"]["finish"] == "length" and trial["int8"]["finish"] == "length"
                           for trial in trials)
    report["outputs_exact"] = all(trial["tokens_match"] for trial in trials)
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
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/kv-quant.json"))
    args = parser.parse_args()
    report = run(args.model, args.device, args.repeats, args.output,
                 args.prompt_tokens, args.max_new_tokens, args.capacity)
    fixed, row = report["fixed_logits"], report["median"]
    print(f"KV bytes {report['fp32_bytes']} -> {report['int8_bytes']} ({report['reduction']:.2f}x); "
          f"total cache {report['fp32_total_bytes']} -> {report['int8_total_bytes']} "
          f"({report['total_reduction']:.2f}x); logit max abs {fixed['max_abs']:.6g}; "
          f"top1 {fixed['top1_agreement']:.0%}")
    print(f"elapsed {row['fp32_ms']:.1f} ms -> {row['int8_ms']:.1f} ms per {report['max_new_tokens']} tokens; "
          f"outputs exact={report['outputs_exact']}; passed={report['passed']}")


if __name__ == "__main__":
    main()
