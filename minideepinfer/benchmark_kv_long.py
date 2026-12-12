"""Sweep FP32, per-head INT8 and per-group INT8 KV across context lengths."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

CORPUS = (
    "A long context makes attention KV a larger share of the cache. "
    "Quantizing only the full-attention layers therefore saves more as the prompt grows. "
    "The recurrent state of a hybrid model stays constant, so the total reduction moves "
    "toward the KV reduction rather than matching it immediately. "
)

MODES = ("fp32", "int8_head", "int8_group")


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def new_runner(model, capacity, mode, group_size):
    from .model_runner import ModelRunner
    return ModelRunner(model, capacity, kv_format=mode, group_size=group_size)


def fixed_check(model, prompt, capacity, mode, group_size):
    from .engine import Step

    runner = new_runner(model, capacity, mode, group_size)
    slots = tuple(range(len(prompt)))
    step = Step("check", "prefill", prompt, tuple(range(len(prompt))), slots, slots)
    logits = runner.forward_batch((step,))[0][-1].float().cpu()
    linear = sum(tensor.numel() * tensor.element_size()
                 for pair in runner.cache.linear_states.values() for tensor in pair)
    full = runner.cache.memory_bytes()
    runner.release("check")
    return dict(logits=logits, full_bytes=full, linear_bytes=linear, total_bytes=full + linear)


def generate(model, prompt, max_new_tokens, capacity, mode, group_size):
    import torch
    from .engine import Engine

    runner = new_runner(model, capacity, mode, group_size)
    engine = Engine(runner, capacity)
    start = perf_counter_ns()
    request = engine.submit(prompt, max_new_tokens)
    for _ in engine.run():
        pass
    if str(runner.device).startswith("npu"):
        torch.npu.synchronize(runner.device)
    elapsed = (perf_counter_ns() - start) / 1e6
    return dict(tokens=list(request.output_ids), elapsed_ms=elapsed, finish=request.finish_reason)


def run(model_directory, device="npu:0", contexts=(128, 512, 2048), repeats=2,
        max_new_tokens=8, group_size=32, output=None):
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("repeats must be between 1 and 3")
    import torch
    from transformers import AutoTokenizer
    from .model_runner import ModelRunner

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32, max(contexts) + max_new_tokens).model
    if device.startswith("npu"):
        torch.npu.synchronize(device)
    rows = []
    for context in contexts:
        capacity = context + max_new_tokens
        prompt = prompt_ids(tokenizer, context)
        checks = {mode: fixed_check(model, prompt, capacity, mode, group_size) for mode in MODES}
        baseline_logits = checks["fp32"]["logits"]
        generation = {mode: [] for mode in MODES}
        for repeat in range(repeats):
            order = MODES if repeat % 2 == 0 else tuple(reversed(MODES))
            for mode in order:
                result = generate(model, prompt, max_new_tokens, capacity, mode, group_size)
                result.update(mode=mode, repeat=repeat)
                generation[mode].append(result)
        modes = {}
        for mode in MODES:
            check = checks[mode]
            delta = (check["logits"] - baseline_logits).abs()
            for trial, reference in zip(generation[mode], generation['fp32']):
                actual, expected = trial['tokens'], reference['tokens']
                trial['tokens_match'] = actual == expected
                trial['first_divergence'] = next((i for i, pair in enumerate(zip(actual, expected))
                                                  if pair[0] != pair[1]),
                                                 None if actual == expected else min(len(actual), len(expected)))
            modes[mode] = dict(
                full_bytes=check["full_bytes"], linear_bytes=check["linear_bytes"],
                total_bytes=check["total_bytes"],
                full_reduction=checks["fp32"]["full_bytes"] / check["full_bytes"],
                total_reduction=checks["fp32"]["total_bytes"] / check["total_bytes"],
                logits_max_abs=float(delta.max()), logits_mean_abs=float(delta.mean()),
                top1_agreement=float((check["logits"].argmax() == baseline_logits.argmax()).item()),
                tokens_match=all(t['tokens_match'] for t in generation[mode]),
                first_divergence=min((t['first_divergence'] for t in generation[mode]
                                      if not t['tokens_match']), default=None),
                elapsed_ms=median(row["elapsed_ms"] for row in generation[mode]),
                finish=all(row["finish"] == "length" for row in generation[mode]),
            )
        rows.append(dict(context=context, capacity=capacity, prompt_ids=list(prompt),
                         modes=modes, repetitions=generation))
    sources = ("benchmark_kv_long.py", "kv_group.py", "tensor_cache.py", "hybrid_cache.py",
               "model_runner.py", "engine.py", "planning.py", "models/qwen3_5.py", "models/qwen2.py")
    report = dict(
        model=Path(model_directory).name, device=device, dtype="float32",
        python=platform.python_version(), torch=torch.__version__,
        contexts=list(contexts), group_size=group_size, max_new_tokens=max_new_tokens,
        repeats=repeats, eos_disabled=True,
        scope="single-request FP32 eager greedy context sweep; INT8 full-attention K/V only; "
              "linear-attention state stays FP32; no long-context quality benchmark",
        cases=rows,
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in sources},
    )
    if device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    report["passed"] = all(row["modes"][mode]["finish"] for row in rows for mode in MODES)
    report["outputs_exact"] = all(row["modes"][mode]["tokens_match"] for row in rows for mode in MODES)
    report.update(execution_passed=report['passed'], numerical_passed=None, quality_passed=None)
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
    parser.add_argument("--contexts", default="128,512,2048")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("outputs/kv-long.json"))
    args = parser.parse_args()
    contexts = tuple(int(value) for value in args.contexts.split(",") if value)
    report = run(args.model, args.device, contexts, args.repeats, args.max_new_tokens,
                 args.group_size, args.output)
    for row in report["cases"]:
        print(f"context {row['context']}:")
        for mode, result in row["modes"].items():
            print(f"  {mode:10s} full {result['full_bytes']/2**20:7.2f} MiB "
                  f"({result['full_reduction']:.2f}x) total {result['total_bytes']/2**20:7.2f} MiB "
                  f"({result['total_reduction']:.2f}x) logit {result['logits_max_abs']:.4g} "
                  f"exact={result['tokens_match']} {result['elapsed_ms']:.0f} ms")
    print(f"passed={report['passed']}; outputs exact={report['outputs_exact']}")


if __name__ == "__main__":
    main()
