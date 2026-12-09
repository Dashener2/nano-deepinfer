"""Real Qwen3.5 RR / RR+backfill logits against independent full-prefix runs."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch

from .batch_engine import BatchEngine
from .engine import Step
from .model_runner import ModelRunner
from .schedule_policy import engine_config

CORPUS = (
    "A fair prefill policy changes when tokens enter the batch, not the model math. "
    "Every scheduled step must still match an independent full-prefix forward. "
)


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def reference_logits(model, prefix, capacity, count):
    runner = ModelRunner(model, capacity)
    slots = tuple(range(len(prefix)))
    step = Step("reference", "prefill", tuple(prefix), slots, slots, slots)
    logits = runner.forward_batch((step,))[0][-count:]
    runner.release("reference")
    return logits


def run_policy(model, tokenizer, label, capacity=128, budget=8, max_new_tokens=3):
    import torch

    policy, backfill = engine_config(label)
    runner = ModelRunner(model, capacity)
    original = runner.run_batch
    records = []

    @torch.inference_mode()
    def capture(steps):
        logits = runner.forward_batch(steps)
        records.append((tuple(steps), logits))
        rows = [row[-1] for step, row in zip(steps, logits) if step.is_last_prompt_chunk]
        tokens = iter(torch.stack(rows).argmax(-1).tolist() if rows else ())
        return tuple(next(tokens) if step.is_last_prompt_chunk else None for step in steps)

    runner.run_batch = capture
    engine = BatchEngine(runner, capacity, 2, budget, True,
                         prefill_policy=policy, prefill_backfill=backfill)
    a = engine.submit(prompt_ids(tokenizer, 20), max_new_tokens)
    engine.step()
    b = engine.submit(prompt_ids(tokenizer, 12), max_new_tokens)
    for _ in engine.run():
        pass
    runner.run_batch = original
    full = {}
    checks = []
    for steps, logits in records:
        for step, row in zip(steps, logits):
            full.setdefault(step.request_id, []).extend(step.input_ids)
            prefix = full[step.request_id]
            expected = reference_logits(model, prefix, capacity, len(step.input_ids))
            delta = (row.float() - expected.float()).abs()
            checks.append(dict(request=step.request_id, phase=step.phase,
                               inputs=len(step.input_ids),
                               max_abs=float(delta.max()),
                               allclose=bool(torch.allclose(row, expected, atol=1e-4, rtol=2e-4))))
    return dict(
        policy=label, engine_policy=policy, prefill_backfill=backfill,
        prompt_tokens=dict(A=20, B=12), max_new_tokens=max_new_tokens,
        outputs={a.request_id: list(a.output_ids), b.request_id: list(b.output_ids)},
        records=len(records), checks=checks,
        max_abs=max(check["max_abs"] for check in checks),
        all_close=all(check["allclose"] for check in checks),
        free_slots=engine.cache.free_count,
        clean=(engine.cache.free_count == capacity and not runner._prefixes
               and not runner.cache.linear_states),
    )


def run(model_directory, device, output=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    model = ModelRunner.from_pretrained(model_directory, device, torch.float32, 128).model
    if str(next(model.parameters()).device).startswith("npu"):
        torch.npu.synchronize(next(model.parameters()).device)
    policies = [run_policy(model, tokenizer, label)
                for label in ("round_robin", "round_robin_backfill")]
    report = dict(
        model=Path(model_directory).name, device=device, dtype="float32",
        python=platform.python_version(), torch=torch.__version__,
        scope="real Qwen3.5 FP32, two requests, chunked RR and RR+backfill; "
              "each step against a fresh full-prefix cache; no performance claim",
        policies=policies,
        numerical_logits=all(row["all_close"] for row in policies),
        mechanical_clean=all(row["clean"] for row in policies),
        atol=1e-4, rtol=2e-4,
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
            ("verify_fair_logits.py", "batch_engine.py", "model_runner.py", "planning.py",
             "engine.py", "schedule_policy.py", "kv_cache.py", "hybrid_cache.py",
             "tensor_cache.py", "models/qwen3_5.py")},
    )
    if str(device).startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    report["passed"] = report["numerical_logits"] and report["mechanical_clean"]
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
    parser.add_argument("--output", type=Path, default=Path("outputs/fair-logits.json"))
    args = parser.parse_args()
    report = run(args.model, args.device, args.output)
    for row in report["policies"]:
        print(f"{row['policy']}: steps={row['records']} max_abs={row['max_abs']:.6g} "
              f"allclose={row['all_close']} clean={row['clean']} outputs={row['outputs']}")
    print(f"numerical_logits={report['numerical_logits']}; passed={report['passed']}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
