"""Single-machine 1P1D prototype: prefill on P, explicit state handoff, decode on D."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

CORPUS = (
    "A prefill worker turns the prompt into KV cache and the first output token. "
    "The decode worker then continues from the transferred state. "
    "For a hybrid model, the handoff must include attention KV, convolution history "
    "and the recurrent delta-rule state. "
)


def prompt_ids(tokenizer, count):
    base = tokenizer.encode(CORPUS, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def timed(fn, device=None):
    import torch
    start = perf_counter_ns()
    value = fn()
    if device is not None and str(device).startswith("npu"):
        torch.npu.synchronize(device)
    return value, (perf_counter_ns() - start) / 1e6


def prefill(runner, prompt, max_new_tokens, slots, budget):
    from .engine import Request
    from .planning import plan_step

    request = Request("pd", prompt, max_new_tokens)
    logits, token, start = None, None, 0
    while start < len(prompt):
        step = plan_step(request, slots, start, min(budget, len(prompt) - start))
        row = runner.forward_batch((step,))[0]
        request.num_cached_tokens += len(step.input_ids)
        if step.is_last_prompt_chunk:
            logits = row[-1].float().cpu()
            token = int(row[-1].argmax())
            request.output_ids.append(token)
        start = request.num_cached_tokens
    return request, token, logits


def decode(runner, request, slots, max_new_tokens):
    from .planning import plan_step

    first_logits = None
    while len(request.output_ids) < max_new_tokens:
        step = plan_step(request, slots, request.num_cached_tokens, 1, request.output_ids[-1])
        row = runner.forward_batch((step,))[0]
        if first_logits is None:
            first_logits = row[-1].float().cpu()
        request.num_cached_tokens += 1
        request.output_ids.append(int(row[-1].argmax()))
    return first_logits


def export_state(runner, request_id, slots, length):
    index = list(slots[:length])
    full = {}
    for layer, storage in runner.cache.full_layers.items():
        full[layer] = (runner.cache.keys[storage][index].clone(),
                       runner.cache.values[storage][index].clone())
    linear = {layer: (history.clone(), state.clone())
              for (owner, layer), (history, state) in runner.cache.linear_states.items()
              if owner == request_id}
    tensors = [tensor for pair in full.values() for tensor in pair]
    tensors += [tensor for pair in linear.values() for tensor in pair]
    nbytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    return dict(full=full, linear=linear, bytes=nbytes, tensors=len(tensors))


def import_state(runner, request_id, slots, state, prompt_len):
    from .model_runner import PrefixState
    import torch

    index = torch.tensor(list(slots[:prompt_len]), dtype=torch.long, device=runner.device)
    with torch.no_grad():
        for layer, (keys, values) in state["full"].items():
            storage = runner.cache.full_layers[layer]
            runner.cache.keys[storage].index_copy_(0, index, keys)
            runner.cache.values[storage].index_copy_(0, index, values)
        for layer, (history, recurrent) in state["linear"].items():
            runner.cache.linear_states[(request_id, layer)] = (history.clone(), recurrent.clone())
    runner._prefixes[request_id] = PrefixState(tuple(slots[:prompt_len]), True)


def stage_state(state, device):
    import torch
    staged = {"full": {}, "linear": {}, "bytes": state["bytes"], "tensors": state["tensors"]}
    tensors = []
    for layer, (keys, values) in state["full"].items():
        pair = (keys.to("cpu"), values.to("cpu"))
        staged["full"][layer] = pair
        tensors.extend(pair)
    for layer, (history, recurrent) in state["linear"].items():
        pair = (history.to("cpu"), recurrent.to("cpu"))
        staged["linear"][layer] = pair
        tensors.extend(pair)
    moved = {"full": {}, "linear": {}, "bytes": state["bytes"], "tensors": state["tensors"]}
    for layer, (keys, values) in staged["full"].items():
        moved["full"][layer] = (keys.to(device), values.to(device))
    for layer, (history, recurrent) in staged["linear"].items():
        moved["linear"][layer] = (history.to(device), recurrent.to(device))
    if str(device).startswith("npu"):
        torch.npu.synchronize(device)
    return moved


def clean(runner, pool, request_id, capacity):
    runner.release(request_id)
    pool.release(request_id)
    return (pool.free_count == capacity and not runner._prefixes
            and not getattr(runner.cache, "linear_states", {}))


def run_trial(models, tokenizer, *, prompt_tokens, max_new_tokens, budget, capacity, p_device, d_device):
    from .kv_cache import SlotPool
    from .model_runner import ModelRunner

    prompt = prompt_ids(tokenizer, prompt_tokens)
    required = len(prompt) + max_new_tokens - 1
    if required > capacity:
        raise ValueError("prompt plus output exceeds cache capacity")
    p_model, d_model = models

    def local(model, device):
        runner, pool = ModelRunner(model, capacity), SlotPool(capacity)
        slots = pool.reserve("pd", required)
        request, first, _ = prefill(runner, prompt, max_new_tokens, slots, budget)
        logits = decode(runner, request, slots, max_new_tokens)
        tokens = list(request.output_ids)
        ok = clean(runner, pool, "pd", capacity)
        return dict(tokens=tokens, clean=ok, _logits=logits)

    def separated():
        p_runner, d_runner = ModelRunner(p_model, capacity), ModelRunner(d_model, capacity)
        p_pool, d_pool = SlotPool(capacity), SlotPool(capacity)
        slots = p_pool.reserve("pd", required)
        d_slots = d_pool.reserve("pd", required)
        if slots != d_slots:
            raise RuntimeError("P/D slot allocation diverged")
        (request, first, prefill_logits), prefill_ms = timed(
            lambda: prefill(p_runner, prompt, max_new_tokens, slots, budget), p_device)
        state, export_ms = timed(lambda: export_state(p_runner, "pd", slots, len(prompt)), p_device)
        moved, transfer_ms = timed(lambda: stage_state(state, d_device), p_device)
        import_ms = timed(lambda: import_state(d_runner, "pd", d_slots, moved, len(prompt)), d_device)[1]
        first_logits, decode_ms = timed(
            lambda: decode(d_runner, request, d_slots, max_new_tokens), d_device)
        tokens = list(request.output_ids)
        ok = clean(d_runner, d_pool, "pd", capacity) and clean(p_runner, p_pool, "pd", capacity)
        return dict(tokens=tokens, clean=ok, _logits=first_logits,
                    prefill_ms=prefill_ms, export_ms=export_ms,
                    transfer_ms=transfer_ms, import_ms=import_ms, decode_ms=decode_ms,
                    bytes=state["bytes"], tensors=state["tensors"],
                    layers=dict(full=len(state["full"]), linear=len(state["linear"])))

    (baseline, baseline_ms) = timed(lambda: local(p_model, p_device), p_device)
    (baseline_d, baseline_d_ms) = timed(lambda: local(d_model, d_device), d_device)
    (pd, pd_ms) = timed(separated, p_device)
    return dict(prompt_ids=list(prompt), max_new_tokens=max_new_tokens, budget=budget,
                capacity=capacity, baseline=baseline, baseline_d=baseline_d, pd=pd,
                baseline_total_ms=baseline_ms, baseline_d_total_ms=baseline_d_ms,
                pd_total_ms=pd_ms,
                pd_phase_sum_ms=pd["prefill_ms"] + pd["export_ms"] + pd["transfer_ms"]
                + pd["import_ms"] + pd["decode_ms"])


def run(model_directory, p_device, d_device, repeats=2, output=None,
        prompt_tokens=96, max_new_tokens=24, budget=32, capacity=256):
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("repeats must be between 1 and 3")
    import torch
    from transformers import AutoTokenizer
    from .model_runner import ModelRunner

    torch.set_num_threads(1)
    load_start = perf_counter_ns()
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    p_model = ModelRunner.from_pretrained(model_directory, p_device, torch.float32, capacity).model
    d_model = ModelRunner.from_pretrained(model_directory, d_device, torch.float32, capacity).model
    for device in (p_device, d_device):
        if device.startswith("npu"):
            torch.npu.synchronize(device)
    load_ms = (perf_counter_ns() - load_start) / 1e6

    warm = ModelRunner(p_model, capacity)
    from .engine import Request
    from .planning import plan_step
    from .kv_cache import SlotPool
    slots = SlotPool(capacity).reserve("warm", 16)
    warm.forward_batch((plan_step(Request("warm", (2, 3, 4, 5, 6, 7, 8, 9), 1), slots, 0, 8),))
    warm.release("warm")
    if p_device.startswith("npu"):
        torch.npu.synchronize(p_device)

    trials = []
    for _ in range(repeats):
        trials.append(run_trial((p_model, d_model), tokenizer, prompt_tokens=prompt_tokens,
                                max_new_tokens=max_new_tokens, budget=budget, capacity=capacity,
                                p_device=p_device, d_device=d_device))
    baseline_tokens = trials[0]["baseline"]["tokens"]
    baseline_logits = trials[0]["baseline"].pop("_logits")
    trials[0]["baseline_d"].pop("_logits", None)
    for trial in trials[1:]:
        trial["baseline"].pop("_logits", None)
        trial["baseline_d"].pop("_logits", None)
    for trial in trials:
        pd = trial["pd"]
        trial_logits = pd.pop("_logits")
        pd["tokens_match"] = pd["tokens"] == baseline_tokens
        delta = (trial_logits.float() - baseline_logits.float()).abs()
        pd["first_decode_max_abs"] = float(delta.max())
        pd["first_decode_allclose"] = bool(torch.allclose(
            trial_logits, baseline_logits, atol=1e-4, rtol=2e-4))
    sources = ("verify_pd.py", "model_runner.py", "planning.py", "engine.py", "kv_cache.py",
               "hybrid_cache.py", "tensor_cache.py", "models/qwen3_5.py", "models/qwen2.py")
    report = dict(
        model=Path(model_directory).name, p_device=p_device, d_device=d_device,
        dtype="float32", python=platform.python_version(), torch=torch.__version__,
        load_ms=load_ms, repeats=repeats, prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens, budget=budget, capacity=capacity,
        scope="single-process 1P1D prototype on two logical Ascend devices; host-staged state copy; "
              "greedy, FP32, no network, no serving concurrency or speedup claim",
        trials=trials,
        median=dict(
            baseline_total_ms=median(trial["baseline_total_ms"] for trial in trials),
            baseline_d_total_ms=median(trial["baseline_d_total_ms"] for trial in trials),
            pd_total_ms=median(trial["pd_total_ms"] for trial in trials),
            prefill_ms=median(trial["pd"]["prefill_ms"] for trial in trials),
            export_ms=median(trial["pd"]["export_ms"] for trial in trials),
            transfer_ms=median(trial["pd"]["transfer_ms"] for trial in trials),
            import_ms=median(trial["pd"]["import_ms"] for trial in trials),
            decode_ms=median(trial["pd"]["decode_ms"] for trial in trials),
            state_bytes=median(trial["pd"]["bytes"] for trial in trials),
        ),
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in sources},
    )
    if p_device.startswith("npu") or d_device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    report["passed"] = all(
        trial["baseline"]["clean"] and trial["baseline_d"]["clean"] and trial["pd"]["clean"]
        and trial["pd"]["tokens_match"]
        and trial["pd"]["first_decode_allclose"] for trial in trials)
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
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/pd.json"))
    args = parser.parse_args()
    report = run(args.model, args.p_device, args.d_device, args.repeats, args.output,
                 args.prompt_tokens, args.max_new_tokens, args.budget, args.capacity)
    row = report["median"]
    print(f"state {row['state_bytes']} bytes; prefill {row['prefill_ms']:.1f} ms; "
          f"transfer {row['transfer_ms']:.1f} ms; decode {row['decode_ms']:.1f} ms; "
          f"pd {row['pd_total_ms']:.1f} ms vs local-P {row['baseline_total_ms']:.1f} ms "
          f"vs local-D {row['baseline_d_total_ms']:.1f} ms")
    print(f"passed={report['passed']}; tokens match={all(t['pd']['tokens_match'] for t in report['trials'])}; "
          f"first-logit max abs={max(t['pd']['first_decode_max_abs'] for t in report['trials'])}")


if __name__ == "__main__":
    main()
