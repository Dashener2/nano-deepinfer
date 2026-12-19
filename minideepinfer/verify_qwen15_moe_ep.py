"""Real-weight two-rank expert-parallel verification for Qwen1.5-MoE."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from statistics import median, quantiles

import torch
import torch.distributed as dist

from .batch_engine import BatchEngine
from .engine import Step
from .model_runner import ModelRunner
from .moe_collective import launch
from .moe_evidence import evidence
from .models.qwen2_moe import Qwen2MoeEPForCausalLM

PROMPTS = {
    "capital": "The capital of France is",
    "fibonacci": "def fibonacci(n):",
    "fox": "The quick brown fox jumps over the lazy dog.",
}
FORCED_TEXT = " Paris. The answer is clear."
FORCED_STEPS = 4

CASES = [
    dict(
        name="mixed_uneven", chunked=True, budget=8, capacity=64,
        ranks=[
            [("capital", 6), ("fibonacci", 6)],
            [("fox", 6)],
        ],
    ),
    dict(
        name="one_side_finishes", chunked=False, budget=32, capacity=64,
        ranks=[
            [("capital", 2)],
            [("fibonacci", 6)],
        ],
    ),
    dict(
        name="empty_rank", chunked=False, budget=32, capacity=64,
        ranks=[
            [("capital", 4)],
            [],
        ],
    ),
]


class ObservedRunner:
    def __init__(self, runner):
        self.runner = runner
        self.last_plans = []

    def run_batch(self, steps):
        self.last_plans = [
            dict(request_id=step.request_id, phase=step.phase,
                 input_len=len(step.input_ids), positions=list(step.positions))
            for step in steps
        ]
        return self.runner.run_batch(steps)

    def release(self, request_id):
        self.runner.release(request_id)

    def synchronize(self):
        self.runner.synchronize()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_identity(model):
    config = model.config
    return {
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "num_experts": config.num_experts,
        "num_experts_per_tok": config.num_experts_per_tok,
        "moe_intermediate_size": config.moe_intermediate_size,
        "shared_expert_intermediate_size": config.shared_expert_intermediate_size,
        "norm_topk_prob": config.norm_topk_prob,
    }


def logit_metrics(actual, expected, *, atol=0.125, rtol=0.01):
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    delta = actual - expected
    return {
        "passed": bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
        "atol": atol,
        "rtol": rtol,
        "max_abs": float(delta.abs().max()),
        "rms": float(delta.square().mean().sqrt()),
        "top1_agreement": float((actual.argmax(-1) == expected.argmax(-1)).float().mean()),
        "first_difference": next(
            (i for i, equal in enumerate((actual == expected).flatten().tolist()) if not equal),
            None,
        ),
    }


def run_reference(model_dir, device, output_json, reference_file):
    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer

    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt_manifest = os.getenv("QWEN15_EP_PROMPTS")
    if prompt_manifest:
        prompt_ids = json.loads(Path(prompt_manifest).read_text())["prompts"]
    else:
        prompt_ids = {key: tokenizer.encode(text) for key, text in PROMPTS.items()}
    forced_ids = tokenizer.encode(FORCED_TEXT, add_special_tokens=False)[:FORCED_STEPS]
    max_new_tokens = int(os.getenv("QWEN15_EP_MAX_NEW", "6"))
    model = ModelRunner.from_pretrained(model_dir, device, torch.bfloat16, 64)
    expected_sequences = {}
    for key in prompt_ids:
        reference_runner = ModelRunner(model.model, 64)
        engine = BatchEngine(reference_runner, 64, 1, 64, False)
        request = engine.submit(prompt_ids[key], max_new_tokens, None)
        list(engine.run())
        expected_sequences[key] = list(request.output_ids)
        if engine.cache.free_count != 64 or reference_runner._prefixes:
            raise RuntimeError(f"reference cleanup failed for {key}")

    def fixed_logits(key):
        runner = ModelRunner(model.model, 64)
        captured = {}
        layer_captures = {}

        def capture(_module, inputs, output):
            if key not in captured:
                captured[key] = (inputs[0].detach().cpu().clone(),
                                 output.detach().cpu().clone())

        def capture_layer(index):
            def hook(_module, _inputs, output):
                if index not in layer_captures:
                    layer_captures[index] = output.detach().cpu().clone()
            return hook

        handle = model.model.model.layers[0].mlp.register_forward_hook(capture)
        handles = [
            layer.register_forward_hook(capture_layer(index))
            for index, layer in enumerate(model.model.model.layers)
        ]
        try:
            prefix, rows = [], []
            work = [("prefill", prompt_ids[key])]
            work += [("decode", [token]) for token in forced_ids]
            with torch.inference_mode():
                for phase, tokens in work:
                    start = len(prefix)
                    prefix.extend(tokens)
                    end = len(prefix)
                    step = Step("fixed", phase, tuple(tokens), tuple(range(start, end)),
                                tuple(range(start, end)), tuple(range(end)), True)
                    logits = runner.forward(step)
                    rows.append(logits.detach().cpu())
        finally:
            handle.remove()
            for item in handles:
                item.remove()
            runner.release("fixed")
        layer_input, layer_output = captured[key]
        layers = [layer_captures[index] for index in range(len(model.model.model.layers))]
        return rows, layer_input, layer_output, layers

    fixed = {}
    captured_layers = {}
    layer_outputs = {}
    for key in ("capital", "fibonacci"):
        fixed[key], layer_inputs, layer_outputs_key, layers = fixed_logits(key)
        captured_layers[key] = (layer_inputs, layer_outputs_key)
        layer_outputs[key] = layers
    layer_input, layer_output = captured_layers["capital"]
    torch.save({
        "prompts": prompt_ids,
        "forced_ids": forced_ids,
        "expected_sequences": expected_sequences,
        "fixed_prefix": fixed,
        "layer0_input": layer_input,
        "layer0_output": layer_output,
        "layer_outputs": layer_outputs,
    }, reference_file)
    summary = {
        "passed": True,
        "model": str(Path(model_dir).resolve()),
        "device": device,
        "dtype": "bfloat16",
        "prompts": prompt_ids,
        "forced_ids": forced_ids,
        "expected_sequences": expected_sequences,
        "fixed_prefix_steps": {key: len(rows) for key, rows in fixed.items()},
        "layer_output_layers": {key: len(rows) for key, rows in layer_outputs.items()},
        "layer0_input_shape": list(layer_input.shape),
        "layer0_output_shape": list(layer_output.shape),
        "layer0_input_sha256": hashlib.sha256(layer_input.contiguous().float().numpy().tobytes()).hexdigest(),
        "layer0_output_sha256": hashlib.sha256(layer_output.contiguous().float().numpy().tobytes()).hexdigest(),
        "reference_file": str(reference_file),
        "packages": {
            "torch": torch.__version__,
            "torch_npu": __import__("torch_npu").__version__,
            "transformers": __import__("transformers").__version__,
        },
        "python": platform.python_version(),
        "peak_allocated": torch.npu.max_memory_allocated(device),
        "config_sha256": sha256_file(Path(model_dir) / "config.json"),
        "index_sha256": sha256_file(Path(model_dir) / "model.safetensors.index.json"),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def active_cases():
    path = os.getenv("QWEN15_EP_CASES")
    if path:
        data = json.loads(Path(path).read_text())
        return data["cases"] if isinstance(data, dict) else data
    return CASES


def case_requests(case, rank):
    return [(item, case["max_new_tokens"]) if isinstance(item, str) else tuple(item)
            for item in case["ranks"][rank]]


def verify(rank, device):
    torch_npu = __import__("torch_npu")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    model_dir = os.environ["QWEN15_EP_MODEL"]
    reference_file = os.environ["QWEN15_EP_REFERENCE"]
    placement_path = os.getenv("QWEN15_EP_PLACEMENT")
    placement = json.loads(Path(placement_path).read_text())["placement"] if placement_path else None
    route_policy = os.getenv("QWEN15_EP_ROUTE_POLICY", "fixed")
    from transformers import AutoTokenizer

    reference = torch.load(reference_file, map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    started = time.perf_counter()
    model, model_info = Qwen2MoeEPForCausalLM.from_pretrained_ep(
        model_dir, device, torch.bfloat16, rank, 2, dist.group.WORLD,
        placement=placement, route_policy=route_policy,
    )
    load_seconds = time.perf_counter() - started
    profiler = None
    trace_path = None
    if os.getenv("QWEN15_EP_PROFILE") == "timeline":
        import torch_npu.profiler as profiler_api
        trace_path = Path(os.getenv("QWEN15_EP_TRACE", f"/tmp/qwen15-ep-trace-{rank}.json").format(rank=rank))
        profiler = profiler_api.profile(
            activities=[profiler_api.ProfilerActivity.CPU, profiler_api.ProfilerActivity.NPU],
            record_shapes=False, profile_memory=False, with_stack=False)
        profiler.__enter__()

    benchmark_mode = os.getenv("QWEN15_EP_BENCHMARK") == "1"
    result = {
        "rank": rank,
        "device": device,
        "pid": os.getpid(),
        "model": model_identity(model),
        "model_info": model_info,
        "load_seconds": load_seconds,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "transformers": __import__("transformers").__version__,
        "cases": {},
    }

    if benchmark_mode:
        result["layer_case"] = {"passed": False, "skipped": True, "status": "SKIPPED", "reason": "MOE-031 generation-only benchmark"}
        result["fixed_prefix"] = {"passed": False, "skipped": True, "status": "SKIPPED", "reason": "MOE-031 generation-only benchmark"}
    else:
        # One real MoE layer, using the real hidden input captured from the
        # single-device full-model prefill of the capital prompt.
        layer_input = reference["layer0_input"]
        layer_output = reference["layer0_output"]
        length = layer_input.shape[0]
        split = (length + 1) // 2
        start, end = ((0, split) if rank == 0 else (split, length))
        model.reset_ep_stats()
        with torch.inference_mode():
            actual_layer = model.model.layers[0].mlp(layer_input[start:end].to(device))
        layer_metrics = logit_metrics(actual_layer, layer_output[start:end])
        layer_metrics["local_tokens"] = end - start
        layer_metrics["stats"] = model.ep_stats()
        result["layer_case"] = layer_metrics

        # Fixed-prefix logits: each rank owns one prompt and compares every
        # prefill/decode step against the isolated single-device Nano baseline.
        prompt_key = "capital" if rank == 0 else "fibonacci"
        runner = ModelRunner(model, 64)
        model.reset_ep_stats()
        fixed_rows = []
        layer_captures = {}

        def capture_layer(index):
            def hook(_module, _inputs, output):
                if index not in layer_captures:
                    layer_captures[index] = output.detach().cpu().clone()
            return hook

        layer_handles = [
            layer.register_forward_hook(capture_layer(index))
            for index, layer in enumerate(model.model.layers)
        ]
        prefix = []
        step_number = 0
        try:
            with torch.inference_mode():
                work = [("prefill", reference["prompts"][prompt_key])]
                work += [("decode", [token]) for token in reference["forced_ids"]]
                for phase, tokens in work:
                    start_pos = len(prefix)
                    prefix.extend(tokens)
                    end_pos = len(prefix)
                    step = Step("fixed", phase, tuple(tokens), tuple(range(start_pos, end_pos)),
                                tuple(range(start_pos, end_pos)), tuple(range(end_pos)), True)
                    actual = runner.forward(step)
                    expected = reference["fixed_prefix"][prompt_key][step_number]
                    metrics = logit_metrics(actual, expected)
                    metrics.update(phase=phase, step=step_number, context_tokens=end_pos,
                                   input_ids=list(tokens))
                    fixed_rows.append(metrics)
                    step_number += 1
                torch.npu.synchronize(device)
        finally:
            for item in layer_handles:
                item.remove()
            runner.release("fixed")
        layer_rows = []
        for index, expected in enumerate(reference["layer_outputs"][prompt_key]):
            actual = layer_captures[index]
            metrics = logit_metrics(actual, expected)
            metrics["layer"] = index
            layer_rows.append(metrics)
        result["fixed_prefix"] = {
            "prompt": prompt_key,
            "rows": fixed_rows,
            "layer_rows": layer_rows,
            "layer_outputs_passed": all(row["passed"] for row in layer_rows),
            "layer_outputs_max_abs": max(row["max_abs"] for row in layer_rows),
            "layer_outputs_max_rms": max(row["rms"] for row in layer_rows),
            "passed": (all(row["passed"] for row in fixed_rows)
                       and all(row["passed"] for row in layer_rows)),
            "stats": model.ep_stats(),
        }

    # Full generation cases under the project BatchEngine and ModelRunner.
    for case in active_cases():
        model.reset_ep_stats()
        wrapped = ObservedRunner(ModelRunner(model, case["capacity"]))
        engine = BatchEngine(
            wrapped, case["capacity"], case.get("max_num_seqs", 2), case["budget"], case["chunked"],
        )
        specs = case_requests(case, rank)
        requests = [engine.submit(reference["prompts"][key], max_new, None)
                    for key, max_new in specs]
        rounds = []
        sync_empty_rounds = 0
        active_rounds = 0
        torch.npu.synchronize(device)
        case_start = time.perf_counter()
        while True:
            local_active = any(request.finish_reason is None for request in requests)
            flag = torch.tensor([1.0 if local_active else 0.0], dtype=torch.float32, device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.SUM)
            if float(flag.item()) == 0.0:
                break
            if local_active:
                wrapped.last_plans = []
                outputs = engine.step()
                active_rounds += 1
                plans = wrapped.last_plans
                token_rows = [
                    dict(request_id=output.request_id, phase=output.phase,
                         token_id=output.token_id, finish_reason=output.finish_reason,
                         num_cached_tokens=output.num_cached_tokens)
                    for output in outputs
                ]
                rounds.append(dict(active=True, sync_empty=False, plans=plans, outputs=token_rows,
                                   elapsed_ms=(time.perf_counter() - case_start) * 1000))
            else:
                model.sync_empty()
                sync_empty_rounds += 1
                rounds.append(dict(active=False, sync_empty=True, plans=[], outputs=[],
                                   elapsed_ms=(time.perf_counter() - case_start) * 1000))
            torch.npu.synchronize(device)
        case_seconds = time.perf_counter() - case_start
        expected_rows = []
        match = True
        for request, (key, max_new) in zip(requests, specs):
            expected = reference["expected_sequences"][key][:max_new]
            output = list(request.output_ids)
            matches = output == expected
            match = match and matches
            expected_rows.append(dict(
                prompt=key, max_new=max_new, expected_ids=expected,
                actual_ids=output, match=matches,
                finish_reason=request.finish_reason,
            ))
        result["cases"][case["name"]] = {
            "status": "PASS" if match and engine.cache.free_count == case["capacity"] and len(wrapped.runner._prefixes) == 0 else "FAIL",
            "rank_requests": specs,
            "requests": expected_rows,
            "all_match": match,
            "seconds": case_seconds,
            "rounds": rounds,
            "round_count": len(rounds),
            "active_rounds": active_rounds,
            "sync_empty_rounds": sync_empty_rounds,
            "free_slots": engine.cache.free_count,
            "capacity": case["capacity"],
            "live_prefixes": len(wrapped.runner._prefixes),
            "stats": model.ep_stats(),
        }
        torch.npu.synchronize(device)
        result["cases"][case["name"]]["peak_allocated"] = torch.npu.max_memory_allocated()
        model.reset_ep_stats()

    torch.npu.synchronize(device)
    if profiler is not None:
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(trace_path))
        result["profiler"] = {
            "mode": "timeline", "path": str(trace_path),
            "bytes": trace_path.stat().st_size,
            "sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        }
    result["peak_allocated"] = torch.npu.max_memory_allocated()
    result["current_allocated"] = torch.npu.memory_allocated()
    return result


def status_from_result(row):
    if row.get('status') == 'FAIL':
        return 'FAIL'
    if row.get("skipped"):
        return "SKIPPED"
    return 'PASS' if row.get('passed') is True and row.get('status', 'PASS') == 'PASS' else 'FAIL'


def joint_status(rows):
    states = {status_from_result(row) for row in rows}
    return states.pop() if len(rows) == 2 and len(states) == 1 else 'FAIL'


def summarize(report, devices, reference_path):
    ranks = {row["rank"]: row for row in report["ranks"]}
    if set(ranks) != {0, 1} or len(report['ranks']) != 2:
        raise ValueError("missing EP rank result")
    cases = {}
    for case in active_cases():
        name = case["name"]
        rows = [ranks[rank]["cases"][name] for rank in range(2)]
        rounds = [row["round_count"] for row in rows]
        layer_calls = [row["stats"]["layer_calls"] for row in rows]
        # Every rank must execute the same number of layers and collectives.
        synchronized = (rounds[0] == rounds[1] and layer_calls[0] == layer_calls[1]
                        and all(row["free_slots"] == row["capacity"] for row in rows)
                        and all(row["live_prefixes"] == 0 for row in rows))
        combined_calls = {}
        for row in rows:
            for expert, count in row["stats"]["expert_calls"].items():
                combined_calls[expert] = combined_calls.get(expert, 0) + count
        phases = [
            plan["phase"]
            for row in rows
            for round_row in row["rounds"]
            for plan in round_row["plans"]
        ]
        input_tokens = sum(
            plan["input_len"]
            for row in rows for round_row in row["rounds"] for plan in round_row["plans"]
        )
        top_k = ranks[0]["model"]["num_experts_per_tok"]
        layers = ranks[0]["model"]["num_hidden_layers"]
        expected_calls = input_tokens * top_k * layers
        total_calls = sum(combined_calls.values())
        output_tokens = sum(
            len(request["actual_ids"])
            for row in rows for request in row["requests"]
        )
        max_seconds = max(row["seconds"] for row in rows)
        calls_values = list(combined_calls.values())
        remote_observed = any(
            rows[rank]["stats"]["sends"][1 - rank] > 0 or
            rows[rank]["stats"]["receives"][1 - rank] > 0
            for rank in range(2)
        )
        weight_bytes = [ranks[rank]["model_info"]["weight_bytes"] for rank in range(2)]
        delivery = {}
        for rank, rank_row in enumerate(rows):
            for round_row in rank_row["rounds"]:
                for output in round_row["outputs"]:
                    if output["token_id"] is not None:
                        delivery.setdefault((rank, output["request_id"]), []).append(round_row["elapsed_ms"])
        ttft = [times[0] for times in delivery.values() if times]
        itl = [b - a for times in delivery.values() for a, b in zip(times, times[1:])]

        stage_ms_by_rank = [
            {stage: value / 1e6 for stage, value in row["stats"].get("stages_ns", {}).items()}
            for row in rows
        ]
        stage_ms_total = {}
        for rank_stages in stage_ms_by_rank:
            for stage, value in rank_stages.items():
                stage_ms_total[stage] = stage_ms_total.get(stage, 0) + value

        case_status = 'PASS' if (all(row['all_match'] and row['status'] == 'PASS' for row in rows)
                                 and synchronized and total_calls == expected_calls and remote_observed) else 'FAIL'
        cases[name] = {
            "status": case_status,
            "passed": case_status == "PASS",
            "synchronized_layer_order": synchronized,
            "global_work_preserved": total_calls == expected_calls,
            "input_tokens_processed": input_tokens,
            "total_expert_calls": total_calls,
            "expected_expert_calls": expected_calls,
            "round_counts": rounds,
            "sync_empty_rounds": [row["sync_empty_rounds"] for row in rows],
            "active_rounds": [row["active_rounds"] for row in rows],
            "seconds": [row["seconds"] for row in rows],
            "max_rank_seconds": max_seconds,
            "output_tokens": output_tokens,
            "output_tokens_per_s": output_tokens / max_seconds if max_seconds > 0 else None,
            "ttft_p50": median(ttft) if ttft else None,
            "ttft_p95": quantiles(ttft, n=100, method="inclusive")[94] if len(ttft) > 1 else (ttft[0] if ttft else None),
            "itl_p50": median(itl) if itl else None,
            "itl_p95": quantiles(itl, n=100, method="inclusive")[94] if len(itl) > 1 else (itl[0] if itl else None),
            "outputs": [
                {"rank": rank, "requests": rows[rank]["requests"]}
                for rank in range(2)
            ],
            "stage_ms_by_rank": stage_ms_by_rank,
            "stage_ms_total": stage_ms_total,
            "communication": [
                {"rank": rank, "sends": rows[rank]["stats"]["sends"],
                 "receives": rows[rank]["stats"]["receives"],
                 "payload_bytes": rows[rank]["stats"]["payload_bytes"],
                 "metadata_bytes": rows[rank]["stats"]["metadata_bytes"]}
                for rank in range(2)
            ],
            "remote_communication_observed": remote_observed,
            "expert_calls": combined_calls,
            "expert_call_distribution": {
                "distinct_experts": len(calls_values),
                "min": min(calls_values) if calls_values else 0,
                "max": max(calls_values) if calls_values else 0,
                "mean": sum(calls_values) / len(calls_values) if calls_values else 0,
                "max_experts": sorted(combined_calls, key=combined_calls.get, reverse=True)[:5],
            },
            "expert_calls_by_rank": [row["stats"]["expert_calls"] for row in rows],
            "route_counts_by_rank_layer": [row["stats"].get("route_counts_by_layer", {}) for row in rows],
            "route_counts_by_layer": {
                layer: {expert: sum(stats.get(layer, {}).get(expert, 0) for stats in
                                    [row["stats"].get("route_counts_by_layer", {}) for row in rows])
                        for expert in {expert for row in rows
                                       for expert in row["stats"].get("route_counts_by_layer", {}).get(layer, {})}}
                for layer in {layer for row in rows
                              for layer in row["stats"].get("route_counts_by_layer", {})}
            },
            "peak_allocated": [row["peak_allocated"] for row in rows],
            "peak_allocated_delta_from_weights": [
                rows[rank]["peak_allocated"] - weight_bytes[rank] for rank in range(2)
            ],
            "phases_seen": sorted(set(phases)),
            "mixed_prefill_decode_seen": any(
                {plan["phase"] for plan in round_row["plans"]} == {"prefill", "decode"}
                for row in rows for round_row in row["rounds"]
            ),
        }
    layer_rows = [ranks[rank]["layer_case"] for rank in range(2)]
    fixed_rows = [ranks[rank]["fixed_prefix"] for rank in range(2)]
    layer_status = joint_status(layer_rows)
    fixed_status = joint_status(fixed_rows)
    case_statuses = {name: row["status"] for name, row in cases.items()}
    execution = report.get('execution_passed') is True and report.get('exitcodes') == [0, 0]
    cases_ok = bool(cases) and all(value == 'PASS' for value in case_statuses.values())
    complete_pass = execution and cases_ok and layer_status == fixed_status == 'PASS'
    skipped = (os.getenv('QWEN15_EP_BENCHMARK') == '1' and execution and cases_ok
               and layer_status == fixed_status == 'SKIPPED')
    top_status = 'PASS' if complete_pass else ('PASS_WITH_SKIPPED' if skipped else 'FAIL')
    result = {
        "status": top_status,
        "scope": "two-rank real-weight Qwen1.5-MoE EP; layer0 MLP, fixed-prefix logits and BatchEngine generation",
        "backend": "hccl",
        "tp": 1,
        "devices": list(devices),
        "model": ranks[0]["model"],
        "rank_models": {
            str(rank): {
                "device": ranks[rank]["device"],
                "model_info": ranks[rank]["model_info"],
                "load_seconds": ranks[rank]["load_seconds"],
                "peak_allocated": ranks[rank]["peak_allocated"],
                "current_allocated": ranks[rank]["current_allocated"],
                "profiler": ranks[rank].get("profiler"),
            }
            for rank in range(2)
        },
        "layer0": {
            "status": layer_status,
            "passed": layer_status == "PASS",
            "skipped": all(row.get("skipped", False) for row in layer_rows),
            "rank_rows": layer_rows,
        },
        "fixed_prefix": {
            "status": fixed_status,
            "passed": fixed_status == "PASS",
            "skipped": all(row.get("skipped", False) for row in fixed_rows),
            "rank_rows": fixed_rows,
        },
        "cases": cases,
        "all_passed": complete_pass,
        "all_cases_passed": cases_ok,
        "layer_status": layer_status,
        "fixed_prefix_status": fixed_status,
        "peak_allocated": [ranks[rank]["peak_allocated"] for rank in range(2)],
        "timing_scope": "perf_counter wall time includes scheduling, HCCL communication and per-round NPU synchronize; profiler is off and timing is not mixed with traces",
        "profiling": "not enabled for timed EP cases",
        "reference_file": str(reference_path),
        "execution_passed": execution, "exitcodes": report.get('exitcodes'),
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    ref = sub.add_parser("reference")
    ref.add_argument("--model", required=True)
    ref.add_argument("--device", default="npu:0")
    ref.add_argument("--output", type=Path, required=True)
    ref.add_argument("--reference-file", type=Path, required=True)
    ep = sub.add_parser("ep")
    ep.add_argument("--model", required=True)
    ep.add_argument("--reference-file", type=Path, required=True)
    ep.add_argument("--output", type=Path, required=True)
    ep.add_argument("--devices", default="npu:0,npu:1")
    ep.add_argument("--timeout", type=float, default=900)
    ep.add_argument("--cases", type=Path)
    ep.add_argument("--benchmark", action="store_true")
    ep.add_argument("--stage-timing", action="store_true")
    ep.add_argument("--stage-sync", action="store_true")
    ep.add_argument("--placement", type=Path)
    ep.add_argument("--route-policy", choices=("fixed", "round_robin", "static_local"), default="fixed")
    args = parser.parse_args(argv)
    if args.mode == "reference":
        summary = run_reference(args.model, args.device, args.output, args.reference_file)
        print(json.dumps({k: summary[k] for k in ("passed", "expected_sequences",
                                                  "layer0_input_shape", "peak_allocated")},
                         ensure_ascii=False))
        return 0
    devices = args.devices.split(",")
    os.environ["QWEN15_EP_MODEL"] = str(Path(args.model).resolve())
    if args.cases:
        os.environ["QWEN15_EP_CASES"] = str(args.cases.resolve())
    if args.placement:
        os.environ["QWEN15_EP_PLACEMENT"] = str(args.placement.resolve())
    os.environ["QWEN15_EP_ROUTE_POLICY"] = args.route_policy
    os.environ['QWEN15_EP_BENCHMARK'] = str(int(args.benchmark))
    if args.stage_timing:
        os.environ["QWEN15_EP_STAGE_TIMING"] = "1"
    if args.stage_sync:
        os.environ["QWEN15_EP_STAGE_SYNC"] = "1"
    os.environ["QWEN15_EP_REFERENCE"] = str(Path(args.reference_file).resolve())
    report = {}
    try:
        report = launch(devices, experiment=verify, timeout=args.timeout)
        ep_report = summarize(report, devices, args.reference_file)
    except Exception as exc:
        ep_report = dict(status='FAIL', execution_passed=False, error=repr(exc), worker_report=report,
                         all_cases_passed=False, cases={}, layer0=dict(passed=False, status='FAIL'),
                         fixed_prefix=dict(passed=False, status='FAIL'))
    ep_report.update(evidence(devices, "verify_qwen15_moe_ep.py", "models/qwen2_moe.py",
                              "models/qwen2.py", "model_runner.py", "batch_engine.py",
                              "moe_collective.py"))
    try:
        watchdog = launch(devices, mode='stall', timeout=args.timeout)
    except Exception as exc:
        watchdog = dict(error=repr(exc))
    ep_report["watchdog_timeout"] = watchdog
    ep_report["model_dir"] = str(Path(args.model).resolve())
    ep_report["config_sha256"] = sha256_file(Path(args.model) / "config.json")
    ep_report["index_sha256"] = sha256_file(Path(args.model) / "model.safetensors.index.json")
    codes = watchdog.get('exitcodes') or []
    ep_report['watchdog_cleanup_passed'] = (watchdog.get('timeout_detected') is True
        and len(codes) == 2 and all(code in (-15, -9) for code in codes))
    if not ep_report['watchdog_cleanup_passed']:
        ep_report['status'] = 'FAIL'
    ep_report['command_ok'] = ep_report['status'] in ('PASS', 'PASS_WITH_SKIPPED')
    ep_report["passed"] = ep_report["status"] == "PASS"
    ep_report['all_passed'] = ep_report['passed']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ep_report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "passed": ep_report["passed"], "layer0": ep_report["layer0"]["passed"],
        "fixed_prefix": ep_report["fixed_prefix"]["passed"],
        "cases": {key: row["passed"] for key, row in ep_report["cases"].items()},
        "watchdog": ep_report["watchdog_timeout"],
    }, ensure_ascii=False))
    return 0 if ep_report["command_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
