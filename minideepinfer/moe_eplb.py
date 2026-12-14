"""Teaching MoE routing and expert-parallel load balancing on synthetic tokens."""

from dataclasses import dataclass
from time import perf_counter_ns

import torch
from torch import nn
from torch.nn import functional as F
from copy import deepcopy


class Expert(nn.Module):
    def __init__(self, hidden, intermediate, device=None, dtype=None):
        super().__init__()
        self.up = nn.Linear(hidden, intermediate, bias=False, device=device, dtype=dtype)
        self.down = nn.Linear(intermediate, hidden, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class TopKRouter(nn.Module):
    def __init__(self, hidden, experts, top_k, device=None, dtype=None):
        super().__init__()
        if top_k < 1 or top_k > experts:
            raise ValueError("top_k must be between 1 and the expert count")
        self.top_k = top_k
        self.gate = nn.Linear(hidden, experts, bias=True, device=device, dtype=dtype)

    def forward(self, x):
        logits = self.gate(x)
        values, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(values.float(), dim=-1).to(x.dtype)
        return indices, weights


class MoEBlock(nn.Module):
    def __init__(self, hidden, intermediate, experts, top_k, device=None, dtype=None):
        super().__init__()
        if experts < 1:
            raise ValueError("expert count must be positive")
        self.hidden = hidden
        self.num_experts = experts
        self.top_k = top_k
        self.experts = nn.ModuleList(Expert(hidden, intermediate, device, dtype) for _ in range(experts))
        self.router = TopKRouter(hidden, experts, top_k, device, dtype)

    def route(self, x):
        return self.router(x)

    def reference_forward(self, x, indices, weights):
        """Per-token loop; the oracle for the grouped implementation."""
        output = torch.zeros_like(x)
        for token in range(x.shape[0]):
            for position in range(self.top_k):
                expert = int(indices[token, position])
                output[token] += self.experts[expert](x[token:token + 1])[0] * weights[token, position]
        return output

    def forward_parallel(self, x, indices, weights):
        """Group tokens per logical expert, then weighted-combine."""
        output = torch.zeros_like(x)
        for expert in range(self.num_experts):
            mask = indices == expert
            rows = mask.any(-1).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            row_weights = weights[rows][mask[rows]].unsqueeze(-1)
            output[rows] += self.experts[expert](x[rows]) * row_weights
        return output


def block_placement(experts, devices):
    if experts % devices:
        raise ValueError("experts must divide evenly across devices")
    per_device = experts // devices
    return {expert: (expert // per_device,) for expert in range(experts)}


def simulate(indices, token_devices, placement, devices, hidden, dtype_bytes=2):
    """Assign each token-expert call to the least-loaded replica."""
    loads = [0] * devices
    remote = 0
    for token in range(indices.shape[0]):
        for position in range(indices.shape[1]):
            expert = int(indices[token, position])
            replicas = placement[expert]
            if not replicas:
                raise ValueError("every expert needs at least one replica")
            device = min(replicas, key=lambda d: (loads[d], d != int(token_devices[token]), d))
            loads[device] += 1
            remote += int(device != int(token_devices[token]))
    bytes_moved = remote * hidden * dtype_bytes * 2
    return dict(device_loads=loads, remote_calls=remote, bytes_moved=bytes_moved,
                mean=sum(loads) / devices, imbalance=max(loads) / (sum(loads) / devices))


def dispatch_plan(indices, token_devices, placement, devices):
    """Return one concrete replica assignment for every token/top-k call."""
    loads = [0] * devices
    assignments = []
    for token in range(indices.shape[0]):
        for position in range(indices.shape[1]):
            expert = int(indices[token, position])
            replicas = tuple(placement[expert])
            if not replicas:
                raise ValueError('every expert needs at least one replica')
            target = min(replicas, key=lambda device: (loads[device], device != int(token_devices[token]), device))
            loads[target] += 1
            assignments.append(dict(token=token, position=position, expert=expert,
                                    source_device=int(token_devices[token]), target_device=target,
                                    remote=target != int(token_devices[token])))
    return assignments


def placed_forward(x, indices, weights, placement, expert_copies, token_devices=None):
    """Execute through the selected expert replica and restore token order.

    `expert_copies` is keyed by `(target_device, logical_expert)`. Keeping the
    key explicit makes a wrong replica observable in the CPU oracle tests.
    """
    if token_devices is None:
        token_devices = [0] * x.shape[0]
    devices = max(max(placement[expert]) for expert in placement) + 1
    assignments = dispatch_plan(indices, token_devices, placement, devices)
    output = torch.zeros_like(x)
    for assignment in assignments:
        key = (assignment['target_device'], assignment['expert'])
        if key not in expert_copies:
            raise ValueError(f'missing expert replica {key}')
        token = assignment['token']
        position = assignment['position']
        value = expert_copies[key](x[token:token + 1])[0]
        output[token] += value * weights[token, position]
    return output, assignments


def clone_expert_copies(moe, placement, perturb=None):
    """Build CPU replicas for execution-semantic tests."""
    copies = {}
    for expert, replicas in placement.items():
        for device in replicas:
            copy = deepcopy(moe.experts[expert]).eval()
            if perturb is not None and (device, expert) == perturb:
                with torch.no_grad():
                    next(copy.parameters()).add_(1.0)
            copies[(device, expert)] = copy
    return copies


def plan_eplb(indices, token_devices, placement, devices, hidden, extra_replicas,
              dtype_bytes=2):
    """Greedily add replicas of hot experts to the currently least-loaded devices."""
    if type(extra_replicas) is not int or extra_replicas < 0:
        raise ValueError("extra_replicas must be a nonnegative integer")
    best = {expert: tuple(devices_) for expert, devices_ in placement.items()}
    best_row = simulate(indices, token_devices, best, devices, hidden, dtype_bytes)
    added = []
    for _ in range(extra_replicas):
        candidates = []
        for expert in sorted(best):
            for device in range(devices):
                if device in best[expert]:
                    continue
                trial = dict(best)
                trial[expert] = tuple(sorted(best[expert] + (device,)))
                row = simulate(indices, token_devices, trial, devices, hidden, dtype_bytes)
                candidates.append((row["imbalance"], row["bytes_moved"], expert, device, trial, row))
        if not candidates:
            break
        _, _, expert, device, trial, row = min(candidates, key=lambda item: item[:2])
        best = trial
        best_row = row
        added.append(dict(expert=expert, device=device,
                          imbalance=row["imbalance"], remote_calls=row["remote_calls"]))
    return best, best_row, added


def build_toy_moe(hidden=64, intermediate=128, experts=8, top_k=2, device="cpu",
                  dtype=torch.float32):
    return MoEBlock(hidden, intermediate, experts, top_k, device=device, dtype=dtype)


@torch.inference_mode()
def run_case(seed=2026, tokens=4096, hidden=64, intermediate=128, experts=8, top_k=2,
             devices=2, extra_replicas=2, device="cpu"):
    torch.manual_seed(seed)
    moe = build_toy_moe(hidden, intermediate, experts, top_k, device=device)
    with torch.no_grad():
        moe.router.gate.bias.zero_()
        moe.router.gate.bias[:3] = 3.0  # Deliberate hotspot for balancing.
    x = torch.randn(tokens, hidden, device=device)
    token_devices = (torch.arange(tokens, device=device) % devices).tolist()
    start = perf_counter_ns()
    indices, weights = moe.route(x)
    grouped = moe.forward_parallel(x, indices, weights)
    base = block_placement(experts, devices)
    base_row = simulate(indices, token_devices, base, devices, hidden)
    plan, plan_row, added = plan_eplb(indices, token_devices, base, devices, hidden, extra_replicas)
    planned_copies = clone_expert_copies(moe, plan)
    planned, planned_trace = placed_forward(x, indices, weights, plan, planned_copies,
                                            token_devices=token_devices)
    perturb_key = (planned_trace[0]['target_device'], planned_trace[0]['expert'])
    perturbed = clone_expert_copies(moe, plan, perturb=perturb_key)
    perturbed_output, _ = placed_forward(x, indices, weights, plan, perturbed,
                                         token_devices=token_devices)
    if str(device).startswith("npu"):
        torch.npu.synchronize(device)
    host_end = perf_counter_ns()
    reference = moe.reference_forward(x, indices, weights)
    diagnostic_elapsed_ms = (perf_counter_ns() - start) / 1e6
    host_orchestrated_elapsed_ms = (host_end - start) / 1e6
    expert_loads = torch.bincount(indices.flatten(), minlength=experts).tolist()
    return dict(
        seed=seed, tokens=tokens, hidden=hidden, experts=experts, top_k=top_k,
        devices=devices, extra_replicas=extra_replicas,
        expert_loads=expert_loads,
        base_placement={str(k): list(v) for k, v in base.items()},
        eplb_placement={str(k): list(v) for k, v in plan.items()},
        added_replicas=added,
        base=base_row, eplb=plan_row,
        imbalance_reduction=base_row["imbalance"] / plan_row["imbalance"],
        output_max_abs=float((grouped - reference).abs().max()),
        output_allclose=bool(torch.allclose(grouped, reference, atol=1e-5, rtol=1e-5)),
        planned_output_allclose=bool(torch.allclose(planned, reference, atol=1e-5, rtol=1e-5)),
        grouped_matches_planned=bool(torch.allclose(planned, grouped, atol=1e-5, rtol=1e-5)),
        perturbed_replica_changes_output=not torch.equal(perturbed_output, reference),
        planned_target_device_counts=torch.bincount(
            torch.tensor([row['target_device'] for row in planned_trace]), minlength=devices).tolist(),
        planned_dispatch_trace=planned_trace[:16],
        host_orchestrated_elapsed_ms=host_orchestrated_elapsed_ms,
        diagnostic_elapsed_including_reference_ms=diagnostic_elapsed_ms,
    )


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("toy", "scaled"), default="toy")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--intermediate", type=int, default=128)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--extra-replicas", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("outputs/moe-eplb.json"))
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value]
    rows = []
    for seed in seeds:
        if args.mode == "scaled":
            rows.append(run_scaled_case(seed, args.tokens, args.hidden, args.experts,
                                        args.top_k, args.devices, args.extra_replicas, args.device))
        else:
            rows.append(run_case(seed, args.tokens, args.hidden, args.intermediate,
                                 args.experts, args.top_k, args.devices,
                                 args.extra_replicas, args.device))
    toy_checks_passed = args.mode == 'scaled' or all(
        row['output_allclose'] and row['planned_output_allclose']
        and row['grouped_matches_planned'] and row['perturbed_replica_changes_output']
        for row in rows)
    report = dict(
        device=args.device, mode=args.mode,
        scope="synthetic MoE routing + expert-parallel load simulation; "
              "not a trained model or the 397B checkpoint; no tokenizer or quality claim",
        python=platform.python_version(), torch=torch.__version__, cases=rows,
        median_imbalance_reduction=sorted(row["imbalance_reduction"] for row in rows)[len(rows) // 2],
         execution_check=('not_run' if args.mode == 'scaled' else ('passed' if toy_checks_passed else 'failed')),
         output_check=('not_run' if args.mode == 'scaled' else ('passed' if toy_checks_passed else 'failed')),
         all_outputs_close=(None if args.mode == 'scaled' else toy_checks_passed),
        source_sha256={"minideepinfer/moe_eplb.py": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest()},
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".partial")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    for row in rows:
        extra = "" if args.mode == "scaled" else f"; outputs close={row['output_allclose']}"
        print(f"seed {row['seed']}: load {row['base']['device_loads']} -> {row['eplb']['device_loads']}; "
              f"imbalance {row['base']['imbalance']:.3f} -> {row['eplb']['imbalance']:.3f}; "
              f"remote {row['base']['remote_calls']} -> {row['eplb']['remote_calls']}"
              f"{extra}")
    print(f"outputs close={report['all_outputs_close']}; "
           f"median reduction={report['median_imbalance_reduction']:.2f}x")
    return 0 if args.mode == 'scaled' or toy_checks_passed else 1




@torch.inference_mode()
def rebalance(loads, devices, replicas=0):
    """Greedy expert migration for a much larger expert count.

    This is a load-only planner: assign the hottest logical experts first to the
    least-loaded device. It is used to scale the toy experiment to a 397B-like
    expert count without executing hundreds of expert MLPs.
    """
    if len(loads) < 1 or devices < 1:
        raise ValueError("loads and devices must be nonempty")
    per_device = [0] * devices
    placement = {}
    order = sorted(range(len(loads)), key=lambda expert: (-int(loads[expert]), expert))
    for expert in order:
        device = min(range(devices), key=lambda d: (per_device[d], d))
        placement[expert] = (device,)
        per_device[device] += int(loads[expert])
    moves = 0
    for expert in order[:replicas]:
        if replicas <= 0 or len(placement[expert]) >= devices:
            continue
        device = min(range(devices), key=lambda d: (per_device[d], d in placement[expert], d))
        if device in placement[expert]:
            continue
        share = int(loads[expert]) // (len(placement[expert]) + 1)
        placement[expert] = tuple(sorted(placement[expert] + (device,)))
        per_device[placement[expert][0]] -= share
        per_device[device] += share
        moves += 1
    return placement, per_device, moves


@torch.inference_mode()
def run_scaled_case(seed=2026, tokens=4096, hidden=64, experts=512, top_k=10,
                    devices=8, replicas=0, device="cpu"):
    """Route synthetic tokens at 397B-like dimensions; no expert MLP is executed."""
    torch.manual_seed(seed)
    router = TopKRouter(hidden, experts, top_k, device=device)
    with torch.no_grad():
        router.gate.bias.zero_()
        router.gate.bias[:experts // devices] = 3.0
    x = torch.randn(tokens, hidden, device=device)
    indices, _ = router(x)
    token_devices = (torch.arange(tokens, device=device) % devices).tolist()
    loads = torch.bincount(indices.flatten(), minlength=experts).tolist()
    base = block_placement(experts, devices)
    base_row = simulate(indices, token_devices, base, devices, hidden)
    plan, approximate, replicated = rebalance(loads, devices, replicas)
    plan_row = simulate(indices, token_devices, plan, devices, hidden)
    moved = sum(1 for expert in range(experts) if plan[expert][0] != base[expert][0])
    return dict(
        seed=seed, tokens=tokens, hidden=hidden, experts=experts, top_k=top_k,
        devices=devices, replicas=replicas,
        expert_loads=loads,
        base=base_row, eplb=plan_row,
        approximate_device_loads=approximate, moved_experts=moved, replicated=replicated,
        imbalance_reduction=base_row["imbalance"] / plan_row["imbalance"],
        base_placement={str(k): list(v) for k, v in base.items()},
        eplb_placement={str(k): list(v) for k, v in plan.items()},
    )


if __name__ == "__main__":
    raise SystemExit(main())
