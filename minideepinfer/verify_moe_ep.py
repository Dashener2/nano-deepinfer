"""Small real-device MoE expert-parallel smoke using host-staged dispatch."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import time

import torch

from .moe_eplb import MoEBlock, block_placement, dispatch_plan


def expert_worker(device, hidden, intermediate, experts, state_dicts, inbox, output):
    from .moe_eplb import Expert
    bank = {}
    for expert, state in state_dicts.items():
        module = Expert(hidden, intermediate, device=device, dtype=torch.float32).eval()
        module.load_state_dict({key: value.to(device) for key, value in state.items()})
        bank[int(expert)] = module
    try:
        while True:
            command = inbox.get()
            if command['cmd'] == 'stop':
                break
            if command['cmd'] != 'run':
                raise ValueError(f"unknown worker command {command['cmd']}")
            rows = command['rows']
            grouped = {}
            for index, row in enumerate(rows):
                grouped.setdefault(row['expert'], []).append((index, row))
            results = []
            with torch.inference_mode():
                for expert, group in grouped.items():
                    values = torch.tensor([row['x'] for _, row in group], device=device,
                                          dtype=torch.float32)
                    outputs = bank[expert](values).cpu()
                    for (index, row), value in zip(group, outputs):
                        results.append(dict(index=index, token=row['token'],
                                            position=row['position'], output=value.tolist()))
            output.put(dict(event='result', results=results))
    except BaseException as error:
        output.put(dict(event='worker_failed', error=f'{type(error).__name__}: {error}'))
    finally:
        bank.clear()


def run_case(seed, devices, placement, hotspot=False, input_seed=None,
             experts=None, top_k=2, hidden=16, intermediate=32):
    torch.manual_seed(seed)
    experts = experts or len(placement)
    tokens = 32
    moe = MoEBlock(hidden, intermediate, experts, top_k, device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        moe.router.gate.bias.zero_()
        if hotspot:
            moe.router.gate.bias[:2] = 4.0
    torch.manual_seed(seed if input_seed is None else input_seed)
    x = torch.randn(tokens, hidden)
    indices, weights = moe.route(x)
    source_devices = [index % len(devices) for index in range(tokens)]
    assignments = dispatch_plan(indices, source_devices, placement, len(devices))
    states = {expert: {key: value.detach().cpu().clone()
                       for key, value in moe.experts[expert].state_dict().items()}
              for expert in placement for _ in [0]}
    context = multiprocessing.get_context('spawn')
    inboxes = [context.Queue() for _ in devices]
    output = context.Queue()
    processes = [context.Process(target=expert_worker,
                                 args=(device, hidden, intermediate, experts,
                                       {expert: states[expert] for expert, targets in placement.items()
                                        if rank in targets}, inboxes[rank], output), daemon=True)
                 for rank, device in enumerate(devices)]
    for process in processes:
        process.start()
    grouped = {rank: [] for rank in range(len(devices))}
    for row in assignments:
        grouped[row['target_device']].append(dict(
            token=row['token'], position=row['position'], expert=row['expert'],
            x=x[row['token']].tolist()))
    started = time.perf_counter_ns()
    results = []
    failure = None
    try:
        for rank, rows in grouped.items():
            if rows:
                inboxes[rank].put(dict(cmd='run', rows=rows))
        for rank, rows in grouped.items():
            if rows:
                message = output.get(timeout=60)
                if message.get('event') != 'result':
                    raise RuntimeError(message.get('error', 'expert worker failed'))
                results.extend(message['results'])
    except BaseException as error:
        failure = f'{type(error).__name__}: {error}'
    host_end = time.perf_counter_ns()
    if failure is None:
        actual = torch.zeros_like(x)
        for row in results:
            actual[row['token']] += torch.tensor(row['output']) * weights[row['token'], row['position']]
        reference = moe.reference_forward(x, indices, weights)
        output_max_abs = float((actual - reference).abs().max().detach())
        output_allclose = bool(torch.allclose(actual, reference, atol=2e-4, rtol=2e-4))
    else:
        output_max_abs = None
        output_allclose = False
    for inbox in inboxes:
        inbox.put(dict(cmd='stop'))
    for process in processes:
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    return dict(seed=seed, devices=list(devices), placement={str(k): list(v) for k, v in placement.items()},
                hotspot=hotspot, tokens=tokens, experts=experts, top_k=top_k,
                dispatch_count=len(assignments), remote_calls=sum(row['remote'] for row in assignments),
                estimated_remote_transport_bytes=sum(row['remote'] for row in assignments) * hidden * 4 * 2,
                rank_calls=[sum(row['target_device'] == rank for row in assignments)
                            for rank in range(len(devices))],
                dispatch_matrix=[[sum(row['source_device'] == source and row['target_device'] == target
                                      for row in assignments)
                                  for target in range(len(devices))]
                                 for source in range(len(devices))],
                output_max_abs=output_max_abs, output_allclose=output_allclose,
                worker_error=failure, allclose_tolerance=dict(atol=2e-4, rtol=2e-4),
                host_orchestrated_elapsed_ms=(host_end - started) / 1e6,
                diagnostic_elapsed_including_reference_ms=elapsed_ms, performance_claim=False,
                workers_stopped=all(not p.is_alive() for p in processes),
                worker_exitcodes=[p.exitcode for p in processes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', default='npu:0,npu:1')
    parser.add_argument('--experts', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    devices = tuple(args.devices.split(','))
    rank_count = len(devices)
    if args.experts % rank_count:
        parser.error('--experts must divide evenly across devices')
    placements = [
        ('normal', block_placement(args.experts, rank_count), False),
        ('rotated', {expert: ((expert + 1) % rank_count,) for expert in range(args.experts)}, False),
        ('empty-rank', {expert: (0,) for expert in range(args.experts)}, False),
        ('replicated', {expert: tuple(range(rank_count)) if expert < 2
                        else (expert % rank_count,) for expert in range(args.experts)}, True),
    ]
    rows = []
    for name, placement, hotspot in placements:
        row = run_case(2026, devices, placement, hotspot, experts=args.experts)
        row['case'] = name
        rows.append(row)
    report = dict(topology=f'{len(devices)}-device expert parallel toy MoE', experts=args.experts, devices=list(devices),
                  dtype='float32', transport='host-staged CPU queues', tp=1,
                  python=platform.python_version(), torch=torch.__version__, cases=rows,
                  execution_passed=all(row['output_allclose'] and row['workers_stopped']
                                       and all(code == 0 for code in row['worker_exitcodes']) for row in rows),
                  quality_passed=None, source_sha256={
                      'minideepinfer/verify_moe_ep.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'minideepinfer/moe_eplb.py': hashlib.sha256((Path(__file__).parent/'moe_eplb.py').read_bytes()).hexdigest()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('topology', 'execution_passed', 'cases')}, ensure_ascii=False))
    return 0 if report['execution_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
