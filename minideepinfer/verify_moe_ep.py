"""Small real-device MoE expert-parallel smoke using host-staged dispatch."""

import argparse
import os
from multiprocessing.connection import wait
import json
import multiprocessing
from pathlib import Path
import time

import torch

from .moe_eplb import MoEBlock, block_placement, dispatch_plan
from .moe_evidence import evidence, fingerprint


def expert_worker(rank, device, hidden, intermediate, state_dicts, pipe, fault):
    from .moe_eplb import Expert
    bank = {}
    phase = 'load'
    def send(event, **data):
        pipe.send(dict(event=event, rank=rank, pid=os.getpid(), phase=phase, batch=0, **data))
    try:
        if fault == 'load':
            raise ValueError('injected load failure')
        for expert, state in state_dicts.items():
            module = Expert(hidden, intermediate, device=device, dtype=torch.float32).eval()
            module.load_state_dict(state)
            bank[expert] = module
        if device.startswith('npu'):
            torch.npu.synchronize(device)
        send('ready', replicas=len(bank), weight_bytes=sum(p.numel()*p.element_size()
                                                           for m in bank.values() for p in m.parameters()))
        phase = 'run'
        while True:
            command = pipe.recv()
            if command['cmd'] == 'stop':
                phase = 'stop'
                send('stopped')
                break
            if fault == 'exit':
                return
            if fault == 'timeout':
                time.sleep(120)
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
            if fault == 'wrong_batch':
                pipe.send(dict(event='result', rank=rank, pid=os.getpid(), batch=1, results=results))
                continue
            send('result', results=results)
            if fault == 'duplicate':
                send('result', results=results)
    except Exception as error:
        send('worker_failed', error=f'{type(error).__name__}: {error}')
        raise SystemExit(1) from error
    finally:
        bank.clear()
        pipe.close()


def collect(pipes, processes, event, deadline):
    received = {}
    while len(received) < len(processes):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f'{event} missing ranks {sorted(set(range(len(processes))) - received.keys())}')
        watching = [i for i in range(len(processes)) if event != 'stopped' or i not in received]
        ready = wait([pipes[i] for i in watching] + [processes[i].sentinel for i in watching], timeout=left)
        for rank, (pipe, proc) in enumerate(zip(pipes, processes)):
            if rank in received and event == 'stopped':
                continue
            if pipe not in ready and proc.sentinel not in ready:
                continue
            try:
                if not pipe.poll():
                    raise RuntimeError(f'rank {rank} exited before {event}')
                msg = pipe.recv()
            except (EOFError, BrokenPipeError) as exc:
                raise RuntimeError(f'rank {rank} exited before {event}') from exc
            if msg['event'] == 'worker_failed':
                raise RuntimeError(str(msg))
            if (rank in received or msg['event'] != event or msg['rank'] != rank
                    or msg['pid'] != proc.pid or msg['batch'] != 0):
                raise ValueError(f'duplicate or mismatched {event} from rank {rank}')
            received[rank] = msg
    return received


def shutdown(processes, pipes, graceful):
    forced = []
    error = None
    try:
        for proc, pipe in zip(processes, pipes):
            if proc.is_alive():
                try:
                    pipe.send(dict(cmd='stop'))
                except OSError:
                    pass
        if graceful:
            collect(pipes, processes, 'stopped', time.monotonic()+5)
    except Exception as exc:
        error = str(exc)
    finally:
        for action, seconds in ((None, 10 if graceful and not error else 1), ('terminate', 2), ('kill', 2)):
            deadline = time.monotonic()+seconds
            for proc in processes:
                if action and proc.is_alive():
                    forced.append([proc.pid, action])
                    getattr(proc, action)()
                proc.join(max(0, deadline-time.monotonic()))
        for pipe in pipes:
            pipe.close()
    return forced, error


@torch.no_grad()
def run_case(seed, devices, placement, hotspot=False, input_seed=None,
             experts=None, top_k=2, hidden=16, intermediate=32, *, fault=None, timeout=60,
             capture=None):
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
              for expert in placement}
    context = multiprocessing.get_context('spawn')
    pipes, processes = [], []
    grouped = {rank: [] for rank in range(len(devices))}
    for row in assignments:
        grouped[row['target_device']].append(dict(
            token=row['token'], position=row['position'], expert=row['expert'],
            x=x[row['token']].tolist()))
    began = time.monotonic()
    failure = started = host_end = diagnostic = output_max_abs = None
    output_allclose = False
    workers = {}
    try:
        for rank, device in enumerate(devices):
            if fault == 'partial_start' and rank == 1:
                raise RuntimeError('injected partial_start')
            parent, child = context.Pipe()
            pipes.append(parent)
            try:
                local = {e: states[e] for e, ranks in placement.items() if rank in ranks}
                proc = context.Process(target=expert_worker, args=(rank, device, hidden, intermediate,
                                       local, child, fault if rank == 0 else None), daemon=True)
                proc.start()
                processes.append(proc)
            finally:
                child.close()
        workers = collect(pipes, processes, 'ready', began+60)
        started = time.monotonic()
        for rank, rows in grouped.items():
            pipes[rank].send(dict(cmd='run', rows=rows))
        replies = collect(pipes, processes, 'result', started+timeout)
        host_end = time.monotonic()
        if fault == 'combine':
            raise RuntimeError('injected combine')
        actual = torch.zeros_like(x)
        for rank, msg in replies.items():
            expected = {(r['token'], r['position']) for r in grouped[rank]}
            for row in msg['results']:
                key = row['token'], row['position']
                if key not in expected or len(row['output']) != hidden:
                    raise ValueError('invalid or duplicate token result')
                expected.remove(key)
                actual[key[0]] += torch.tensor(row['output']) * weights[key]
            if expected:
                raise ValueError('missing token results')
        if fault == 'reference':
            raise RuntimeError('injected reference')
        reference = moe.reference_forward(x, indices, weights)
        output_max_abs = float((actual - reference).abs().max().detach())
        output_allclose = bool(torch.allclose(actual, reference, atol=2e-4, rtol=2e-4))
        if capture is not None:
            capture.copy_(actual)
        diagnostic = (time.monotonic()-started)*1000
    except Exception as error:
        failure = f'{type(error).__name__}: {error}'
    finally:
        forced, cleanup_error = shutdown(processes, pipes, failure is None)
    failure = failure or cleanup_error
    clean = not forced and not cleanup_error and all(p.exitcode == 0 for p in processes)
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
                replica_count=sum(r['replicas'] for r in workers.values()),
                weight_bytes=sum(r['weight_bytes'] for r in workers.values()),
                input_seed=seed if input_seed is None else input_seed, weights_sha256=fingerprint(moe.experts),
                workers=workers, pids=[p.pid for p in processes], alive_final=[p.is_alive() for p in processes],
                forced=forced, cleanup_error=cleanup_error, pipes_closed=all(p.closed for p in pipes),
                normal_cleanup=clean and failure is None, execution_passed=clean and failure is None and output_allclose,
                host_orchestrated_elapsed_ms=(host_end-started)*1000 if host_end else None,
                diagnostic_elapsed_including_reference_ms=diagnostic, performance_claim=False,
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
                  cases=rows, execution_passed=all(row['execution_passed'] for row in rows), quality_passed=None)
    report.update(evidence(devices, 'verify_moe_ep.py'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('topology', 'execution_passed', 'cases')}, ensure_ascii=False))
    return 0 if report['execution_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
