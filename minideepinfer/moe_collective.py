"""Single-host, two-rank EP benchmark harness. Run via python -m."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .moe_evidence import evidence


def exchange(tensor, sends, receives, group):
    output = tensor.new_empty((sum(receives), *tensor.shape[1:]))
    dist.all_to_all_single(output, tensor.contiguous(), output_split_sizes=receives,
                           input_split_sizes=sends, group=group)
    return output


def exchange_rows(meta, values, sends, receives, group):
    """Protocol 1. Carry four exact float32 fields as opaque row suffixes."""
    if meta.dtype != torch.float32 or meta.shape != (len(values), 4):
        raise ValueError('invalid EP metadata layout')
    if values.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError('unsupported EP payload')
    width = values.shape[1]
    joined = torch.cat((values, meta.contiguous().view(values.dtype)), dim=1)
    rows = exchange(joined, sends, receives, group)
    return rows[:, width:].contiguous().view(torch.float32), rows[:, :width].contiguous()


def probe(rank, device, group):
    rows = []
    for counts in ([[1, 3], [2, 1]], [[0, 0], [2, 1]], [[1, 0], [3, 0]]):
        sends = counts[rank]
        receives = [row[rank] for row in counts]
        values = torch.arange(sum(sends), dtype=torch.float32, device=device) + rank * 100
        received = exchange(values, sends, receives, group)
        expected = [100*s + sum(counts[s][:rank]) + i for s in range(2) for i in range(receives[s])]
        actual = received.cpu().tolist()
        if actual != expected:
            raise ValueError(f'{actual} != {expected}')
        rows.append(dict(sends=sends, receives=receives, actual=actual, expected=expected))
    return rows


def worker(rank, devices, directory, mode, experiment):
    import torch_npu  # Registers the HCCL backend.
    device = devices[rank]
    torch.npu.set_device(device)
    root = Path(directory)
    start = time.monotonic()
    result = dict(pid=os.getpid(), rank=rank, device=device, group_destroyed=False)
    try:
        dist.init_process_group('hccl', init_method=(root/'store').as_uri(), world_size=2,
                                rank=rank, timeout=timedelta(seconds=30))
        dist.barrier()
        result['init_ms'] = (time.monotonic()-start)*1000
        (root/f'ready-{rank}').touch()
        if mode == 'stall' and rank == 1:
            time.sleep(60)
        if experiment is None:
            result['cases'] = probe(rank, device, dist.group.WORLD)
        else:
            result.update(experiment(rank, device))
    finally:
        start = time.monotonic()
        if dist.is_initialized():
            dist.destroy_process_group()
            result['group_destroyed'] = True
        result['cleanup_ms'] = (time.monotonic()-start)*1000
        (root/f'{rank}.json').write_text(json.dumps(result))


def launch(devices, mode='probe', experiment=None, timeout=180):
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError('two distinct NPU devices required')
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        job = mp.spawn(worker, args=(devices, directory, mode, experiment), nprocs=2, join=False)
        deadline = time.monotonic()+timeout
        timeout_at = None
        try:
            while not job.join(timeout=.1):
                if mode == 'stall' and timeout_at is None and all((root/f'ready-{r}').exists() for r in range(2)):
                    timeout_at = time.monotonic()+2
                if timeout_at and time.monotonic() >= timeout_at:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('EP group deadline exceeded')
        finally:
            for p in job.processes:
                if p.is_alive():
                    p.terminate()
            for p in job.processes:
                p.join(3)
                if p.is_alive():
                    p.kill()
                    p.join(3)
        codes = [p.exitcode for p in job.processes]
        if mode == 'stall':
            if not timeout_at or any(code in (None, 0) for code in codes):
                raise AssertionError('watchdog did not reap stalled ranks')
            return dict(timeout_detected=True, deadline_seconds=2, exitcodes=codes,
                        execution_passed=False, resource_confidence='unknown')
        rows = [json.loads((root/f'{r}.json').read_text()) for r in range(2)]
        if codes != [0, 0] or not all(r['group_destroyed'] for r in rows):
            raise RuntimeError('unclean process group exit')
        return dict(ranks=rows, exitcodes=codes, execution_passed=True)


def cli(experiment=None, *sources, finalize=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', default='npu:0,npu:1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    devices = args.devices.split(',')
    report = launch(devices, experiment=experiment)
    if experiment is None:
        report['watchdog'] = launch(devices, 'stall')
    if finalize:
        finalize(report, devices)
    report.update(evidence(devices, 'moe_collective.py', *sources), backend='hccl', tp=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(args.output, report['execution_passed'], report['exitcodes'])


if __name__ == '__main__':
    cli()
