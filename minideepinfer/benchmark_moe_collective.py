"""Paired two-rank EP replay: Gloo host staging versus HCCL, four placements."""

import hashlib
import os
from pathlib import Path
from statistics import median, pstdev
import time

import torch
import torch.distributed as dist

from .moe_collective import cli
from .moe_eplb import block_placement, plan_eplb
from .moe_evidence import fingerprint
from .moe_exchange import fixture, Layer


def layouts(hidden):
    base = block_placement(8, 2)
    _, _, calibration, _ = fixture(2027, 128, hidden, 'hot')
    planned, _, _ = plan_eplb(calibration, [i % 2 for i in range(128)], base, 2, hidden, 2, 4)
    simple = {**base, 0: (0, 1), 4: (0, 1)}
    for layout in (simple, planned):
        counts = [sum(rank in v for v in layout.values()) for rank in range(2)]
        if max(counts) > 6 or sum(counts) != 10:
            raise ValueError('replica budget or rank capacity mismatch')
    return dict(base=base, round_robin={e: (e % 2,) for e in base}, simple=simple, eplb=planned)


def durations(marks):
    pairs = [('wait', 'ready', 'start'), ('pack', 'start', 'pack'),
             ('dispatch', 'pack', 'dispatch'), ('expert', 'dispatch', 'compute'),
             ('return', 'compute', 'return'), ('combine', 'return', 'combine'),
             ('layer', 'start', 'combine')]
    result = {key: (marks[end]-marks[start])/1e6 for key, start, end in pairs}
    result['communication'] = result['dispatch'] + result['return']
    return result


def stats(values):
    return dict(median=median(values), std=pstdev(values), minimum=min(values), maximum=max(values))


def profile_once(rank, layer, host):
    import torch_npu.profiler as prof
    trace = Path(os.environ['EP_TRACE'] + f'-{rank}.json')
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as p:
        layer.execute(host)
        layer.execute(None)
    p.export_chrome_trace(str(trace))
    return dict(path=str(trace), sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


@torch.no_grad()
def benchmark(rank, device):
    torch.npu.matmul.allow_hf32 = False
    host = dist.new_group(backend='gloo')
    samples = []
    cases = []
    try:
        for count, hidden in ((128, 32), (512, 64)):
            plans = layouts(hidden)
            sources = [i % 2 for i in range(count)]
            for seed in (4040, 5050, 6060):
                for distribution in ('uniform', 'hot', 'shift'):
                    data = fixture(seed, count, hidden, distribution)
                    model, x, ids, weights = data
                    start = time.perf_counter_ns()
                    oracle = model.reference_forward(x, ids, weights)[rank::2]
                    ref_ms = (time.perf_counter_ns()-start)/1e6
                    case = dict(tokens=count, hidden=hidden, seed=seed, distribution=distribution)
                    cases.append(dict(**case, reference_ms=ref_ms, weights=fingerprint(model.experts),
                                      route_sha256=hashlib.sha256(ids.numpy().tobytes()+weights.numpy().tobytes()).hexdigest(),
                                      expert_loads=torch.bincount(ids.flatten(), minlength=8).tolist(), layouts=plans))
                    layers = {key: Layer(rank, device, data, plan, sources) for key, plan in plans.items()}
                    jobs = [(key, backend) for key in plans for backend in ('host', 'hccl')]
                    for repeat in range(-2, 6):
                        for key, backend in (reversed(jobs) if repeat % 2 else jobs):
                            layer = layers[key]
                            torch.npu.synchronize(device)
                            torch.npu.reset_peak_memory_stats(device)
                            baseline = torch.npu.memory_allocated(device)
                            output, marks = layer.execute(host if backend == 'host' else None)
                            scratch = torch.npu.max_memory_allocated(device)-baseline
                            torch.testing.assert_close(output, oracle, atol=2e-4, rtol=2e-4)
                            if repeat < 0:
                                continue
                            # Count each directed message once on its sender, including reply metadata.
                            sent = sum(layer.sends)+sum(layer.receives)
                            remote = layer.sends[1-rank]+layer.receives[1-rank]
                            samples.append(dict(**case, layout=key, backend=backend, repeat=repeat,
                                                ms=durations(marks), start_ns=marks['start'], end_ns=marks['combine'],
                                                calls=sum(layer.receives), sends=layer.sends, receives=layer.receives,
                                                weight_bytes=layer.weight_bytes,
                                                extra_weight_bytes=layer.weight_bytes-layers['base'].weight_bytes,
                                                scratch_peak_bytes=scratch, payload_bytes=sent*hidden*4,
                                                metadata_bytes=sent*20, remote_bytes=remote*(hidden+5)*4,
                                                padding_bytes=0, max_abs=float((output-oracle).abs().max())))
        profiler = profile_once(rank, layers['eplb'], host) if os.getenv('EP_TRACE') else None
    finally:
        dist.destroy_process_group(host)
    return dict(samples=samples, cases=cases, profiler=profiler)


def summarize(report, devices):
    ranks = report['ranks']
    groups = {}
    for a, b in zip(*(rank['samples'] for rank in ranks), strict=True):
        keys = ('tokens', 'hidden', 'distribution', 'layout', 'backend')
        if (any(a[k] != b[k] for k in (*keys, 'seed', 'repeat'))
                or a['sends'][1] != b['receives'][0] or b['sends'][0] != a['receives'][1]):
            raise ValueError('unpaired rank samples')
        key = tuple(a[k] for k in keys)
        values = groups.setdefault(key, [])
        slow = max((a, b), key=lambda r:r['ms']['layer'])
        values.append(dict(**slow['ms'], wall=(max(a['end_ns'], b['end_ns'])-min(a['start_ns'], b['start_ns']))/1e6,
                           extra_weight_bytes=a['extra_weight_bytes']+b['extra_weight_bytes'],
                           scratch_peak_bytes=max(a['scratch_peak_bytes'], b['scratch_peak_bytes']),
                           max_calls=max(a['calls'], b['calls'])))
    report.update(summary=[dict(zip(keys, key), n=len(rows), slow_rank={
        field:stats([row[field] for row in rows]) for field in rows[0]}) for key, rows in groups.items()],
        calibration_seed=2027, weight_seed=2026, warmups=2, repeats=6, max_replicas_per_rank=6,
        backends=['NPU to CPU, Gloo all_to_all_single, CPU to NPU', 'NPU HCCL all_to_all_single'],
        timing='synchronized wall ms, precomputed routing, pack through combine; wait is pre-layer barrier',
        performance_claim=False, dtype='float32', matmul_hf32=False, top_k=2, atol=2e-4, rtol=2e-4)


if __name__ == '__main__':
    cli(benchmark, 'benchmark_moe_collective.py', 'moe_exchange.py', finalize=summarize)
