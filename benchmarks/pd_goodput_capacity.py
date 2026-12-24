"""Single-stage Prefill/Decode capacity measurement for PD Goodput modeling."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
FILES = ['benchmarks/pd_goodput_capacity.py', 'benchmarks/pd_goodput_dataset.py',
         'benchmarks/pd_goodput_metrics.py', 'minideepinfer/models/qwen3_5.py',
         'minideepinfer/batch_engine.py', 'minideepinfer/model_runner.py',
         'minideepinfer/pd_direct.py', 'minideepinfer/pd_transport.py']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pct(v, p):
    v = sorted(v)
    if not v: return None
    if len(v) == 1: return v[0]
    pos = (len(v)-1)*p/100; lo=int(pos); hi=min(lo+1,len(v)-1)
    return v[lo]+(pos-lo)*(v[hi]-v[lo])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/model'); ap.add_argument('--device', default='npu:0')
    ap.add_argument('--capacity', type=int, default=8192)
    ap.add_argument('--budget', type=int, default=256)
    ap.add_argument('--output', type=Path, default=Path('/tmp/pd-goodput/capacity.json'))
    ap.add_argument('--contexts', default='64,256,1024,2048,4096')
    ap.add_argument('--batches', default='1,2,4')
    ap.add_argument('--decode-tokens', type=int, default=8)
    a = ap.parse_args()
    os.environ['QWEN35_GDN_CHUNKED'] = '1'; os.environ['QWEN35_GDN_BATCHED'] = '1'
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.batch_engine import BatchEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    base = tok.encode('A production trace request is replayed with synthetic token ids. ' * 1000,
                      add_special_tokens=False)
    device = a.device
    torch.set_num_threads(1)
    # Build one resident base model; each trial creates a fresh ModelRunner cache wrapper.
    runner0 = ModelRunner.from_pretrained(a.model, device, torch.float32, a.capacity)
    contexts = [int(x) for x in a.contexts.split(',')]; batches = [int(x) for x in a.batches.split(',')]
    result = dict(kind='pd_goodput_capacity', model=a.model, device=device, capacity=a.capacity,
                  budget=a.budget, contexts=contexts, batches=batches,
                  executor_switches=['QWEN35_GDN_CHUNKED=1', 'QWEN35_GDN_BATCHED=1'],
                  source_sha256={f: sha(ROOT/f) for f in FILES},
                  revision=os.getenv('PD_REV'), python=platform.python_version(),
                  torch=torch.__version__, prefill=[], decode=[])
    try:
        import torch_npu; result['torch_npu'] = torch_npu.__version__
    except Exception:
        pass

    def new_engine(buf, cap, max_seqs):
        runner = ModelRunner(runner0.model, cap)
        return runner, BatchEngine(runner, cap, max_seqs, buf, True)

    # Prefill stage: output 1 token, first token produced by P.
    for L in contexts:
        prompt = tuple((base * 8)[:L])
        for b in batches:
            if b * L > a.capacity:
                continue
            runner, eng = new_engine(a.budget, a.capacity, b)
            reqs = [eng.submit(prompt, 1) for _ in range(b)]
            t0 = time.perf_counter(); steps = 0; max_batch = 0
            while eng._waiting or eng._running:
                out = eng.step(); steps += 1; max_batch = max(max_batch, len(out))
            torch.npu.synchronize(); wall = time.perf_counter() - t0
            clean = eng.cache.free_count == a.capacity and not runner._prefixes and not runner.cache.linear_states
            result['prefill'].append(dict(context=L, batch=b, wall_s=wall, steps=steps,
                max_batch=max_batch, req_per_s=b/wall if wall > 0 else None,
                prompt_tokens_per_s=b*L/wall if wall > 0 else None, clean=clean,
                output_tokens=[len(r.output_ids) for r in reqs]))
    # Decode stage: P has already generated first token; measure remaining single-token steps.
    for L in contexts:
        prompt = tuple((base * 8)[:L])
        for b in batches:
            if b * (L + a.decode_tokens) > a.capacity:
                continue
            runner, eng = new_engine(a.budget, a.capacity, b)
            reqs = [eng.submit(prompt, a.decode_tokens + 1) for _ in range(b)]
            # Complete prefill until every request has its first token.
            while any(len(r.output_ids) < 1 for r in reqs):
                eng.step()
            step_ms = []
            while any(len(r.output_ids) < a.decode_tokens + 1 for r in reqs):
                t0 = time.perf_counter(); eng.step(); torch.npu.synchronize()
                step_ms.append((time.perf_counter() - t0) * 1000)
            clean = eng.cache.free_count == a.capacity and not runner._prefixes and not runner.cache.linear_states
            mean_ms = sum(step_ms)/len(step_ms) if step_ms else None
            result['decode'].append(dict(context=L, batch=b, remaining_tokens=a.decode_tokens,
                step_ms=step_ms, step_ms_mean=mean_ms, step_ms_p50=pct(step_ms,50),
                step_ms_p95=pct(step_ms,95), req_per_s=(b/(mean_ms/1000) if mean_ms else None),
                output_tokens_per_s=(b/(mean_ms/1000) if mean_ms else None), clean=clean,
                output_tokens=[len(r.output_ids) for r in reqs]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('wrote', a.output, len(result['prefill']), len(result['decode']), flush=True)


if __name__ == '__main__':
    main()
