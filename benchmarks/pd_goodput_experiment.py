"""Run open-loop production-trace PD/colocated Goodput experiments with resume."""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, os, platform, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/new_job/pd_goodput_benchmark'
FILES = ['benchmarks/pd_goodput_dataset.py', 'benchmarks/pd_goodput_metrics.py',
         'benchmarks/pd_goodput_experiment.py', 'minideepinfer/pd_direct.py',
         'minideepinfer/pd_transport.py', 'minideepinfer/pd_goodput_colocated.py',
         'minideepinfer/batch_engine.py', 'minideepinfer/model_runner.py',
         'minideepinfer/models/qwen3_5.py']
TOPO_NP = {'1P3D': 1, '2P2D': 2, '3P1D': 3}
DEVICES = ['npu:0', 'npu:1', 'npu:2', 'npu:3']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    return {f: sha256(ROOT / f) for f in FILES}


def load_workload(kind, window, limit=None):
    fname = f'synthetic-{window}.json.gz' if kind == 'synthetic' else f'{kind}-{window}.json.gz'
    path = DOC / 'workloads' / fname
    manifest = json.loads((DOC / 'workloads/manifest.json').read_text())
    meta = manifest['files'][path.name]
    if sha256(path) != meta['file_sha256']:
        raise ValueError(f'workload file hash mismatch: {path}')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        data = json.load(f)
    canonical = {k: v for k, v in data.items() if k != 'workload_content_sha256'}
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(raw).hexdigest() != data['workload_content_sha256']:
        raise ValueError('workload content hash mismatch')
    work = []
    for r in data['requests'][:limit] if limit else data['requests']:
        work.append(dict(name=r['name'], prompt_ids=tuple(r['prompt_ids']),
                         max_new_tokens=r['max_new_tokens'], eos_token_id=None,
                         arrival_ms=r['arrival_ms'], context_tokens=r['context_tokens'],
                         generated_tokens=r['generated_tokens']))
    result = dict(kind=kind, window=window, requests=work, data=data, meta=meta,
                  content_sha=data['workload_content_sha256'],
                  file_sha=meta['file_sha256'], source_sha=data.get('source_sha256'))
    return result


def base_offered_rps(work):
    arr = sorted(w['arrival_ms'] for w in work)
    span = (arr[-1] - arr[0]) / 1000.0 if len(arr) > 1 else 0.0
    return ((len(arr) - 1) / span if span > 0 else None), span


def time_scale_for_rate(work, target_rps):
    base, span = base_offered_rps(work)
    if not base or base <= 0:
        raise ValueError(f'cannot scale workload with no arrival span: {len(work)}')
    return base / target_rps


def compact_metrics(m):
    out = {k: v for k, v in m.items() if k != 'per_request'}
    return out


def token_digest(tokens):
    return hashlib.sha256(' '.join(map(str,tokens)).encode()).hexdigest()[:16]


def trial_result(res, topology, workload, time_scale, target_rps, phase, repeat,
                 session_meta, config):
    from benchmarks.pd_goodput_metrics import compute_request_metrics
    num_npus = 4
    metrics = compute_request_metrics(res, num_npus)
    # strip giant tokens from summary later; raw retains all
    return dict(schema_version=1, phase=phase, topology=topology, kind=workload['kind'],
        window=workload['window'], requests_count=len(workload['requests']),
        workload_content_sha256=workload['content_sha'], workload_file_sha256=workload['file_sha'],
        source_sha256=workload['source_sha'], target_offered_rps=target_rps,
        time_scale=time_scale, repeat=repeat, backend=res.get('backend'),
        fmt=res.get('fmt'), validate=res.get('validate'), num_npus=num_npus,
        devices=list(DEVICES), results=res, metrics=metrics,
        session_meta=session_meta, config=config,
        wall_started=time.time(), source_code_sha256=session_meta.get('source_code_sha256'))


def save_trial(out_dir, phase, topology, kind, window, load_label, repeat, trial):
    d = out_dir / 'raw' / phase / topology / f'{kind}-{window}'
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{load_label}-rep{repeat}.json.gz'
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=4) as f:
        json.dump(trial, f, ensure_ascii=False, separators=(',', ':'))
    tmp.replace(path)
    m = trial['metrics']
    rec = dict(path=str(path.relative_to(out_dir)), file_sha256=sha256(path),
               topology=topology, phase=phase, kind=kind, window=window,
               load_label=load_label, repeat=repeat, requests_count=trial['requests_count'],
               target_offered_rps=trial['target_offered_rps'], time_scale=trial['time_scale'],
               workload_content_sha256=trial['workload_content_sha256'],
               backend=trial['backend'], metrics={k: v for k, v in m.items() if k != 'per_request'},
               token_digests={rid: token_digest(c['tokens']) for rid, c in m['per_request'].items()},
               output_lengths_ok=all(c['finish'] == 'length' and c['output_tokens'] == c['expected_output_tokens']
                                     for c in m['per_request'].values()))
    with (out_dir / 'summaries.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return path


def existing_trial(out_dir, phase, topology, kind, window, load_label, repeat):
    path = out_dir / 'raw' / phase / topology / f'{kind}-{window}' / f'{load_label}-rep{repeat}.json.gz'
    if not path.exists():
        return None
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


class TopologyRunner:
    def __init__(self, topology, model='/model', capacity=8192, budget=256,
                 prefill_batch=8, prefill_batch_wait=0.002, max_num_seqs=4, timeout=7200):
        self.topology = topology; self.model = model
        import os as _os
        _os.environ['QWEN35_GDN_CHUNKED'] = '1'
        _os.environ['QWEN35_GDN_BATCHED'] = '1'
        self.config = dict(capacity=capacity, budget=budget, max_num_seqs=max_num_seqs,
                           prefill_batch=prefill_batch, prefill_batch_wait=prefill_batch_wait,
                           timeout=timeout, devices=list(DEVICES), fmt='fp32',
                           backend=('colocated_batch_engine' if topology == '4colocated' else 'hccl_p2p'),
                           executor_switches=['QWEN35_GDN_CHUNKED=1', 'QWEN35_GDN_BATCHED=1'])
        self.session_meta = dict(topology=topology, devices=list(DEVICES), config=self.config,
                                 source_code_sha256=source_hashes(),
                                 revision=os.getenv('PD_REV'),
                                 python=platform.python_version(), torch=torch.__version__)
        if topology == '4colocated':
            from minideepinfer.pd_goodput_colocated import ColocatedCluster
            self.obj = ColocatedCluster(model, DEVICES, capacity=capacity, budget=budget,
                                        max_num_seqs=max_num_seqs, timeout=timeout)
        else:
            if topology not in TOPO_NP:
                raise ValueError(topology)
            from minideepinfer.pd_direct import PDSession
            self.obj = PDSession(model, DEVICES, np=TOPO_NP[topology], capacity=capacity,
                                 budget=budget, timeout=timeout, prefill_batch=prefill_batch,
                                 prefill_batch_wait=prefill_batch_wait)

    def run(self, work, time_scale, idle_skip=True):
        if self.topology == '4colocated':
            return self.obj.run(work, fmt='fp32', time_scale=time_scale, idle_skip=idle_skip)
        return self.obj.run(work, fmt='fp32', backend='hccl_p2p', validate=False,
                            time_scale=time_scale, idle_skip=idle_skip)

    def close(self):
        self.obj.close()
        if self.topology == '4colocated':
            return [p.exitcode for p in self.obj.ps]
        return [p.exitcode for p in self.obj.ps]


def run_batch_plan(out_dir, topologies, plan, model='/model', force=False, stop_after=None,
                   repeat=0, phase='stage', session=None):
    """plan: list of dicts kind, window, load_label, target_rps, limit."""
    out_dir = Path(out_dir)
    for topology in topologies:
        runner = session or TopologyRunner(topology, model=model)
        try:
            for item in plan:
                kind, window = item['kind'], item['window']
                w = load_workload(kind, window, item.get('limit'))
                target = item['target_rps']; label = item['load_label']
                scale = time_scale_for_rate(w['requests'], target)
                if not force and existing_trial(out_dir, phase, topology, kind, window, label, repeat):
                    print('skip', phase, topology, kind, window, label, flush=True); continue
                t0 = time.time()
                res = runner.run(w['requests'], scale, idle_skip=True)
                trial = trial_result(res, topology, w, scale, target, phase, repeat,
                                     runner.session_meta, runner.config)
                path = save_trial(out_dir, phase, topology, kind, window, label, repeat, trial)
                m = trial['metrics']; s = m['slo']['standard']
                print(f'done {phase} {topology} {kind} {window} {label} scale={scale:.2f} '
                      f'wall={time.time()-t0:.1f}s offered={m["offered_load_rps"]:.3f} '
                      f'att={s["slo_attainment"]:.3f} goodput={s["goodput_rps"]:.4f} '
                      f'chip={s["per_chip_goodput_rps"]:.4f} path={path}', flush=True)
        finally:
            if session is None:
                exits = runner.close()
                print('closed', topology, 'exits', exits, flush=True)


def load_plan(name='load_plan.json'):
    d = json.loads((DOC / name).read_text())
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'scan', 'stage1', 'stage2', 'stage3', 'synthetic'], required=True)
    ap.add_argument('--out-dir', type=Path, default=Path('/tmp/pd-goodput'))
    ap.add_argument('--topologies', default='1P3D,2P2D,3P1D,4colocated')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--repeat', type=int, default=0)
    ap.add_argument('--model', default='/model')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--plan', type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    topologies = [x for x in a.topologies.split(',') if x]
    if a.plan:
        plan_doc = json.loads(a.plan.read_text())
    elif (DOC / 'load_plan.json').exists():
        plan_doc = load_plan()
    else:
        raise SystemExit('need load_plan.json or --plan')
    if a.mode == 'smoke':
        plan = plan_doc.get('smoke_plan') or [dict(kind='mixed', window='w0', load_label='smoke',
            target_rps=plan_doc.get('reference_capacity_rps', 1.0), limit=a.limit or 32)]
        if a.limit: plan = [dict(x, limit=a.limit) for x in plan]
    elif a.mode == 'scan':
        # scan list carries explicit target_rps / label; the plan file can override.
        plan = plan_doc.get('scan_plan') or plan_doc['stage1_plan']
        if a.limit:
            plan = [dict(x, limit=a.limit) for x in plan]
    elif a.mode in ('stage1', 'stage2', 'stage3', 'synthetic'):
        plan = plan_doc.get(a.mode + '_plan')
        if not plan:
            raise SystemExit(f'no {a.mode}_plan in load plan')
        if a.limit:
            plan = [dict(x, limit=a.limit) for x in plan]
    else:
        raise ValueError(a.mode)
    run_batch_plan(a.out_dir, topologies, plan, model=a.model, force=a.force,
                   repeat=a.repeat, phase=a.mode)


if __name__ == '__main__':
    main()
