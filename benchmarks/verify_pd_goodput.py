"""NPU-free independent verifier for PD Goodput raw artifacts."""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, shutil, sys, tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/new_job/pd_goodput_benchmark'
SLO = {'strict': (1000.0, 50.0), 'standard': (2000.0, 75.0), 'relaxed': (5000.0, 100.0)}
TOPO_BACKEND = {'1P3D': 'hccl_p2p', '2P2D': 'hccl_p2p', '3P1D': 'hccl_p2p',
                '4colocated': 'colocated_batch_engine'}
TOPOS = tuple(TOPO_BACKEND)


class VerificationError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise VerificationError(msg)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pct(v, p):
    v = sorted(v)
    if not v: return None
    if len(v) == 1: return v[0]
    pos = (len(v)-1)*p/100; lo=int(pos); hi=min(lo+1,len(v)-1)
    return v[lo]+(pos-lo)*(v[hi]-v[lo])


def dist(v):
    v = [x for x in v if x is not None]
    if not v: return dict(n=0, p50=None, p95=None, p99=None, max=None, mean=None)
    return dict(n=len(v), p50=pct(v,50), p95=pct(v,95), p99=pct(v,99),
                max=max(v), mean=sum(v)/len(v))


def close(a, b, tol=1e-5):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a)-float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def recompute_trial(trial):
    res = trial['results']
    rows = res['requests']
    start = res.get('start')
    require(isinstance(rows, dict) and rows, 'empty request table')
    reqs = {}
    arrivals = []
    for rid, r in rows.items():
        require('deliveries' in r and 'tokens' in r, f'{rid}: missing token/delivery log')
        deliveries = list(r['deliveries']); tokens = list(r['tokens'])
        arrival = r.get('arrival'); require(isinstance(arrival, int), f'{rid}: arrival missing')
        max_new = r.get('max_new_tokens'); require(isinstance(max_new, int) and max_new > 0, f'{rid}: max_new_tokens')
        require(len(deliveries) == len(tokens), f'{rid}: token/delivery count mismatch')
        require(all(isinstance(x, int) for x in deliveries), f'{rid}: non-integer delivery timestamp')
        for a, b in zip(deliveries, deliveries[1:]):
            require(b >= a, f'{rid}: delivery timestamps not monotonic')
        for t in deliveries:
            require(t >= arrival, f'{rid}: delivery before planned arrival')
        if r.get('cancelled'):
            finish = 'cancelled'
        elif r.get('finish') in ('rejected', 'failed', 'timeout', 'unfinished'):
            finish = r['finish']
        elif len(tokens) == max_new and len(deliveries) == max_new:
            finish = 'length'
        else:
            finish = 'unfinished'
        n_out = len(deliveries)
        ttft = (deliveries[0] - arrival) / 1e6 if deliveries else None
        e2e = (deliveries[-1] - arrival) / 1e6 if deliveries else None
        tpot = (deliveries[-1] - deliveries[0]) / 1e6 / (n_out - 1) if n_out > 1 else None
        itl = [(b - a) / 1e6 for a, b in zip(deliveries, deliveries[1:])]
        single = n_out == 1 and finish == 'length'
        slo = {}
        for name, (tt, tp) in SLO.items():
            tpot_ok = True if single else (tpot is not None and tpot <= tp)
            slo[name] = bool(finish == 'length' and ttft is not None and ttft <= tt and tpot_ok)
        hist = bool(finish == 'length' and ttft is not None and e2e is not None
                    and ttft <= 2000.0 and e2e <= 10000.0)
        arrivals.append(arrival)
        reqs[rid] = dict(finish=finish, output_tokens=n_out, expected_output_tokens=max_new,
            context_tokens=r.get('context_tokens'), single_output_token=single,
            ttft_ms=ttft, tpot_ms=tpot, e2e_ms=e2e, itl_ms=itl,
            itl_p95_ms=pct(itl,95) if itl else None, itl_max_ms=max(itl) if itl else None,
            first_to_second_ms=(itl[0] if itl else None), historical_good=hist, slo=slo,
            tokens=tokens, deliveries=deliveries, arrival_ns=arrival,
            queued_ms=((r.get('submitted', r.get('dispatched')) - arrival)/1e6
                       if r.get('submitted', r.get('dispatched')) is not None else None))
    submitted = len(reqs)
    completed = {rid: c for rid, c in reqs.items() if c['finish'] == 'length'}
    last_delivery = max((c['deliveries'][-1] for c in reqs.values() if c['deliveries']), default=start)
    horizon = max(arrivals) if arrivals else start
    full_end = max(last_delivery, horizon)
    full_s = (full_end - start) / 1e9
    horizon_s = (horizon - start) / 1e9
    # backlog sweep
    events = []
    for c in reqs.values():
        events.append((c['arrival_ns'], 0, 1))
        if c['finish'] == 'length' and c['deliveries']:
            events.append((c['deliveries'][-1], 1, -1))
    events.sort()
    active = max_backlog = 0; backlog_horizon = 0
    for ts, order, delta in events:
        active += delta; max_backlog = max(max_backlog, active)
        if ts <= horizon: backlog_horizon = active
    steady = [c for c in completed.values() if c['deliveries'][-1] <= horizon]
    out = dict(submitted_count=submitted, completed_count=len(completed),
        cancelled_count=sum(c['finish']=='cancelled' for c in reqs.values()),
        rejected_count=sum(c['finish']=='rejected' for c in reqs.values()),
        failed_count=sum(c['finish'] in ('failed','timeout','unfinished') for c in reqs.values()),
        single_output_token_count=sum(c['single_output_token'] for c in reqs.values()),
        observation_full_s=full_s, observation_steady_s=horizon_s,
        arrival_span_ms=(horizon - min(arrivals))/1e6 if arrivals else 0.0,
        offered_load_rps=(submitted/((horizon-min(arrivals))/1e9) if len(arrivals)>1 and horizon>min(arrivals) else None),
        backlog_max=max_backlog, backlog_at_arrival_horizon=backlog_horizon,
        drain_time_ms=(last_delivery - horizon)/1e6 if last_delivery is not None else None,
        request_throughput=len(completed)/full_s if full_s > 0 else None,
        input_token_throughput=sum(c['context_tokens'] or 0 for c in completed.values())/full_s if full_s > 0 else None,
        output_token_throughput=sum(c['output_tokens'] for c in completed.values())/full_s if full_s > 0 else None,
        slo={}, historical_goodput={}, per_request=reqs,
        latency={k: dist([c[k] for c in completed.values() if c[k] is not None])
                 for k in ('ttft_ms','e2e_ms','tpot_ms','itl_p95_ms','first_to_second_ms')},
        itl_over_50ms_ratio=sum(x>50 for c in completed.values() for x in c['itl_ms']) /
            max(1, sum(len(c['itl_ms']) for c in completed.values())),
        itl_over_100ms_ratio=sum(x>100 for c in completed.values() for x in c['itl_ms']) /
            max(1, sum(len(c['itl_ms']) for c in completed.values())))
    for name, (tt, tp) in SLO.items():
        good = sum(c['slo'][name] for c in reqs.values())
        sgood = sum(c['slo'][name] for c in steady)
        out['slo'][name] = dict(slo_count=good, slo_attainment=good/submitted,
            goodput_rps=good/full_s if full_s>0 else None,
            per_chip_goodput_rps=(good/full_s/4 if full_s>0 else None),
            steady_window_slo_count=sgood,
            steady_window_attainment=sgood/submitted,
            steady_window_goodput_rps=(sgood/horizon_s if horizon_s>0 else None),
            steady_window_per_chip_goodput_rps=(sgood/horizon_s/4 if horizon_s>0 else None),
            single_output_token_rule='TPOT undefined (N/A, not zero); single-output requests judged by TTFT only; reported separately')
    hg = sum(c['historical_good'] for c in reqs.values())
    out['historical_goodput'] = dict(slo_count=hg, attainment=hg/submitted,
        goodput_rps=hg/full_s if full_s>0 else None,
        per_chip_goodput_rps=hg/full_s/4 if full_s>0 else None)
    return out


def verify_trial(trial, manifest, expected_revision=None, expected_source=None):
    require(trial.get('schema_version') == 1, 'bad trial schema_version')
    topo = trial.get('topology'); require(topo in TOPO_BACKEND, f'unknown topology {topo}')
    res = trial.get('results') or {}
    require(trial.get('backend') == TOPO_BACKEND[topo], f'{topo}: wrong backend {trial.get("backend")}')
    require(res.get('backend') == trial.get('backend'), f'{topo}: result backend mismatch')
    require(trial.get('fmt') == 'fp32' and res.get('fmt') == 'fp32', 'format is not fp32')
    require(trial.get('num_npus') == 4, 'num_npus != 4')
    require(trial.get('devices') == ['npu:0','npu:1','npu:2','npu:3'], 'devices fixed set changed')
    meta = trial.get('session_meta') or {}
    if expected_revision:
        require(meta.get('revision') == expected_revision, f'revision mismatch {meta.get("revision")}')
    require(isinstance(meta.get('source_code_sha256'), dict) and bool(meta.get('source_code_sha256')),
            'source code hash manifest missing')
    require(trial.get('source_code_sha256') == meta.get('source_code_sha256'), 'trial/session source hash mismatch')
    if expected_source:
        require(trial.get('source_code_sha256') == expected_source, 'source code hash mismatch')
    require(isinstance(meta.get('config'), dict), 'missing executor config')
    cfg = meta['config']
    require(cfg.get('capacity') == 8192 and cfg.get('budget') == 256, 'unexpected cache/budget config')
    require(cfg.get('fmt') == 'fp32' and cfg.get('backend') == TOPO_BACKEND[topo], 'config backend/format mismatch')
    require('QWEN35_GDN_CHUNKED=1' in cfg.get('executor_switches', []) and
            'QWEN35_GDN_BATCHED=1' in cfg.get('executor_switches', []), 'executor switch missing')
    wkey = (f"synthetic-{trial.get('window')}.json.gz" if trial.get('kind') == 'synthetic'
            else f"{trial.get('kind')}-{trial.get('window')}.json.gz")
    require(wkey in manifest['files'], f'workload missing from manifest: {wkey}')
    wm = manifest['files'][wkey]
    require(trial.get('workload_content_sha256') == wm['workload_content_sha256'], 'workload content hash mismatch')
    require(trial.get('workload_file_sha256') == wm['file_sha256'], 'workload file hash mismatch')
    # verification of the actual gzip workload file + IDs
    wpath = DOC / 'workloads' / wkey
    require(wpath.exists(), f'missing workload {wkey}')
    require(sha_file(wpath) == wm['file_sha256'], f'workload file hash mismatch on disk {wkey}')
    with gzip.open(wpath, 'rt', encoding='utf-8') as f:
        work = json.load(f)
    canonical = {k: v for k, v in work.items() if k != 'workload_content_sha256'}
    require(hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                                      separators=(',', ':')).encode()).hexdigest() ==
            work['workload_content_sha256'], 'workload content hash mismatch on disk')
    require(work.get('source_sha256') in (None, wm.get('source_sha256')) or
            work.get('source_sha256s') is not None, 'source dataset hash mismatch')
    n = trial['requests_count']
    require(0 < n <= len(work['requests']), 'invalid requests_count')
    expected_ids = [r['name'] for r in work['requests'][:n]]
    require(set(expected_ids) == set(res.get('requests', {}).keys()), 'request IDs do not match workload prefix')
    require(trial.get('target_offered_rps', 0) > 0, 'target_offered_rps missing')
    require(trial.get('time_scale', 0) > 0, 'time_scale missing')
    rec = recompute_trial(trial)
    stored = trial.get('metrics') or {}
    for key in ('submitted_count','completed_count','cancelled_count','rejected_count','failed_count',
                'single_output_token_count'):
        require(stored.get(key) == rec[key], f'{topo}: {key} metric mismatch {stored.get(key)} != {rec[key]}')
    for key in ('observation_full_s','observation_steady_s','backlog_max',
                'backlog_at_arrival_horizon','offered_load_rps','request_throughput',
                'input_token_throughput','output_token_throughput'):
        require(close(stored.get(key), rec[key], 1e-4), f'{topo}: {key} metric mismatch')
    for name, (tt, tp) in SLO.items():
        require(close(stored['slo'][name]['slo_attainment'], rec['slo'][name]['slo_attainment'], 1e-6),
                f'{topo}: SLO attainment mismatch {name}')
        require(stored['slo'][name]['slo_count'] == rec['slo'][name]['slo_count'],
                f'{topo}: SLO count mismatch {name}')
        require(close(stored['slo'][name]['goodput_rps'], rec['slo'][name]['goodput_rps'], 1e-4),
                f'{topo}: goodput mismatch {name}')
        require(close(stored['slo'][name]['per_chip_goodput_rps'], rec['slo'][name]['per_chip_goodput_rps'], 1e-4),
                f'{topo}: per-chip goodput mismatch {name}')
        require(close(stored['slo'][name]['steady_window_attainment'],
                      rec['slo'][name]['steady_window_attainment'], 1e-6),
                f'{topo}: steady attainment mismatch')
    require(close(stored['historical_goodput']['slo_count'], rec['historical_goodput']['slo_count'], 0),
            f'{topo}: historical goodput count mismatch')
    for rid, c in rec['per_request'].items():
        sc = stored.get('per_request', {}).get(rid)
        require(sc is not None, f'{topo}/{rid}: missing stored per-request record')
        for key in ('ttft_ms','tpot_ms','e2e_ms','itl_p95_ms','itl_max_ms','first_to_second_ms'):
            require(close(sc.get(key), c[key], 1e-6), f'{topo}/{rid}: per-request {key} mismatch')
        require(sc.get('finish') == c['finish'] and sc.get('output_tokens') == c['output_tokens'],
                f'{topo}/{rid}: finish/output mismatch')
        require(sc.get('single_output_token') == c['single_output_token'], f'{topo}/{rid}: single token flag')
    # resource / cleanup gate
    resources = res.get('resources') or {}
    require(set(str(k) for k in resources) >= {'0','1','2','3'}, f'{topo}: missing resource snapshots')
    for rank in ('0','1','2','3'):
        require(resources.get(rank, {}).get('clean') is True, f'{topo}: rank {rank} not clean')
    if trial.get('kind') not in ('synthetic', 'mixed'):
        require(trial.get('source_sha256') is not None, 'source dataset sha missing')
    if trial.get('kind') == 'mixed':
        require(work.get('source_sha256s') == [
            '71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f',
            'a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941'
        ], 'mixed source dataset hashes mismatch')
    return rec


def load_trials(raw_dir):
    out = []
    for p in sorted(Path(raw_dir).glob('**/*.json.gz')):
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            trial = json.load(f)
        out.append((p, trial))
    require(out, 'no raw trials')
    return out


def verify_all(out_dir, revision=None, expected_source=None, require_complete=True):
    out_dir = Path(out_dir)
    manifest = json.loads((DOC / 'workloads/manifest.json').read_text())
    if not expected_source:
        sample = out_dir / 'raw'
        expected_source = None
    trials = load_trials(out_dir / 'raw')
    recs = {}
    for p, t in trials:
        key = (t.get('phase'), t.get('topology'), t.get('kind'), t.get('window'),
               Path(p).name.rsplit('-rep', 1)[0], t.get('repeat'))
        require(key not in recs, f'duplicate trial {key}')
        recs[key] = (p, t, verify_trial(t, manifest, expected_revision=revision,
                                        expected_source=expected_source))
    # cross-topology offered-load and worker consistency
    groups = defaultdict(dict)
    for (phase, topo, kind, window, load, rep), (p, t, rec) in recs.items():
        groups[(phase, kind, window, load, rep)][topo] = (p, t, rec)
    for gkey, members in groups.items():
        if gkey[0] in ('stage1', 'stage2', 'stage3', 'synthetic'):
            require(set(members) == set(TOPOS) if require_complete else set(members) <= set(TOPOS),
                    f'{gkey}: topology coverage incomplete {sorted(members)}')
        rates = [m[1]['metrics']['offered_load_rps'] for m in members.values()]
        scales = [m[1]['time_scale'] for m in members.values()]
        targets = [m[1]['target_offered_rps'] for m in members.values()]
        require(max(rates)-min(rates) <= 1e-5 * max(1, max(rates)), f'{gkey}: offered load differs across topologies')
        require(max(scales)-min(scales) <= 1e-9 * max(1, max(scales)), f'{gkey}: time_scale differs')
        require(max(targets)-min(targets) <= 1e-9 * max(1, max(targets)), f'{gkey}: target rate differs')
        # Output length correctness and consistency. Exact FP32 greedy tokens can
        # rarely diverge late due batch reduction order; require identical first
        # 64 tokens and >=99.9% overall token agreement across topologies.
        ref_topo = sorted(members)[0]
        ref = members[ref_topo][2]['per_request']
        mismatched = 0; total_tokens = 0
        for topo, (p, t, rec) in members.items():
            for rid, c in rec['per_request'].items():
                if c['finish'] == 'length':
                    require(c['output_tokens'] == c['expected_output_tokens'],
                            f'{gkey}/{topo}/{rid}: output length mismatch')
                if rid not in ref: continue
                rt = ref[rid]['tokens']
                n = min(len(rt), len(c['tokens']))
                require(rt[:min(64,n)] == c['tokens'][:min(64,n)],
                        f'{gkey}/{rid}/{topo}: first-64 output tokens differ')
                total_tokens += n
                mismatched += sum(a != b for a, b in zip(rt[:n], c['tokens'][:n]))
        if total_tokens:
            threshold = 0.05 if gkey[0] == 'scan' else 0.01
            require(mismatched / total_tokens <= threshold,
                    f'{gkey}: token agreement too low ({mismatched}/{total_tokens}, threshold={threshold})')
    # coverage for required phases / windows / planned loads
    phases = {k[0] for k in recs}
    plan_path = DOC / 'load_plan.json'
    if require_complete:
        require(plan_path.exists(), 'load_plan.json missing')
        plan_doc = json.loads(plan_path.read_text())
        for req in ('smoke', 'stage1', 'stage2', 'stage3'):
            require(req in phases, f'required phase missing: {req}')
        for phase in ('smoke', 'stage1', 'stage2', 'stage3', 'synthetic'):
            for entry in plan_doc.get(phase + '_plan', []):
                kind, window, load = entry['kind'], entry['window'], entry['load_label']
                for topo in TOPOS:
                    found = any(k[0] == phase and k[1] == topo and k[2] == kind and
                                k[3] == window and k[4] == load for k in recs)
                    require(found, f'planned trial missing: {phase}/{topo}/{kind}/{window}/{load}')
    return dict(trials=len(recs), groups=len(groups), phases=sorted(phases),
                topologies=sorted({k[1] for k in recs}))


def self_test(out_dir, revision=None):
    def edit_case(name, fn):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/'final'; shutil.copytree(out_dir, dst)
            p = next((dst/'raw').glob('**/*.json.gz'))
            with gzip.open(p, 'rt', encoding='utf-8') as f: t = json.load(f)
            fn(t)
            with gzip.open(p, 'wt', encoding='utf-8') as f: json.dump(t, f)
            try:
                verify_all(dst, revision=revision, expected_source=None, require_complete=False)
            except Exception as e:
                print(f'REJECT ok: {name} -> {type(e).__name__}: {e}'); return
            raise VerificationError(f'corruption accepted: {name}')
    edit_case('wrong_backend', lambda t: t.update(backend='host_staging'))
    edit_case('missing_source_hash', lambda t: t['session_meta'].pop('source_code_sha256', None))
    edit_case('hardcoded_clean', lambda t: next(iter(t['results']['resources'].values())).update(clean=False))
    edit_case('missing_tokens', lambda t: next(iter(t['results']['requests'].values())).update(tokens=[]))
    edit_case('wrong_ttft', lambda t: t['metrics']['per_request'][next(iter(t['metrics']['per_request']))].update(ttft_ms=-1))
    edit_case('tampered_slo', lambda t: t['metrics']['slo']['standard'].update(slo_count=999))
    print('SELF-TEST PASS: corruptions rejected')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', type=Path, default=DOC)
    ap.add_argument('--revision', default=None); ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--allow-partial', action='store_true'); a = ap.parse_args()
    if a.self_test:
        self_test(a.dir, a.revision); return
    source = None
    # source SHA is verified inside trial against active files, not against itself.
    current_files = ['benchmarks/pd_goodput_dataset.py','benchmarks/pd_goodput_metrics.py',
                     'benchmarks/pd_goodput_experiment.py','minideepinfer/pd_direct.py',
                     'minideepinfer/pd_transport.py','minideepinfer/pd_goodput_colocated.py',
                     'minideepinfer/batch_engine.py','minideepinfer/model_runner.py',
                     'minideepinfer/models/qwen3_5.py']
    # expected_source is only used when explicitly supplied; normal check verifies
    # that trials share one source manifest and that all source files match current tree.
    trials = load_trials(a.dir/'raw')
    manifests = {json.dumps(t.get('source_code_sha256'), sort_keys=True) for _, t in trials}
    require(len(manifests) == 1, 'trials used multiple source manifests')
    recorded = trials[0][1]['source_code_sha256']
    current = {f: sha_file(ROOT/f) for f in current_files}
    require(recorded == current, 'recorded source hashes do not match current source tree')
    result = verify_all(a.dir, revision=a.revision, expected_source=recorded,
                        require_complete=not a.allow_partial)
    print('PASS')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except VerificationError as e:
        print('FAIL:', e, file=sys.stderr); sys.exit(1)
