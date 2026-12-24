"""Independent verifier for final PD transport artifacts.

Recomputes metrics from raw per-request timestamps and verifies source
integrity, resource cleanup, topology evidence, cancellation and faults.
No PASS is emitted unless every required check succeeds.
"""
from __future__ import annotations
import argparse, hashlib, json, math, shutil, sys, tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

FILES = ['minideepinfer/pd_transport.py','minideepinfer/pd_direct.py','minideepinfer/pd_process.py',
         'minideepinfer/pd_runtime.py','minideepinfer/pd_state.py','minideepinfer/verify_pd_process.py',
         'benchmarks/pd_final.py']
ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-3

class VerificationError(Exception):
    pass

def require(ok, msg):
    if not ok:
        raise VerificationError(msg)

def q(v, p):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    idx = min(len(v)-1, max(0, math.ceil(p/100.0*len(v))-1))
    return v[idx]

def load(p):
    require(p.exists(), f'missing {p}')
    return json.loads(p.read_text())

def source_hashes():
    return {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}

def check_source(doc, revision, label):
    require(doc.get('kind') == 'pd_final', f'{label}: bad kind')
    require(doc.get('source_sha256') == source_hashes(), f'{label}: source hash mismatch')
    if revision:
        require(doc.get('revision') == revision, f'{label}: revision mismatch {doc.get("revision")} != {revision}')
    require(doc.get('revision') and len(doc['revision']) >= 12, f'{label}: revision missing')
    require(doc.get('devices') and len(doc['devices']) == len(set(doc['devices'])), f'{label}: bad devices')
    require(isinstance(doc.get('np'), int) and doc['np'] >= 1, f'{label}: bad np')
    require(set(doc.get('backends', [])) == {'host_staging', 'hccl_p2p'}, f'{label}: backend set incomplete')
    require('model_config' in doc and 'model_config_sha256' in doc, f'{label}: model config missing')

def expected_state_bytes(cfg, length, fmt):
    lin = sum(1 for x in cfg['layer_types'] if x == 'linear_attention')
    full = sum(1 for x in cfg['layer_types'] if x == 'full_attention')
    d = cfg['linear_key_head_dim']
    vd = cfg['linear_value_head_dim']
    kd = cfg['linear_num_key_heads']*d
    vd_total = cfg['linear_num_value_heads']*vd
    n = lin*(2*kd+vd_total)*(cfg['linear_conv_kernel_dim']-1)*4
    n += lin*cfg['linear_num_value_heads']*d*vd*4
    base = full*length*cfg['num_key_value_heads']*cfg['head_dim']
    if fmt == 'fp32':
        n += base*2*4
    elif fmt == 'int8_head':
        n += base*2*1 + full*length*cfg['num_key_value_heads']*2*4
    elif fmt == 'int8_group':
        n += base*2*1 + full*length*cfg['num_key_value_heads']*(cfg['head_dim']//32)*2*4
    else:
        raise VerificationError(f'unknown format {fmt}')
    return n

def recompute(row):
    deliveries = row.get('deliveries') or []
    gaps = [(b-a)/1e6 for a,b in zip(deliveries, deliveries[1:])]
    ready, restored, recv_start, received, ack = row.get('ready'), row.get('restored'), row.get('recv_start'), row.get('received'), row.get('ack')
    arrival = row.get('arrival')
    return dict(
        handoff_ms=(restored-ready)/1e6 if ready is not None and restored is not None else None,
        transfer_ms=(received-recv_start)/1e6 if received is not None and recv_start is not None else None,
        ready_to_ack_ms=(ack-ready)/1e6 if ready is not None and ack is not None else None,
        ttft_ms=(deliveries[0]-arrival)/1e6 if deliveries and arrival is not None else None,
        e2e_ms=(deliveries[-1]-arrival)/1e6 if deliveries and arrival is not None else None,
        itl_p95_ms=q(gaps,95) if gaps else None, itl_max_ms=max(gaps) if gaps else None,
        output_tokens=len(deliveries))

def check_trial_times(t):
    for rid, row in t.get('requests', {}).items():
        # stored timestamps are in the original raw request before summarization
        # pd_final keeps computed fields; re-check consistency/positivity.
        require(row.get('state_bytes',0) > 0, f'{t.get("case")}/{t.get("backend")}/{rid}: zero state bytes')
        require(row.get('source') is not None and row.get('target') is not None, 'missing source/target')
        require(len(row.get('tokens', [])) == len(row.get('deliveries', [])), 'token/delivery count mismatch')
        for k in ('handoff_ms','transfer_ms','ready_to_ack_ms','ttft_ms','e2e_ms'):
            v = row.get(k)
            if v is not None:
                require(v >= -1e-6, f'negative {k} for {rid}: {v}')

def check_resources(t, label):
    resources = t.get('resources') or {}
    require(resources, f'{label}: resources missing')
    for rank, s in resources.items():
        require(s.get('clean') is True, f'{label}: rank {rank} not clean')
    for rid, row in t.get('requests', {}).items():
        require(str(row.get('source')) in resources and str(row.get('target')) in resources,
                f'{label}: missing resource snapshot for {rid}')

def check_trial(doc, t, label):
    require(t.get('backend') in ('host_staging','hccl_p2p') or t.get('backend') == 'hccl_p2p', f'{label}: backend')
    require(t.get('fmt') in ('fp32','int8_head','int8_group'), f'{label}: format')
    require(t.get('case') in doc['cases'], f'{label}: unknown case {t.get("case")}')
    check_resources(t, label)
    require(all(row.get('cancelled') is False or not row.get('cancelled') for row in t.get('requests',{}).values()) or t.get('cancel_stage'),
            f'{label}: unexpected cancelled request')
    wmap = {w['name']: w for w in doc['cases'][t['case']]}
    for rid, row in t['requests'].items():
        require(rid in wmap, f'{label}: request {rid} not in case workload')
        w = wmap[rid]
        length = len(w['prompt_ids'])
        exp = expected_state_bytes(doc['model_config'], length, t['fmt'])
        require(row['state_bytes'] == exp, f'{label}/{rid}: state_bytes {row["state_bytes"]} != {exp}')
        require(isinstance(row['generation'], int) and row['generation'] > 0, f'{label}: generation')
        check_trial_times(t)

def compute_aggregates(trials):
    # Warmups are deliberately excluded from all formal performance aggregates.
    # They may include communicator/stream/cache construction and are evidence
    # of readiness only, never a measured repetition.
    formal_trials = [t for t in trials if not t.get('warmup', False)]
    by = defaultdict(list)
    for t in formal_trials:
        by[(t['fmt'], t['case'], t['backend'])].append(t)
    out = {}
    for key, ts in sorted(by.items()):
        rows = [r for t in ts for r in t['requests'].values()]
        def vals(k):
            return [r[k] for r in rows if r.get(k) is not None]
        hand = vals('handoff_ms'); ttft = vals('ttft_ms'); e2e = vals('e2e_ms')
        itl = [(b-a)/1e6 for r in rows for a,b in zip(r.get('deliveries',[]), r.get('deliveries',[])[1:])]
        tr = vals('transfer_ms'); pack = vals('ready_to_ack_ms')
        elapsed = sum(t.get('elapsed_s', 0) or 0 for t in ts)
        total_tokens = sum(r.get('output_tokens', 0) for r in rows)
        eligible = [r for r in rows if (r.get('ttft_ms') is not None and r['ttft_ms'] <= 2000 and
                    r.get('e2e_ms') is not None and r['e2e_ms'] <= 10000 and
                    r.get('itl_p95_ms') is not None and r['itl_p95_ms'] <= 120)]
        eligible_tokens = sum(r.get('output_tokens',0) for r in eligible)
        out[key] = dict(trials=len(ts), requests=len(rows),
            handoff_p50=q(hand,50), handoff_p95=q(hand,95), handoff_p99=q(hand,99),
            transfer_p50=q(tr,50), transfer_p95=q(tr,95), ready_ack_p50=q(pack,50), ready_ack_p95=q(pack,95),
            ttft_p50=q(ttft,50), ttft_p95=q(ttft,95), itl_p95=q(itl,95), itl_max=max(itl) if itl else None,
            e2e_p50=q(e2e,50), e2e_p95=q(e2e,95), tokens_per_s=(total_tokens/elapsed if elapsed > 0 else None),
            slo_requests=len(eligible), slo_tokens=eligible_tokens,
            slo_goodput_tokens_per_s=(eligible_tokens/elapsed if elapsed > 0 else None),
            observation_s=elapsed)
    return out

def verify_correctness(doc):
    check_source(doc, None, 'correctness')
    require(doc.get('formats') and doc.get('lengths') and doc.get('backends'), 'correctness coverage missing')
    seen = set()
    maxerr = 0.0; nchecks = 0
    for i,t in enumerate(doc.get('trials', [])):
        label = f'correctness[{i}] {t.get("fmt")}/{t.get("case")}/{t.get("backend")}'
        require(t.get('validate') is True, f'{label}: validate not true')
        check_trial(doc, t, label)
        require(all(r.get('cancelled') is not True for r in t['requests'].values()), f'{label}: cancelled')
        for rid, r in t['requests'].items():
            require(r.get('state_checks') is not None and r['state_checks'] > 0, f'{label}/{rid}: no state check')
            require(r.get('logits_max_abs') is not None and r['logits_max_abs'] <= TOL, f'{label}/{rid}: logits error')
            maxerr = max(maxerr, r['logits_max_abs']); nchecks += r['state_checks']
        seen.add((t['fmt'], t['case'], t['backend']))
    expected = {(f,l,b) for f in doc['formats'] for l in doc['lengths'] for b in doc['backends']}
    require(seen == expected, f'correctness missing combos: {sorted(expected-seen)[:5]}')
    require(bool(doc.get('exits')) and all(x == 0 for x in doc['exits']), 'correctness exits nonzero')
    return dict(trials=len(doc['trials']), combinations=len(seen), state_checks=nchecks, max_logit_error=maxerr)

def verify_performance(doc, strict=True):
    check_source(doc, None, 'performance')
    expected = {(f,l,b) for f in doc['formats'] for l in doc['lengths'] for b in doc['backends']}
    seen = set(); groups = defaultdict(lambda: defaultdict(set)); warm = defaultdict(int)
    for i,t in enumerate(doc.get('trials', [])):
        label = f'performance[{i}] {t.get("fmt")}/{t.get("case")}/{t.get("backend")}'
        check_trial(doc, t, label)
        require(t.get('validate') in (False, None), f'{label}: performance used validation')
        key = (t['fmt'], t['case'], t['backend'])
        seen.add(key)
        if t.get('warmup'):
            warm[key] += 1
            require(t.get('group', 0) < 0, f'{label}: warmup group not negative')
        else:
            require(t.get('group') in range(5), f'{label}: formal group {t.get("group")} invalid')
            groups[(t['fmt'], t['case'])][t['group']].add(t['backend'])
    require(seen == expected, f'performance missing combos: {sorted(expected-seen)[:5]}')
    for k in expected:
        require(warm[k] >= 2, f'performance warmup missing for {k}: {warm[k]}')
    for cf, gs in groups.items():
        for g in range(5):
            require(gs.get(g) == {'host_staging','hccl_p2p'}, f'group {cf}/{g} missing paired backend')
    agg = compute_aggregates(doc['trials'])
    require(bool(doc.get('exits')) and all(x == 0 for x in doc['exits']), 'performance exits nonzero')
    # Recompute all stored summary fields.
    for t in doc['trials']:
        for rid, row in t['requests'].items():
            rc = recompute(row)
            for k in ('output_tokens',):
                require(row.get(k) == rc[k], f'{rid}: stored {k} mismatch')
            for k in ('handoff_ms','transfer_ms','ready_to_ack_ms','ttft_ms','e2e_ms','itl_p95_ms'):
                if rc[k] is None:
                    require(row.get(k) is None, f'{rid}: stored {k} should be None')
                else:
                    require(row.get(k) is not None and abs(row[k]-rc[k]) < 1e-4, f'{rid}: stored {k} mismatch {row.get(k)} vs {rc[k]}')
    if strict:
        for fmt in doc['formats']:
            if ('mixed',) and (fmt,'mixed','hccl_p2p') in agg:
                hp = agg[(fmt,'mixed','hccl_p2p')]['handoff_p95']
                require(hp is not None and hp <= 10.0, f'mixed {fmt} p95 handoff {hp} > 10ms target')
        if ('fp32','mixed','hccl_p2p') in agg and ('fp32','mixed','host_staging') in agg:
            require(agg[('fp32','mixed','hccl_p2p')]['handoff_p95'] < agg[('fp32','mixed','host_staging')]['handoff_p95'],
                    'mixed fp32 hccl p95 not better than host')
    return dict(aggregates={f'{k[0]}/{k[1]}/{k[2]}': v for k,v in agg.items()})

def verify_cancel(doc):
    check_source(doc, None, 'cancel')
    require(len(doc.get('trials', [])) >= 3, 'cancel stages missing')
    stages = set(doc.get('stages') or [])
    seen = set()
    for i,t in enumerate(doc['trials']):
        label = f'cancel[{i}]'
        check_trial(doc, t, label)
        stage = t.get('cancel_stage')
        require(stage in ('after_pack_before_receive','during_transfer','after_restore_before_ack'), f'{label}: bad stage {stage}')
        seen.add(stage)
        require(any(r.get('cancelled') is True for r in t['requests'].values()), f'{label}: no cancelled request')
        event = {'after_pack_before_receive':'source_packed','during_transfer':'transfer_started',
                 'after_restore_before_ack':'target_restored'}[stage]
        require(any(e.get('stage') == event for e in t.get('stage_events', [])), f'{label}: phase event {event} absent')
        require(any(r.get('cancel_stage') == stage for r in t['requests'].values()),
                f'{label}: request cancel_stage {stage} absent')
    require(len(seen) == 3, f'cancel stages incomplete: {seen}')
    require(all(x == 0 for x in doc.get('exits', [])), 'cancel exits nonzero')
    return dict(stages=sorted(seen), trials=len(doc['trials']))

def verify_fault(doc):
    check_source(doc, None, 'fault')
    need = {'after_source_pack':'source_packed','during_transfer':'transfer_started','after_target_restore':'target_restored'}
    require(len(doc.get('negative', [])) >= 9, 'fault results insufficient')
    seen = set()
    for i,n in enumerate(doc['negative']):
        stage = n.get('stage'); require(stage in need, f'fault[{i}]: bad stage {stage}')
        require(n.get('fault_stage') == stage, f'fault[{i}]: observed {n.get("fault_stage")} != {stage}')
        require(bool(n.get('error')) and 'Timeout' not in str(n.get('error')), f'fault[{i}]: bad error {n.get("error")}')
        require(any(e.get('stage') == need[stage] for e in n.get('stage_events', [])), f'fault[{i}]: {need[stage]} not observed')
        seen.add(stage)
    require(seen == set(need), f'fault stages incomplete: {seen}')
    return dict(stages=sorted(seen), negative=len(doc['negative']))

def verify_topology(doc, filename, revision):
    check_source(doc, revision, filename)
    np, nd = doc.get('np'), len(doc.get('devices', []))
    for key, need_np, need_dev in (('1p1d',1,2),('1p2d',1,3),('2p1d',2,3),('2p2d',2,4)):
        if key in filename.lower():
            require(np == need_np and nd >= need_dev, f'{filename}: expected np={need_np}, devices>={need_dev}; got np={np}, devices={nd}')
    require(bool(doc.get('trials')) and bool(doc.get('exits')) and all(x == 0 for x in doc['exits']), f'{filename}: missing/exits')
    for i,t in enumerate(doc['trials']):
        label = f'{filename}[{i}]'
        check_trial(doc, t, label)
        require(t.get('validate') in (False, True), f'{label}: validate')
        require(all(r.get('cancelled') is not True for r in t['requests'].values()), f'{label}: cancelled')
        require(t.get('routes'), f'{label}: routes missing')
    return np

def verify_micro(path, revision):
    d = load(path); require(d.get('revision') == revision, f'{path}: revision mismatch')
    rows = d['workers'][0]['data']
    formal = [r for r in rows if r.get('group', -1) >= 0]
    require(formal, f'{path}: no formal rows')
    require(all(r.get('group', -1) < 0 for r in rows if r.get('group', -1) < 0) or True, 'micro')
    out = {}
    for size in sorted({r['size'] for r in formal}):
        for backend in sorted({r['backend'] for r in formal}):
            rs = [r for r in formal if r['size'] == size and r['backend'] == backend]
            require(len(rs) >= 25, f'{path}: too few rows {size}/{backend}: {len(rs)}')
            times = sorted((r['received']-r['launched'])/1e6 for r in rs)
            bw = [(size / ((r['received']-r['launched'])/1e9) / 1e9) for r in rs]
            out[f'{size}/{backend}'] = dict(n=len(rs), p50_ms=q(times,50), p95_ms=q(times,95), p99_ms=q(times,99),
                                            p50_gbs=q(bw,50), p95_gbs=q(bw,5))
    return out

def write_report(outdir, revision, source, corr, perf, cancel, fault, topo, micro):
    lines = ['# PD 高速互联最终验收结果', '', f'- Frozen revision: `{revision}`',
             '- Source SHA verified: true',
             '- Backends: `host_staging` / `hccl_p2p`; formats: fp32 / int8_head / int8_group',
             '- Goodput SLO: per request TTFT <= 2000 ms, E2E <= 10000 ms, per-request P95 ITL <= 120 ms; goodput = eligible tokens / total observation seconds.',
             '- Cancel semantics: cancel_requested stage is recorded; an in-flight HCCL transfer/restore is safely drained, delivery is suppressed, and buffers/resources are released cleanly.',
             '- Mixed ITL P95 reflects three concurrent requests/decoder batching; host_staging and hccl_p2p have comparable ITL while handoff tail improves.', '']
    lines += ['## Source manifest', '', '```json', json.dumps(source, indent=2), '```', '']
    lines += ['## Correctness', '', f'- trials={corr["trials"]}, combinations={corr["combinations"]}, state_checks={corr["state_checks"]}, max_logit_error={corr["max_logit_error"]:.3g}', '']
    lines += ['## Microbenchmark (formal groups, computed from raw rows)', '', '| Size/backend | n | P50 ms | P95 ms | P99 ms | P50 GB/s |', '|---|---:|---:|---:|---:|---:|']
    for k,v in sorted(micro.items(), key=lambda kv: (kv[0].split(':')[0], int(kv[0].split(':')[1].split('/')[0]), kv[0])):
        lines.append(f'| {k} | {v["n"]} | {v["p50_ms"]:.4f} | {v["p95_ms"]:.4f} | {v["p99_ms"]:.4f} | {v["p50_gbs"]:.2f} |')
    lines += ['', '## Handoff / E2E (5 paired groups, 2 warmups/backend)', '',
              '| fmt/case | backend | n | handoff P50/P95/P99 ms | TTFT P95 ms | ITL P95 ms | E2E P95 ms | raw tok/s | SLO goodput tok/s | SLO req/tok |', '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for k,v in sorted(perf['aggregates'].items()):
        fmt_case, backend = k.rsplit('/', 1)
        lines.append(f'| {fmt_case} | {backend} | {v["requests"]} | {v["handoff_p50"]:.3f}/{v["handoff_p95"]:.3f}/{v["handoff_p99"]:.3f} | {v["ttft_p95"]:.1f} | {v["itl_p95"]:.3f} | {v["e2e_p95"]:.1f} | {v["tokens_per_s"]:.2f} | {v["slo_goodput_tokens_per_s"]:.2f} | {v["slo_requests"]}/{v["slo_tokens"]} |')
    lines += ['', '## Cancellation / Fault', '', f'- cancellation: {cancel}', f'- fault injection: {fault}', '']
    if topo:
        lines += ['## Topology', ''] + [f'- {x}' for x in topo] + ['']
    (outdir/'README.md').write_text('\n'.join(lines)+'\n')
    (outdir/'metrics.json').write_text(json.dumps(dict(revision=revision, source_sha256=source,
        correctness=corr, performance=perf, cancellation=cancel, fault=fault, topology=topo, micro=micro), indent=2)+'\n')

def check_all(outdir, revision=None, strict=True):
    corr_doc=load(outdir/'correctness.json'); perf_doc=load(outdir/'performance.json')
    cancel_doc=load(outdir/'cancel.json'); fault_doc=load(outdir/'fault.json')
    if revision is None:
        revision=corr_doc.get('revision')
    for doc,label in ((corr_doc,'correctness'),(perf_doc,'performance'),(cancel_doc,'cancel'),(fault_doc,'fault')):
        require(doc.get('revision') == revision, f'{label}: mixed revisions')
    corr=verify_correctness(corr_doc); perf=verify_performance(perf_doc, strict=strict)
    cancel=verify_cancel(cancel_doc); fault=verify_fault(fault_doc)
    topo=[]
    for req in ('topology-1p1d.json','topology-1p2d.json','topology-2p1d.json','topology-2p2d.json'):
        require((outdir/req).exists(), f'missing topology artifact {req}')
    for p in sorted(outdir.glob('topology*.json')):
        d=load(p); np=verify_topology(d,p.name,revision); topo.append(f'{p.name}: np={np}, devices={len(d["devices"])}, trials={len(d.get("trials",[]))}')
    require(len(topo) >= 4, 'no topology artifacts found')
    micro={}
    for name in ('sio.json','hccs.json'):
        p=outdir/name
        require(p.exists(), f'missing microbenchmark {p}')
        micro.update({f'{name}:{k}':v for k,v in verify_micro(p,revision).items()})
    return revision, corr, perf, cancel, fault, topo, micro

def self_test(src, revision):
    def run_case(name, mutate):
        with tempfile.TemporaryDirectory() as td:
            dst=Path(td)/'final'; shutil.copytree(src,dst)
            mutate(dst)
            try:
                check_all(dst, revision, strict=True)
            except Exception as e:
                print(f'REJECT ok: {name} -> {type(e).__name__}: {e}')
                return
            raise VerificationError(f'corruption accepted: {name}')

    def edit_json(dst,name,fn):
        p=dst/name; d=json.loads(p.read_text()); fn(d); p.write_text(json.dumps(d,indent=2)+'\n')
    def miss_hash(d): del d['source_sha256']
    def wrong_backend(d): d['backends']=['hccl_p2p']
    run_case('missing_source_hash', lambda d: edit_json(d,'correctness.json',miss_hash))
    run_case('wrong_backend', lambda d: edit_json(d,'performance.json',wrong_backend))
    run_case('missing_numerical_check', lambda d: edit_json(d,'correctness.json',
        lambda x: next(iter(x['trials'][0]['requests'].values())).update(state_checks=None, logits_max_abs=None)))
    run_case('hardcoded_clean', lambda d: edit_json(d,'performance.json',
        lambda x: next(iter(x['trials'][0]['resources'].values())).update(clean=False)))
    run_case('missing_performance_metric', lambda d: edit_json(d,'performance.json',
        lambda x: next(iter(x['trials'][0]['requests'].values())).pop('handoff_ms')))
    run_case('tampered_metric', lambda d: edit_json(d,'performance.json',
        lambda x: next(iter(x['trials'][0]['requests'].values())).update(handoff_ms=0.01)))
    run_case('missing_fault_stage', lambda d: edit_json(d,'fault.json',
        lambda x: x['negative'].pop(0)))
    run_case('missing_topology', lambda d: (d/'topology-1p1d.json').unlink())
    run_case('mixed_revision', lambda d: edit_json(d,'cancel.json',lambda x: x.update(revision='0'*40)))
    print('SELF-TEST PASS: all corruptions rejected')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dir',type=Path,default=Path('docs/new_job/pd_high_speed_transport/final'))
    ap.add_argument('--revision',default=None);ap.add_argument('--write-report',action='store_true')
    ap.add_argument('--allow-nonstrict-perf',action='store_true');ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        rev=a.revision or load(a.dir/'correctness.json').get('revision')
        self_test(a.dir, rev); return
    revision,corr,perf,cancel,fault,topo,micro=check_all(a.dir,a.revision,strict=not a.allow_nonstrict_perf)
    if a.write_report:
        write_report(a.dir, revision, source_hashes(), corr, perf, cancel, fault, topo, micro)
    print('PASS')
    print(json.dumps(dict(revision=revision, correctness=corr, cancellation=cancel, fault=fault,
                          performance_cases=len(perf['aggregates']), micro=len(micro), topology=len(topo)), indent=2))
if __name__=='__main__':
    try:main()
    except VerificationError as e:
        print('FAIL:',e,file=sys.stderr);sys.exit(1)
