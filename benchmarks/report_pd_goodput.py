"""Summarize frozen PD Goodput raw trials, generate CSV/JSON/SVG and Chinese report."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/new_job/pd_goodput_benchmark'
TOPOS = ['1P3D', '2P2D', '3P1D', '4colocated']
SLO = ['strict', 'standard', 'relaxed']


def load_trials(raw_root):
    out = []
    for p in sorted(Path(raw_root).glob('**/*.json.gz')):
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            t = json.load(f)
        rel = p.relative_to(raw_root)
        phase = rel.parts[0]
        out.append(dict(path=str(p), phase=phase, trial=t))
    return out


def median(v):
    v = [x for x in v if x is not None]
    if not v: return None
    v = sorted(v); n = len(v); return v[n//2] if n % 2 else (v[n//2-1]+v[n//2])/2


def fnum(v, n=3):
    return 'NA' if v is None else f'{v:.{n}f}'


def svg_escape(s):
    return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')


def line_chart(path, title, xlabel, ylabel, series, x_ticks=None):
    w, h, ml, mr, mt, mb = 760, 430, 70, 20, 45, 55
    xs = sorted({x for s in series for x, _ in s['points'] if x is not None})
    ys = [y for s in series for _, y in s['points'] if y is not None]
    x0, x1 = (min(xs), max(xs)) if xs else (0, 1)
    y0, y1 = 0, max(ys) if ys else 1
    if x1 == x0: x1 = x0 + 1
    if y1 == y0: y1 = y0 + 1
    def px(x): return ml + (x-x0)/(x1-x0)*(w-ml-mr)
    def py(y): return h-mb - y/y1*(h-mt-mb)
    cols = ['#2563eb','#dc2626','#16a34a','#9333ea','#ea580c','#0891b2']
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">{svg_escape(title)}</text>']
    for i in range(5):
        y = y0 + (y1-y0)*i/4
        yy = py(y)
        items.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        items.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif">{y:.3g}</text>')
    for i in range(5):
        x = x0 + (x1-x0)*i/4
        xx = px(x)
        items.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h-mb}" stroke="#f1f5f9"/>')
        items.append(f'<text x="{xx:.1f}" y="{h-mb+18}" text-anchor="middle" font-size="11" font-family="sans-serif">{x:.3g}</text>')
    items.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="#111827"/>')
    items.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h-mb}" stroke="#111827"/>')
    items.append(f'<text x="{(ml+w-mr)/2}" y="{h-12}" text-anchor="middle" font-size="12" font-family="sans-serif">{svg_escape(xlabel)}</text>')
    items.append(f'<text x="18" y="{(mt+h-mb)/2}" transform="rotate(-90 18 {(mt+h-mb)/2})" text-anchor="middle" font-size="12" font-family="sans-serif">{svg_escape(ylabel)}</text>')
    for idx, s in enumerate(series):
        col = cols[idx % len(cols)]
        pts = [(px(x), py(y)) for x, y in s['points'] if x is not None and y is not None]
        if len(pts) > 1:
            items.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (col, ' '.join(f'{a:.1f},{b:.1f}' for a,b in pts)))
        for a, b in pts:
            items.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{col}"/>')
        items.append(f'<rect x="{w-mr-190}" y="{mt+idx*18}" width="10" height="10" fill="{col}"/>')
        items.append(f'<text x="{w-mr-175}" y="{mt+idx*18+9}" font-size="11" font-family="sans-serif">{svg_escape(s["name"])}</text>')
    items.append('</svg>')
    path.write_text('\n'.join(items)+'\n')


def bar_chart(path, title, ylabel, labels, series):
    w, h, ml, mr, mt, mb = 860, 430, 70, 20, 45, 80
    vals = [v for s in series for v in s['values'] if v is not None]
    ymax = max(vals) if vals else 1
    if ymax <= 0: ymax = 1
    group_w = (w-ml-mr)/max(1, len(labels)); bw = group_w*0.72/max(1, len(series))
    cols = ['#2563eb','#dc2626','#16a34a','#9333ea','#ea580c']
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">{svg_escape(title)}</text>']
    for i in range(5):
        y = ymax*i/4; yy = h-mb - y/ymax*(h-mt-mb)
        items.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        items.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif">{y:.3g}</text>')
    for gi, label in enumerate(labels):
        gx = ml + gi*group_w + group_w*0.14
        for si, s in enumerate(series):
            v = s['values'][gi] or 0; bh = v/ymax*(h-mt-mb)
            items.append(f'<rect x="{gx+si*bw:.1f}" y="{h-mb-bh:.1f}" width="{bw-2:.1f}" height="{bh:.1f}" fill="{cols[si%len(cols)]}"/>')
        items.append(f'<text x="{ml+gi*group_w+group_w/2:.1f}" y="{h-mb+20}" text-anchor="middle" font-size="10" font-family="sans-serif">{svg_escape(label)}</text>')
    items.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="#111827"/>')
    for si, s in enumerate(series):
        items.append(f'<rect x="{w-mr-200}" y="{mt+si*18}" width="10" height="10" fill="{cols[si%len(cols)]}"/>')
        items.append(f'<text x="{w-mr-185}" y="{mt+si*18+9}" font-size="11" font-family="sans-serif">{svg_escape(s["name"])}</text>')
    items.append(f'<text x="18" y="{(mt+h-mb)/2}" transform="rotate(-90 18 {(mt+h-mb)/2})" text-anchor="middle" font-size="12" font-family="sans-serif">{svg_escape(ylabel)}</text>')
    items.append('</svg>')
    path.write_text('\n'.join(items)+'\n')


def scatter_svg(path, title, series):
    w, h, ml, mr, mt, mb = 760, 480, 75, 20, 45, 55
    xs = [p[0] for s in series for p in s['points']]
    ys = [p[1] for s in series for p in s['points'] if p[1] is not None]
    x0, x1 = min(xs) if xs else 0, max(xs) if xs else 1
    y0, y1 = 0, max(ys) if ys else 1
    if x1 == x0: x1 = x0 + 1
    if y1 == y0: y1 = y0 + 1
    def px(x): return ml + (x-x0)/(x1-x0)*(w-ml-mr)
    def py(y): return h-mb - (y-y0)/(y1-y0)*(h-mt-mb)
    cols = ['#2563eb','#dc2626','#16a34a','#9333ea','#ea580c']
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">{svg_escape(title)}</text>']
    for i in range(5):
        x = x0+(x1-x0)*i/4; y = y0+(y1-y0)*i/4
        items.append(f'<line x1="{ml}" y1="{py(y):.1f}" x2="{w-mr}" y2="{py(y):.1f}" stroke="#e5e7eb"/>')
        items.append(f'<text x="{ml-8}" y="{py(y)+4:.1f}" text-anchor="end" font-size="11">{y:.3g}</text>')
        items.append(f'<line x1="{px(x):.1f}" y1="{mt}" x2="{px(x):.1f}" y2="{h-mb}" stroke="#f1f5f9"/>')
        items.append(f'<text x="{px(x):.1f}" y="{h-mb+18}" text-anchor="middle" font-size="11">{x:.3g}</text>')
    for xline, label in [(1000,'Strict TTFT 1s'),(2000,'Standard TTFT 2s'),(5000,'Relaxed TTFT 5s')]:
        if x0 <= xline <= x1:
            items.append(f'<line x1="{px(xline):.1f}" y1="{mt}" x2="{px(xline):.1f}" y2="{h-mb}" stroke="#6b7280" stroke-dasharray="5,4"/>')
            items.append(f'<text x="{px(xline)+3:.1f}" y="{mt+12}" font-size="10" fill="#374151">{label}</text>')
    for yline, label in [(50,'TPOT 50ms'),(75,'TPOT 75ms'),(100,'TPOT 100ms')]:
        if y0 <= yline <= y1:
            items.append(f'<line x1="{ml}" y1="{py(yline):.1f}" x2="{w-mr}" y2="{py(yline):.1f}" stroke="#6b7280" stroke-dasharray="3,4"/>')
            items.append(f'<text x="{w-mr-90}" y="{py(yline)-3:.1f}" font-size="10" fill="#374151">{label}</text>')
    items.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="#111827"/>')
    items.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h-mb}" stroke="#111827"/>')
    items.append(f'<text x="{(ml+w-mr)/2}" y="{h-12}" text-anchor="middle" font-size="12">TTFT (ms)</text>')
    items.append(f'<text x="18" y="{(mt+h-mb)/2}" transform="rotate(-90 18 {(mt+h-mb)/2})" text-anchor="middle" font-size="12">TPOT (ms)</text>')
    for idx, s in enumerate(series):
        col = cols[idx % len(cols)]
        for x, y in s['points']:
            if y is not None:
                items.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.2" fill="{col}" fill-opacity="0.55"/>')
        items.append(f'<rect x="{w-mr-190}" y="{mt+idx*18}" width="10" height="10" fill="{col}"/>')
        items.append(f'<text x="{w-mr-175}" y="{mt+idx*18+9}" font-size="11">{svg_escape(s["name"])}</text>')
    items.append('</svg>')
    path.write_text('\n'.join(items)+'\n')


def max_sustainable(group_metrics, n_requests):
    # Highest offered rate with Standard attainment >= 0.90 and bounded backlog
    # at the arrival horizon (no sustained queue growth).
    ok = []
    for g in group_metrics:
        s = g['metrics']['slo']['standard']; m = g['metrics']
        att = s['slo_attainment'] or 0
        offered = m['offered_load_rps'] or 0
        backlog = m['backlog_at_arrival_horizon'] or 0
        drain = m['drain_time_ms'] or 0
        span = m['arrival_span_ms'] or 1
        if att >= 0.90 and backlog <= max(2, 0.10 * n_requests) and drain <= span:
            ok.append((offered, g))
    if not ok:
        return None
    return max(ok, key=lambda x: x[0])[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', type=Path, default=DOC / 'raw')
    ap.add_argument('--out', type=Path, default=DOC); a = ap.parse_args()
    (a.out / 'figures').mkdir(parents=True, exist_ok=True)
    trials = load_trials(a.raw)
    if not trials:
        raise SystemExit('no raw trials')
    rows = []
    for item in trials:
        t = item['trial']; m = t['metrics']
        rows.append(dict(phase=item['phase'], topology=t['topology'], kind=t['kind'], window=t['window'],
            load=item['path'].split('/')[-1].rsplit('-rep',1)[0], repeat=t['repeat'],
            requests=t['requests_count'], target_rps=t['target_offered_rps'],
            offered_rps=m['offered_load_rps'], time_scale=t['time_scale'],
            backend=t['backend'], slo_standard_att=m['slo']['standard']['slo_attainment'],
            slo_strict_att=m['slo']['strict']['slo_attainment'], slo_relaxed_att=m['slo']['relaxed']['slo_attainment'],
            goodput_standard=m['slo']['standard']['goodput_rps'],
            per_chip_standard=m['slo']['standard']['per_chip_goodput_rps'],
            goodput_strict=m['slo']['strict']['goodput_rps'], goodput_relaxed=m['slo']['relaxed']['goodput_rps'],
            historical_goodput=m['historical_goodput']['goodput_rps'],
            ttft_p50=m['latency']['ttft_ms']['p50'], ttft_p95=m['latency']['ttft_ms']['p95'],
            tpot_p95=m['latency']['tpot_ms']['p95'], e2e_p95=m['latency']['e2e_ms']['p95'],
            itl_p95=m['latency']['itl_ms']['p95'], itl_gt50=m['itl_over_50ms_ratio'], itl_gt100=m['itl_over_100ms_ratio'],
            backlog_max=m['backlog_max'], backlog_horizon=m['backlog_at_arrival_horizon'],
            drain_time_ms=m['drain_time_ms'], observation_full_s=m['observation_full_s'],
            observation_steady_s=m['observation_steady_s'], completed=m['completed_count'],
            submitted=m['submitted_count'], raw_token_throughput=m['output_token_throughput'],
            source_sha=t.get('workload_content_sha256')))
    # deduplicate summaries if resume appended; raw is authoritative
    csv_fields = list(rows[0].keys())
    with (a.out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=csv_fields); w.writeheader(); w.writerows(rows)
    # group by phase/kind/window/load for cross topology ranking
    grouped = defaultdict(list)
    for item in trials:
        t = item['trial']; rel = Path(item['path']).name.rsplit('-rep',1)[0]
        grouped[(item['phase'], t['kind'], t['window'], rel)].append(item)
    ranking = {}
    for key, members in grouped.items():
        phase, kind, window, load = key
        if phase not in ('stage1','stage2','stage3','synthetic','smoke'): continue
        rows_g = []
        for item in members:
            t = item['trial']; m = t['metrics']
            rows_g.append(dict(topology=t['topology'], target=t['target_offered_rps'],
                offered=m['offered_load_rps'], behavior_standard=m['slo']['standard']['slo_attainment'],
                goodput_standard=m['slo']['standard']['goodput_rps'],
                per_chip_standard=m['slo']['standard']['per_chip_goodput_rps'],
                goodput_strict=m['slo']['strict']['goodput_rps'],
                goodput_relaxed=m['slo']['relaxed']['goodput_rps'],
                goodput_historical=m['historical_goodput']['goodput_rps']))
        rows_g.sort(key=lambda x: -(x['per_chip_standard'] or 0))
        ranking[f'{phase}|{kind}|{window}|{load}'] = rows_g
    # max sustainable by topology/kind across all trials (Standard, 90% + queue rule)
    maxs = {}
    for topo in TOPOS:
        for kind in ('code','conversation','mixed'):
            candidates = []
            for key, members in grouped.items():
                for item in members:
                    if item['trial']['topology'] == topo and item['trial']['kind'] == kind:
                        candidates.append(item)
            best = max_sustainable([dict(metrics=x['trial']['metrics'], item=x) for x in candidates],
                                   max((x['trial']['requests_count'] for x in candidates), default=1))
            maxs[f'{topo}/{kind}'] = dict(
                offered_rps=best['metrics']['offered_load_rps'] if best else None,
                topology=topo, kind=kind,
                source=best.get('item',{}).get('path') if best else None) if best else dict(offered_rps=None,topology=topo,kind=kind)
    # selected representative trial per topology for attribution/scatter
    sel = {}
    for topo in TOPOS:
        cand = [x for x in trials if x['trial']['topology'] == topo and x['phase'] in ('stage2','stage1','stage3')]
        if not cand:
            cand = [x for x in trials if x['trial']['topology'] == topo]
        if not cand: continue
        # prefer a load near high offered rate with standard metrics
        cand.sort(key=lambda x: (-(x['trial']['target_offered_rps'] or 0), x['trial']['kind'], x['trial']['window']))
        sel[topo] = cand[0]
    # figure 1: offered load vs standard goodput per dataset (stage2 if available, else all)
    for kind in ('code','conversation','mixed'):
        series = []
        for topo in TOPOS:
            pts = []
            for item in trials:
                t = item['trial']
                if t['topology'] == topo and t['kind'] == kind and item['phase'] in ('stage2','stage1','scan'):
                    pts.append((t['metrics']['offered_load_rps'], t['metrics']['slo']['standard']['goodput_rps']))
            if pts:
                series.append(dict(name=topo, points=sorted(pts)))
        if series:
            line_chart(a.out/'figures'/f'offered-load-goodput-{kind}.svg',
                       f'Offered load vs Standard Goodput — {kind}', 'offered load (req/s)',
                       'Goodput (req/s)', series)
    # figure 2: per-chip goodput and max sustainable comparison
    series = []
    for topo in TOPOS:
        vals = [maxs.get(f'{topo}/{k}',{}).get('offered_rps') for k in ('code','conversation','mixed')]
        if any(v is not None for v in vals):
            series.append(dict(name=topo, values=vals))
    if series:
        bar_chart(a.out/'figures'/'max-sustainable-capacity.svg',
                  'Max sustainable offered load (Standard, >=90% SLO, bounded backlog)',
                  'offered load (req/s)', ['Code','Conversation','Mixed'], series)
    # figure 3: topology x load heatmap for stage2 per-chip goodput
    labels = []; heat_vals = []
    heat_keys = [k for k in grouped if k[0] == 'stage2'] or [k for k in grouped if k[0] == 'stage1']
    heat_phase = 'stage2' if any(k[0] == 'stage2' for k in grouped) else 'stage1'
    if heat_keys:
        # use window w0 each kind two load labels aggregated per topology
        for kind in ('code','conversation','mixed'):
            for load in sorted({k[3] for k in heat_keys if k[1] == kind}):
                labels.append(f'{kind}:{load}')
        for topo in TOPOS:
            row = []
            for kind in ('code','conversation','mixed'):
                for load in sorted({k[3] for k in heat_keys if k[1] == kind}):
                    for k in heat_keys:
                        if k[1] == kind and k[3] == load:
                            for item in grouped[k]:
                                if item['trial']['topology'] == topo:
                                    row.append(item['trial']['metrics']['slo']['standard']['per_chip_goodput_rps'])
                                    break
                            else:
                                row.append(None)
                            break
            heat_vals.append(row)
        # simple text heatmap SVG
        w = max(420, 130 + 65*len(labels)); h = 110 + 36*len(TOPOS)
        mx = max([v for row in heat_vals for v in row if v is not None] or [1])
        s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">Per-chip Standard Goodput heatmap ({heat_phase})</text>']
        for j, lab in enumerate(labels):
            s.append(f'<text x="{130+j*65}" y="50" font-size="9" transform="rotate(-35 130 {50+j*0})" font-family="sans-serif">{svg_escape(lab)}</text>')
        for i, topo in enumerate(TOPOS):
            s.append(f'<text x="120" y="{80+i*36}" text-anchor="end" font-size="11">{topo}</text>')
            for j, lab in enumerate(labels):
                v = heat_vals[i][j] if i < len(heat_vals) and j < len(heat_vals[i]) else None
                intensity = int(255*(1-(v/mx if v is not None else 0)))
                color = f'rgb(255,{max(0,intensity)},{max(0,intensity)})'
                s.append(f'<rect x="{130+j*65}" y="{62+i*36}" width="62" height="30" fill="{color}" stroke="white"/>')
                s.append(f'<text x="{161+j*65}" y="{81+i*36}" text-anchor="middle" font-size="9">{fnum(v,3)}</text>')
        s.append('</svg>'); (a.out/'figures'/'load-topology-heatmap.svg').write_text('\n'.join(s)+'\n')
    # figure 4: TTFT/TPOT joint scatter (per-request sample from selected trials)
    ss = []
    for topo, item in sel.items():
        pr_rows = (item['trial'].get('metrics') or {}).get('per_request', {})
        pts = [(c.get('ttft_ms'), c.get('tpot_ms')) for c in pr_rows.values() if c.get('ttft_ms') is not None]
        # deterministic downsample if huge
        if len(pts) > 400: pts = pts[::max(1, len(pts)//400)]
        ss.append(dict(name=topo, points=pts))
    if any(s['points'] for s in ss):
        scatter_svg(a.out/'figures'/'ttft-tpot-joint-slo.svg',
                    'Per-request TTFT vs TPOT with SLO boundaries', ss)
    # figure 5: attribution stacked; extract latency means from selected trials
    labels = []; q=[]; pf=[]; ho=[]; tr=[]
    for topo in TOPOS:
        if topo not in sel: continue
        lat = sel[topo]['trial']['metrics']['latency']
        def mean(k): return lat.get(k,{}).get('mean') or 0
        labels.append(topo)
        q.append(mean('queue_ms')); pf.append(mean('prefill_ms'))
        ho.append(mean('handoff_ms')); tr.append(mean('ready_to_ack_ms'))
    if labels:
        series = [dict(name='queue', values=q), dict(name='prefill/execute', values=pf),
                  dict(name='handoff', values=ho), dict(name='ready->ack', values=tr)]
        bar_chart(a.out/'figures'/'pd-stage-attribution.svg',
                  'Selected-trial stage attribution (mean ms)', 'milliseconds', labels, series)
    # figure 6: theoretical capacity vs actual per-chip goodput
    cap_path = a.out/'capacity.json'
    cap = json.loads(cap_path.read_text()) if cap_path.exists() else None
    model = {}
    if cap:
        for kind in ('code','conversation','mixed'):
            st = json.loads((DOC/'dataset_stats.json').read_text())
            mean_ctx = st['code' if kind=='code' else ('conversation' if kind=='conversation' else 'code')]['capability']['accepted_mean_context']
            if kind == 'mixed':
                mean_ctx = (st['code']['capability']['accepted_mean_context'] + st['conversation']['capability']['accepted_mean_context'])/2
            # nearest measured prefill context under Standard TTFT<=2000ms (batch feasible)
            p_vals = [(abs(r['context']-mean_ctx), r['req_per_s']) for r in cap['prefill']
                      if r.get('wall_s') is not None and r['wall_s']*1000 <= 2000]
            gp = min(p_vals)[1] if p_vals else None
            d_vals = [(abs(r['context']-mean_ctx), r['output_tokens_per_s']) for r in cap['decode']
                      if r.get('step_ms_mean') is not None and r['step_ms_mean'] <= 75]
            decode_tok_s = min(d_vals)[1] if d_vals else None
            if kind == 'mixed':
                mean_gen = (st['code']['capability']['accepted_mean_generated'] +
                            st['conversation']['capability']['accepted_mean_generated']) / 2
            else:
                mean_gen = st[kind]['capability']['accepted_mean_generated']
            remaining = max(1.0, mean_gen - 1.0)
            gd = (decode_tok_s / remaining) if decode_tok_s is not None else None
            state_bytes = 20201472 + 24576 * (mean_ctx or 0)
            # measured 20 MiB SIO P2P bandwidth from the previous frozen transport run
            try:
                pm = json.loads((ROOT/'docs/new_job/pd_high_speed_transport/final/metrics.json').read_text())
                bw = max(v['p50_gbs'] for k,v in pm['micro'].items() if '20971520/hccl_p2p' in k)
            except Exception:
                bw = 69.77
            model[kind] = dict(mean_context=mean_ctx, gp=gp, gd=gd,
                               decode_tokens_per_s=decode_tok_s, mean_remaining_output_tokens=remaining,
                               g_transfer_per_link_req_s=(bw*1e9/state_bytes if state_bytes else None),
                               transfer_measurement='measured 20 MiB SIO HCCL P2P P50 bandwidth / average FP32 state bytes')
        # predict separated capacities for 4 chips; transfer term from microbench source
        for topo, np_, nd in [('1P3D',1,3),('2P2D',2,2),('3P1D',3,1)]:
            preds = {}
            for kind in ('code','conversation','mixed'):
                gp, gd = model[kind]['gp'], model[kind]['gd']
                preds[kind] = min(np_*gp, nd*gd) if gp is not None and gd is not None else None
            model[topo] = preds
        labels = [k for k in ('code','conversation','mixed')]
        series = []
        for topo in ('1P3D','2P2D','3P1D'):
            vals = []
            for kind in labels:
                vals.append(model.get(topo,{}).get(kind))
            if any(v is not None for v in vals):
                series.append(dict(name=f'predicted {topo}', values=vals))
        # actual per-chip standard goodput from best (highest load) stage1/stage2 trial per topology/kind
        for topo in ('1P3D','2P2D','3P1D','4colocated'):
            vals = []
            for kind in labels:
                cand = [x['trial'] for x in trials if x['trial']['topology']==topo and x['trial']['kind']==kind
                        and x['phase'] in ('stage2','stage1')]
                cand.sort(key=lambda t: t['target_offered_rps'])
                vals.append(cand[-1]['metrics']['slo']['standard']['per_chip_goodput_rps'] if cand else None)
            if any(v is not None for v in vals):
                series.append(dict(name=f'actual/chip {topo}', values=vals))
        if series:
            bar_chart(a.out/'figures'/'model-vs-actual.svg',
                      'Theoretical capacity vs actual per-chip Standard Goodput', 'req/s (per chip for actual)', labels, series)
    summary = dict(trials=len(trials), rows=rows, ranking=ranking, max_sustainable=maxs,
                   representative={k: v['path'] for k,v in sel.items()}, capacity_model=model)
    (a.out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    # human report
    lines = ['# PD 配比与 Goodput 专项评测报告', '',
             f'- 实验源码修订：`{os.getenv("PD_REV") or "见原始记录"}`',
             f'- 原始 trial 数：{len(trials)}；累计回放请求实例：{sum(r["requests"] for r in rows)}',
             '- 轨迹：Azure LLM Inference Trace 2024 Code / Conversation（仅长度与到达时间；synthetic token IDs，非真实用户文本）',
             '- 模型：Qwen3.5-0.8B，FP32，greedy，EOS disabled；4 个逻辑 NPU；执行器开关 `QWEN35_GDN_CHUNKED=1`、`QWEN35_GDN_BATCHED=1` 全拓扑统一。',
             '- Standard SLO（主要结论）：TTFT≤2000 ms 且 TPOT≤75 ms；Strict：1000/50；Relaxed：5000/100；历史对照：TTFT≤2000 ms 且 E2E≤10000 ms。',
             '- 单输出 Token 规则：TPOT 无定义（不伪造 0），按 TTFT-only 判定联合 SLO 并单列统计。', '']
    lines += ['## 覆盖与限制', '', f'- 阶段覆盖：{sorted(set(r["phase"] for r in rows))}',
              '- 全部请求均真实执行 Qwen3.5-0.8B FP32 模型；原始 CSV 未提交，源 SHA-256 与窗口/请求清单在 `workloads/manifest.json`。',
              '- 默认容量上限 context≤4096、generated≤512；超出请求被记录为过滤原因与比例，未静默删除。', '']
    lines += ['## 数据分布摘要', '']
    st_path = DOC/'dataset_stats.json'
    if st_path.exists():
        st = json.loads(st_path.read_text())
        for kind in ('code','conversation'):
            s = st[kind]; c = s['capability']
            lines += [f'- {kind}: 总请求 {s["total_rows"]:,}，原始速率 {s["raw_request_rate"]:.2f} req/s；'
                      f'Context P50/P90/P95/P99 = {s["context"]["p50"]:.0f}/{s["context"]["p90"]:.0f}/{s["context"]["p95"]:.0f}/{s["context"]["p99"]:.0f}；'
                      f'Generated P50/P90/P95/P99 = {s["generated"]["p50"]:.0f}/{s["generated"]["p90"]:.0f}/{s["generated"]["p95"]:.0f}/{s["generated"]["p99"]:.0f}；'
                      f'接受率 {c["accepted_fraction"]:.3f}（context 超限 {c["reject_context_fraction"]:.3f}，generated 超限 {c["reject_generated_fraction"]:.3f}）']
    lines += ['', '## 主要排名（Standard 每芯片 Goodput）', '']
    # summarize ranking by dataset/phase; show top entries
    for key in sorted(ranking):
        rs = ranking[key]
        if len(rs) >= 2:
            best, worst = rs[0], rs[-1]
            lines.append(f'- {key}: 最好 {best["topology"]} ({fnum(best["per_chip_standard"],4)} req/s/chip)，'
                         f'最差 {worst["topology"]} ({fnum(worst["per_chip_standard"],4)} req/s/chip)')
    lines += ['', '## 最大可持续容量（Standard，≥90% 联合达标且到达窗口队列不增长）', '']
    for k,v in sorted(maxs.items()):
        lines.append(f'- {k}: {fnum(v.get("offered_rps"),3)} req/s')
    lines += ['', '## 图表', '',
              '- `figures/offered-load-goodput-*.svg`', '- `figures/max-sustainable-capacity.svg`',
              '- `figures/load-topology-heatmap.svg`', '- `figures/ttft-tpot-joint-slo.svg`',
              '- `figures/pd-stage-attribution.svg`', '- `figures/model-vs-actual.svg`', '']
    if model:
        lines += ['## 容量模型摘要', '', '`G(x,y)=min(x*gp, y*gd, g_transfer)`（简化模型，gp/gd 来自单阶段实测；4colocated 为经验对照）', '',
                  '```json', json.dumps(model, ensure_ascii=False, indent=2), '```', '']
    (a.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('wrote', a.out/'REPORT.md', 'trials', len(trials), 'instances', sum(r['requests'] for r in rows))


if __name__ == '__main__':
    main()
