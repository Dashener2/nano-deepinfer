"""Regenerate round10 CSV tables and SVGs without model dependencies."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path('docs/new_job/moe_eplb/qwen15/round10')
OUT = ROOT/'moe050'


def export(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def chart(name, title, caption, rows):
    height = 118 + 56*len(rows)
    scale = 520/max(max(values) for _,values in rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" font-family="sans-serif" fill="#182c45">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="22" y="30" font-size="20" font-weight="bold">{title}</text>',
           f'<text x="22" y="55" font-size="14">{caption}</text>']
    for j,(color,label) in enumerate([('#68798e','Original EP'),('#007b71','Optimized EP')]):
        svg.append(f'<text x="{22+j*180}" y="82" fill="{color}" font-weight="bold">■ {label}</text>')
        for i,(key,values) in enumerate(rows):
            y = 100+56*i+20*j
            width = scale*values[j]
            if not j:
                svg.append(f'<text x="22" y="{y+22}" font-size="14">{key}</text>')
            svg.append(f'<rect x="195" y="{y}" width="{width:.3f}" height="16" fill="{color}"/>')
            svg.append(f'<text x="{202+width:.3f}" y="{y+13}" font-size="13">{values[j]:.2f}</text>')
    (OUT/name).write_text('\n'.join(svg+['</svg>\n']))


def tables():
    raw, summary, bars = [],[],[]
    for mode in ('overall','policies','reference'):
        groups = defaultdict(list)
        for replay in (False,True):
            stem = mode+'-replay' if replay else ('reference-corrected' if mode=='reference' else mode)
            data = json.loads((OUT/(stem+'.json')).read_text())
            assert data['ep_consistent'] and not data['profiler'] and data['exitcodes']==[0,0]
            for pair in data['pairs']:
                key = pair['name']
                if key.endswith('_forced')!=replay or pair['pair']<0:
                    continue
                a,b = pair['a'],pair['b']
                groups[key,a,b].append(pair)
                for label in (a,b):
                    m = pair['metrics'][label]
                    assert m['tok_s']==m['tokens']/m['max_rank_seconds']
                    raw.append(dict(source=stem,scenario=key,pair=pair['pair'],a=a,b=b,label=label,
                        prediction_diff=pair['prediction_diff'],output_diff=pair['output_diff'],
                        control_diff=pair['control_diff'],**m))
        for (key,a,b),pairs in groups.items():
            assert len(pairs)==(6 if mode=='policies' else 5)
            values = [p['metrics'][b]['tok_s']/p['metrics'][a]['tok_s'] for p in pairs]
            rates = [median(p['metrics'][k]['tok_s'] for p in pairs) for k in (a,b)]
            summary.append(dict(mode=mode,scenario=key,a=a,b=b,n=len(pairs),wins=sum(v>1 for v in values),
                median_ratio=median(values),min_ratio=min(values),max_ratio=max(values),a_tok_s=rates[0],b_tok_s=rates[1]))
            if mode=='overall':
                bars.append((key,rates))
    export('trials.csv',raw)
    export('summary.csv',summary)
    chart('throughput.svg','Global output tokens/s · higher is better',
          'Median of 5 alternating pairs per workload. _forced uses identical prefixes. Profiler off.',bars)


def stages():
    events, rows = [],[]
    bars = defaultdict(list)
    for flag in ('base','vsg'):
        data = json.loads((OUT/f'final_{flag}.json').read_text())
        for rank in data['ranks']:
            profile = rank['profile']
            assert bool(profile['light']['mixed']['hits']) == (flag=='vsg')
            trace = profile['trace']
            for key in ('/Computing','/Communication','/Communication(Not Overlapped)','/NOTIFY_WAIT',
                        'cpu_op/aten::item','cpu_op/aten::nonzero','cpu_op/c10d::alltoall_base_',
                        '/aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul'):
                events.append(dict(flags=flag,rank=rank['rank'],event=key,count=trace['count'].get(key,0),
                                   total_us=trace['us'].get(key,0),sample=trace['sample'].get(key)))
            for name in ('mixed','empty'):
                for number,layer,stage,start,ns in profile['light'][name]['stages']:
                    step = number+int(stage in ('router','pack','count_exchange'))
                    rows.append(dict(flags=flag,rank=rank['rank'],scenario=name,step=step,layer=layer,
                                     stage=stage,start_ns=start,duration_ns=ns))
        for stage in ['router','pack','count_exchange','dispatch','expert','return','combine']:
            bars[stage].append(max(r['profile']['light']['mixed']['stage_ns'][stage] for r in data['ranks'])/1e6)
    export('stages.csv',rows)
    export('events.csv',events)
    chart('stages.svg','Synchronized stage time (ms) · lower is better',
          'Calibration mixed batch, 1 prefill + 1 decode. Larger rank total per stage, one diagnostic run.',list(bars.items()))


if __name__ == '__main__':
    tables()
    stages()
