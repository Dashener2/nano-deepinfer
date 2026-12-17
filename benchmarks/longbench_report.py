"""Validate complete LongBench checkpoints and export paired statistics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median

from .longbench_kv import FORMATS, VERSION, OFFICIAL, REPORT, digest, official, samples


def summarize(rows):
    baseline = [r['modes']['fp32'] for r in rows]
    summary = {}
    for fmt in FORMATS:
        values = [r['modes'][fmt] for r in rows]
        diff = [v['score']-b['score'] for v,b in zip(values,baseline)]
        summary[fmt] = dict(
            score=100*mean(v['score'] for v in values), delta_pp=100*mean(diff),
            wins=sum(d>0 for d in diff), losses=sum(d<0 for d in diff), ties=diff.count(0),
            exact_outputs=sum(v['tokens']==b['tokens'] for v,b in zip(values,baseline)),
            kv_bytes=mean(v['kv_bytes'] for v in values), scale_bytes=mean(v['scale_bytes'] for v in values),
            linear_bytes=mean(v['linear_bytes'] for v in values),
            total_bytes=mean(v['total_cache_bytes'] for v in values),
            peak_allocated=max((v['peak_allocated'] for v in values if v['peak_allocated'] is not None),default=None),
            peak_reserved=max((v['peak_reserved'] for v in values if v['peak_reserved'] is not None),default=None),
            prefill_delta_pct=100*median(v['prefill_s']/b['prefill_s']-1 for v,b in zip(values,baseline)),
            decode_delta_pct=100*median(v['decode_ms_per_token']/b['decode_ms_per_token']-1 for v,b in zip(values,baseline)))
        if fmt != 'fp32':
            summary[fmt].update(top1=sum(v['top1'] for v in values),
                                mean_kl=mean(v['kl_nats'] for v in values),
                                max_abs=max(v['max_abs'] for v in values),
                                mean_abs=mean(v['mean_abs'] for v in values))
    return dict(n=len(rows), truncated=sum(r['dropped']>0 for r in rows),
                dropped_fraction=sum(r['dropped'] for r in rows)/sum(r['original'] for r in rows),
                evidence=Counter(r['evidence'] for r in rows), modes=summary)


def chart(tasks):
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{180*len(tasks)+50}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="15" fill="#193348">',
             '<text x="190" y="25">Official score / 100</text>',
             '<text x="550" y="25">KV + linear state (MiB)</text>']
    max_mib = max(m['total_bytes'] for task in tasks.values() for m in task['modes'].values())/2**20
    for i,(task,stats) in enumerate(tasks.items()):
        y = 55+180*i
        lines.append(f'<text x="15" y="{y}" font-weight="bold">{task} (n={stats["n"]})</text>')
        for fmt,color in zip(FORMATS,('#364768','#168378','#a95a18')):
            m = stats['modes'][fmt]
            y += 38
            lines.append(f'<text x="15" y="{y}">{fmt}</text>')
            for x,value,maximum in ((190,m['score'],100),(550,m['total_bytes']/2**20,max_mib)):
                w = 245*value/maximum
                lines.append(f'<rect x="{x}" y="{y-17}" width="{w}" height="20" fill="{color}"/>')
                lines.append(f'<text x="{x+w+8}" y="{y}">{value:.2f}</text>')
    return '\n'.join(lines+['</g></svg>'])+'\n'


def export(inputs, run, out, count):
    config = json.loads((run/'config.json').read_text())
    if config['version'] != VERSION or config['official'] != OFFICIAL:
        raise ValueError('scoring version mismatch')
    if config['hashes']['longbench-v1-manifest.json'] != digest(REPORT/'longbench-v1-manifest.json'):
        raise ValueError('manifest mismatch')
    functions, _, limits = official(inputs)
    grouped = {task:[] for task in config['tasks']}
    pairs = []
    for item in samples(inputs,config['tasks'],count):
        task, uid = item['dataset'], item['_id']
        row = json.loads((run/f'{task}-{uid}.json').read_text())
        if (row['task'],row['id'],row['limit']) != (task,uid,limits[task]) or set(row['modes']) != set(FORMATS):
            raise ValueError('incomplete pairing')
        base = row['modes']['fp32']
        for fmt in FORMATS:
            m = row['modes'][fmt]
            score = max(functions[task](m['pred'],a,all_classes=item['all_classes']) for a in item['answers'])
            if (score != m['score'] or score-base['score'] != m['delta']
                    or m['capacity'] != row['input_tokens']+row['limit']-1
                    or m['finish'] not in ('eos','length') or not 0<len(m['tokens'])<=row['limit']):
                raise ValueError((task,uid,fmt))
            if fmt != 'fp32':
                pairs.append(dict(task=task,id=uid,format=fmt,fp32=base['score'],score=score,
                                  delta=m['delta'],exact=m['tokens']==base['tokens'],
                                  raw=row['original'],dropped=row['dropped'],risk=row['evidence']))
        grouped[task].append(row)
    tasks = {k:summarize(v) for k,v in grouped.items()}
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(dict(config=config,tasks=tasks),indent=2)+'\n')
    (out/'comparison.svg').write_text(chart(tasks))
    with (out/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(pairs)
    with (out/'samples.jsonl').open('w',encoding='utf-8') as f:
        for rows in grouped.values():
            for row in rows:
                print(json.dumps(row,ensure_ascii=False),file=f)
    print(json.dumps(tasks))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--inputs',type=Path,default=Path('/outputs/inputs'))
    p.add_argument('--count',type=int,default=20)
    args = p.parse_args()
    export(args.inputs,args.run,args.out,args.count)
