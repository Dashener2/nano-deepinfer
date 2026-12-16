"""Offline audit of the frozen Azure matrix. Never modify source trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from .metrics import enrich_trial
from .public_bench import POLICIES, unified_summary


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root/'raw-manifest.json').read_text())['reports']
    for file in manifest:
        raw = (root/file['file']).read_bytes()
        if len(raw)!=file['bytes'] or hashlib.sha256(raw).hexdigest()!=file['sha256']:
            raise ValueError(file['file'])
    old = json.loads((root/'summary.json').read_text())['rows']
    rows, audit = [], []
    for prev in old:
        dataset, load, policy = (prev[k] for k in ('dataset','load','policy'))
        name = f'{dataset}-{load}.json'
        if policy == POLICIES[0] or not audit or name != audit[-1]['file']:
            report = json.loads((root/name).read_text())
        trials = []
        for order,t in enumerate(report['trials']):
            if t['policy'] == policy:
                trials.append(dict(policy=policy, order=order, repeat=t['repeat'],
                                   clean=t['clean'], lengths_ok=t['lengths_ok'],
                                   outputs_match=t['outputs']==report['trials'][0]['outputs'],
                                   unified_metrics=enrich_trial(t)))
        ids = [t['repeat'] for t in trials]
        summary = unified_summary(trials,policy)
        audit.append(dict(file=name, policy=policy, missing=sorted(set(range(3))-set(ids)),
                          duplicate=sorted({i for i in ids if ids.count(i)>1}),
                          failed=[t['repeat'] for t in trials if not t['clean'] or not t['lengths_ok']],
                          trials=trials, summary=summary))
        row = dict(dataset=dataset,load=load,policy=policy,runs=len(ids),old_full=prev['kv_blocked'],
                   actual_kv_blocked=None,old_first_ttft=report['summary_unified'][policy]['ttft_ms']['median'],
                   old_table_ttft=prev['ttft_median'],old_table_p95=prev['ttft_p95'],old_goodput=prev['slo_goodput'],
                   old_tps=prev['token_throughput'],old_short=prev['short_ttft_median'],old_long=prev['long_ttft_median'])
        for short,key in [(True,'short'),(False,'long')]:
            values = [[q['ttft_ms'] for q in t['requests'].values() if q['short']==short]
                      for t in report['trials'] if t['policy']==policy]
            row[key] = median(median(v) for v in values if v) if any(values) else None
        row.update(ttft=summary['ttft_ms']['median']['median'],p95=summary['ttft_ms']['p95']['median'],
                   goodput=summary['slo_goodput']['median'], tps=summary['token_throughput']['median'],
                   full=summary['full_rounds']['median'],tpot=summary['tpot_ms']['median']['median'])
        rows.append(row)
    (out/'audit.json').write_text(json.dumps(dict(schema=2,verified=manifest,groups=audit),indent=1)+'\n')
    with (out/'before-after.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(audit),sum(len(a['trials']) for a in audit), 'issues',
          [a['file'] for a in audit if a['missing'] or a['duplicate'] or a['failed']],
          'mismatch',sum(not t['outputs_match'] for a in audit for t in a['trials']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.directory,args.out)
