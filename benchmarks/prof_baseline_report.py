"""Audit PROF-002 raw trials and export portable CSV and SVG summaries."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles
import subprocess

from .prof_baseline import digest, inputs, summarize


def audit(data, *, source_commit=None):
    env = data['environment']
    config = data['config']
    if (env['dirty'] and not source_commit) or env['physical'] != 6 or config['profiling'] != 'off':
        raise ValueError('unexpected environment')
    for path, expected in env['source_sha256'].items():
        blob = subprocess.check_output(['git', 'show', (source_commit or env['commit']) + ':' + path])
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(path)
    if digest([env, config]) != data['run_id'] or not data['execution_passed']:
        raise ValueError('run identity or execution failed')
    references = {}
    for name, (length, count, batch) in config['cases'].items():
        rows = [r for r in data['trials'] if r['case_id'] == name]
        if sorted(r['repeat'] for r in rows) != list(range(config['repeats'])):
            raise ValueError('incomplete or duplicated trials')
        prompts = inputs(length, batch)
        for row in rows:
            warm = data['sessions'][row['session']]['warmup_ms'][name]
            if len(warm) < config['min_warmups'] or summarize(warm[-3:])['relative_range'] > .10:
                raise ValueError('unstable warmup')
            if (not row['valid'] or not row['resources_clean'] or not row['completed']
                    or row['free_slots'] != config['capacity'] or row['input_sha256'] != digest(prompts)
                    or row['after_release_bytes'] != row['model_bytes']
                    or row['peak_bytes'] - row['model_bytes'] != row['incremental_peak_bytes']):
                raise ValueError('invalid input, terminal state or memory accounting')
            if row['output_ids'] != data['reference'][name] or len(row['output_ids']) != batch:
                raise ValueError('output mismatch')
            for ids, tokens in zip(prompts, row['output_ids']):
                if len(tokens) != count or references.setdefault((ids, count), tokens) != tokens:
                    raise ValueError('single vs batch mismatch')
            stamps = [r['delivery_ns'] for r in row['rounds']]
            if len(stamps) != count or any(r['batch'] != batch or r['round_id'] != i
                                           for i, r in enumerate(row['rounds'])):
                raise ValueError('invalid actual batch')
            check = dict(ttft_ms=stamps[0]/1e6, e2e_ms=stamps[-1]/1e6,
                         e2e_tps=batch*count*1e9/stamps[-1], input_tps=batch*length*1000/row['prefill_ms'])
            if count > 1:
                gaps = [(b-a)/1e6 for a,b in zip(stamps, stamps[1:])] * batch
                duration = stamps[-1]-stamps[0]
                check.update(decode_tps=len(gaps)*1e9/duration, tpot_ms=duration/1e6/(count-1),
                             itl_median_ms=median(gaps), itl_p95_ms=quantiles(gaps, n=100, method='inclusive')[94])
            elif any(row[k] is not None for k in ('decode_tps','tpot_ms','itl_p95_ms')):
                raise ValueError('single output has no decode interval')
            for key, expected in check.items():
                if not math.isclose(expected, row[key]):
                    raise ValueError((name,key,expected,row[key]))
        for key, stats in data['summary'][name].items():
            if stats != summarize(row[key] for row in rows):
                raise ValueError((name,key))


def plot(summary, names, labels, panels, path, caption='Median and min–max across five runs · FP32 · profiling off'):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 260">',
           '<rect width="860" height="260" fill="white"/>',
           '<g font-family="sans-serif" fill="#19324d" font-size="15">']
    for col, (key,title,color) in enumerate(panels):
        x = 24 + col*425
        svg.append(f'<text x="{x}" y="30" font-weight="bold">{title}</text>')
        scale = 238/max(summary[n][key]['maximum'] for n in names)
        for i, (name,label) in enumerate(zip(names,labels)):
            s = summary[name][key]
            y = 70 + i*56
            left = x + 83
            lo, mid, hi = (scale*s[k] for k in ('minimum','median','maximum'))
            svg.extend([f'<text x="{x}" y="{y+5}">{label}</text>',
                        f'<rect x="{left}" y="{y-12}" width="{mid}" height="24" fill="{color}"/>',
                        f'<path d="M{left+lo} {y}h{hi-lo} M{left+lo} {y-6}v12 M{left+hi} {y-6}v12" stroke="#19232c"/>',
                        f'<text x="{left+hi+8}" y="{y+5}">{s["median"]:.2f}</text>'])
    svg.append(f'<text x="24" y="240">{caption}</text></g></svg>')
    path.write_text('\n'.join(svg)+'\n')


def export(path):
    data = json.loads(path.read_text())
    audit(data)
    summary = data['summary']
    with path.with_name('summary.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case_id','metric','n','median','min','max','relative_range'])
        for case, fields in summary.items():
            for key,s in fields.items():
                if s:
                    writer.writerow([case,key,s['n'],s['median'],s['minimum'],s['maximum'],s['relative_range']])
    plot(summary, ['prefill-32','prefill-128','prefill-256'], ['32 tokens','128 tokens','256 tokens'],
         [('prefill_ms','Prefill runner (ms)','#42b8ae'), ('input_tps','Input tokens/s','#659eed')],
         path.with_name('prefill.svg'))
    plot(summary, ['batch-1','batch-2','batch-3'], ['Batch 1','Batch 2','Batch 3'],
         [('decode_tps','Steady decode tokens/s','#42b8ae'), ('itl_p95_ms','ITL p95 (ms)','#ed9857')],
         path.with_name('batch.svg'))
    print(len(data['trials']), 'trials verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    export(parser.parse_args().report)
