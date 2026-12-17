"""Reconcile archived Decode records with the committed measurement sources."""
import csv
import json
from pathlib import Path

from .prof_baseline import compare, sha, summarize
from .prof_baseline_report import audit, plot

ROOT = Path('docs/new_job/profiling_optimization/prof-004/results/2026-12-17')
SOURCE = 'a0487e8be5a48716eed4a3242bd950370f5e2057'
TYPES = ('float32', 'bfloat16', 'float16')
FIELDS = ('ttft_ms', 'tpot_ms', 'itl_median_ms', 'itl_p95_ms', 'decode_tps', 'e2e_tps',
          'model_bytes', 'peak_bytes', 'incremental_peak_bytes', 'peak_reserved_bytes',
          'kv_allocated_bytes', 'after_release_bytes')


def verify(data, dtype, series):
    env, cfg = data['environment'], data['config']
    initial = series == 'formal'
    if initial:
        if env['commit'] != '256847a68ddeb02faebafe0626513c9f51d56379' or not env['dirty']:
            raise ValueError('unexpected first-series provenance')
    elif env['commit'] != SOURCE:
        raise ValueError('unexpected repeat provenance')
    if (cfg['cases'] != {'decode': [128, 65, 1]} or cfg['dtype'] != dtype or cfg['repeats'] != 3
            or cfg['capacity'] != 512 or cfg['token_budget'] != 256 or cfg['min_warmups'] != 3
            or cfg['eos'] is not None or cfg['sampling'] != 'greedy' or env['device'] != 'npu:0'
            or len(data['trials']) != 3 or 'benchmarks/prof_baseline.py' not in env['source_sha256']):
        raise ValueError('unexpected Decode configuration')
    audit(data, source_commit=SOURCE if initial else None)
    for row in data['trials']:
        stamps = [r['delivery_ns'] for r in row['rounds']]
        if (row['model_parameter_dtype'] != 'torch.'+dtype or row['cache_dtype'] != 'torch.'+dtype
                or not row['output_match'] or row['first_difference'] != [None] or row['itl_count'] != 64
                or any(b <= a for a, b in zip([0]+stamps, stamps))):
            raise ValueError('dtype, delivery or reference mismatch')


def export():
    rows, chart = [], {}
    base = json.loads((ROOT/'formal-float32-decode.json').read_text())
    for series, types in [('formal', TYPES), ('prof004', TYPES[:2])]:
        for dtype in types:
            path = ROOT/f'{series}-{dtype}-decode.json'
            data = json.loads(path.read_text())
            verify(data, dtype, series)
            if data['environment']['model_sha256'] != base['environment']['model_sha256']:
                raise ValueError('model mismatch')
            if dtype == 'float32':
                reference = data['reference']['decode'][0]
            for trial in data['trials']:
                rows.append(dict(file=path.name, sha256=sha(path), dtype=dtype, repeat=trial['repeat'],
                                 first_diff_vs_fp32=compare(trial['output_ids'][0], reference),
                                 **{k:trial[k] for k in FIELDS}))
            if series == 'formal':
                chart[dtype] = dict(decode_tps=data['summary']['decode']['decode_tps'],
                                    peak_mib=summarize(t['peak_bytes']/2**20 for t in data['trials']))
    with (ROOT/'decode.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    plot(chart, TYPES, ['FP32','BF16','FP16'],
         [('decode_tps','Steady Decode (tokens/s)','#39b7ae'), ('peak_mib','Peak allocated (MiB)','#699be0')],
         ROOT/'decode.svg', '128 → 65 · Median and min–max of three runs per dtype · Physical NPU 6')
    print('Verified', len(rows), 'Decode trials')


if __name__ == '__main__':
    export()
