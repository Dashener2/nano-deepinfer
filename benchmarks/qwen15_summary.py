"""Recompute round09 paired metrics from rank-level measurements."""
import csv
import json
from statistics import median

from benchmarks.qwen15_pairs import OUT, summarize


def rows():
    for policy in ('fixed', 'round_robin', 'static_local'):
        for suffix in ('', '-forced'):
            data = json.loads((OUT/f'{policy}{suffix}.json').read_text())
            assert data['exitcodes'] == [0, 0] and data['profiler'] is False
            assert data['summary'] == summarize(data, policy)
            for name in data['manifest']:
                raw = [[x for x in rank['data'] if x['name'] == name] for rank in data['ranks']]
                for rank in raw:
                    assert [x['pair'] for x in rank] == list(range(-2, 5))
                    assert all(x['order'][0] == ('ep' if x['pair']%2 else 'single') for x in rank)
                pairs = [r for r in data['summary'] if r['name']==name and r['pair']>=0]
                ratios = [r['ep']['tok_s']/r['single']['tok_s'] for r in pairs]
                for mode in ('single','ep'):
                    rate = [r[mode]['tok_s'] for r in pairs]
                    peak = [max(r[mode]['estimated_active_peak'] for r in rank[2:])
                            for rank in raw if rank[0][mode]]
                    yield dict(policy=policy, scenario=name, forced=bool(suffix), mode=mode,
                        delivered_mismatch_pairs=sum(bool(r['mismatch']) for r in pairs),
                        median_paired_ratio=median(ratios), min_tok_s=min(rate), max_tok_s=max(rate),
                        max_device_active_bytes=max(peak), sum_device_active_peaks=sum(peak),
                        **{k:median(r[mode][k] for r in pairs) for k in pairs[0][mode]})


if __name__ == '__main__':
    results = list(rows())
    with (OUT/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
