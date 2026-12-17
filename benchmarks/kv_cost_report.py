"""Generate paired aggregate CSV and figure from BENCH-004B raw observations."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(report):
    rows = report['rows']
    keys = [(r['fmt'], r['repeat']) for r in rows]
    modes = ('fp32', 'int8_head', 'int8_group')
    if sorted(keys) != sorted((m,i) for m in modes for i in range(3)):
        raise ValueError('missing or duplicate paired measurement')
    for r in rows:
        if len(r['itl_ms']) != 32 or len(r['outputs']) != 33:
            raise ValueError('expected 32 decode intervals after first delivery')
    for mode in modes:
        group = [r for r in rows if r['fmt']==mode]
        summary = dict(context=report['context'], kv_format=mode, repeats=len(group))
        for field in ('ttft_ms','tpot_ms','decode_tps','total_cache','incremental_peak_allocated'):
            values = [r[field] for r in group]
            for name,fn in [('median',median),('min',min),('max',max)]:
                summary[field+'_'+name] = fn(values)
        yield summary


def export(root):
    rows = [row for n in (512,2048) for row in summarize(json.loads((root/f'{n}.json').read_text()))]
    with (root/'summary.csv').open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,field,title,unit in [(axes[0],'decode_tps','Decode throughput','tokens/s'),
                                 (axes[1],'total_cache','Allocated cache tensors','MiB')]:
        scale = 2**20 if unit=='MiB' else 1
        for i,mode in enumerate(('fp32','int8_head','int8_group')):
            group = [r for r in rows if r['kv_format']==mode]
            ax.bar([x+(i-1)*.25 for x in (0,1)], [r[field+'_median']/scale for r in group], .25,label=mode)
        ax.set(xticks=[0,1],xticklabels=['512','2048'],xlabel='Input tokens',ylabel=unit,title=title)
    axes[0].legend(fontsize=8)
    chart = root/'comparison.svg'
    fig.savefig(chart)
    chart.write_text('\n'.join(line.rstrip() for line in chart.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    export(parser.parse_args().root)
