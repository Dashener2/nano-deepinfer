"""Summarize BENCH-002D raw trials into reproducible tables and SVGs."""
import csv, json
from pathlib import Path
from statistics import median

ROOT=Path('docs/new_job/chunked_prefill/bench-002d')
MODES=['A','cap64','cap1','deadline']

def load(mode):
    d=json.loads((ROOT/f'formal-{mode}.json').read_text())
    s=d['trials'][mode]['summary']
    return d,s

def main():
    rows=[]
    for mode in MODES:
        d,s=load(mode)
        decode=[r['decode'] for r in s['requests']]
        allreq=[r for one in s['requests'] for r in one.values()]
        good=sum(1 for one in s['requests'] for r in one.values() if r['first_token_ms']<=2000 and r['e2e_ms']<=10000)
        rows.append(dict(mode=mode,repeats=s['repeats'],p95_median=s['p95_median'],p95_worst=max(s['p95_itl']),
            max_itl_worst=max(s['max_itl']),slo_passes=sum(x<=50 for x in s['p95_itl']),
            throughput_median=s['throughput_median'],throughput_loss_vs_A=None,
            decode_first_token_p50=median(r['first_token_ms'] for r in decode),
            decode_e2e_p50=median(r['e2e_ms'] for r in decode),
            new_ttft_p95=sorted(r['first_token_ms'] for one in s['requests'] for n,r in one.items() if n!='decode')[int(.95*(len(allreq)-len(decode))-1)],
            goodput=good/(len(s['requests'])*len(allreq[0]) if False else len(s['requests'])*7),
            completed=good, total_requests=len(s['requests'])*7,clean=s['clean']))
    base=next(r['throughput_median'] for r in rows if r['mode']=='A')
    for r in rows:r['throughput_loss_vs_A']=1-r['throughput_median']/base
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    chart=[('P95 ITL ms',[r['p95_median'] for r in rows]),('Throughput tok/s',[r['throughput_median'] for r in rows])]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="430" font-family="sans-serif">','<rect width="100%" height="100%" fill="white"/>','<text x="20" y="30" font-size="20" font-weight="bold">SLO-002D P95 ITL and throughput</text>']
    colors=['#68798e','#bf6b2c','#a03d55','#007b71']
    for j,(label,vals) in enumerate(chart):
        y=75+j*170; scale=(500/max(vals))
        svg.append(f'<text x="20" y="{y}" font-size="16" font-weight="bold">{label}</text>')
        for i,(mode,val) in enumerate(zip(MODES,vals)):
            x=120+i*185; h=val*scale; svg.append(f'<rect x="{x}" y="{y+110-h:.2f}" width="90" height="{h:.2f}" fill="{colors[i]}"/>')
            svg.append(f'<text x="{x+15}" y="{y+130}" font-size="13">{mode}</text><text x="{x+5}" y="{y+102-h:.2f}" font-size="12">{val:.1f}</text>')
        if j==0:
            line=y+110-50*scale;svg.append(f'<line x1="100" x2="850" y1="{line:.2f}" y2="{line:.2f}" stroke="#d22" stroke-dasharray="6,4"/><text x="700" y="{line-5:.2f}" fill="#d22">50 ms SLO</text>')
    (ROOT/'slo002d-summary.svg').write_text('\n'.join(svg+['</svg>']))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
