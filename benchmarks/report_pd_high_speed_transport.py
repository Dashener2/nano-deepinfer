"""Summarize PD high-speed transport raw records without NPU dependencies."""
import csv,json,statistics
from pathlib import Path
ROOT=Path('docs/new_job/pd_high_speed_transport')

def pct(v,q):
 v=sorted(v);i=q*(len(v)-1);lo=int(i);hi=int(i+1)
 return v[lo] if lo==hi else v[lo]+(v[hi]-v[lo])*(i-lo)

def micro():
 rows=[]
 for link in ('sio','hccs'):
  d=json.loads((ROOT/(link+'.json')).read_text())
  for size in sorted({r['size'] for r in d['workers'][0]['data']}):
   for backend in ('host_staging','hccl_p2p'):
    vals=[(r['received']-r['start'])/1e6 for r in d['workers'][0]['data'] if r['size']==size and r['backend']==backend and r['group']>=0]
    med=statistics.median(vals)
    rows.append(dict(link=link,size_bytes=size,backend=backend,n=len(vals),p50_ms=med,p95_ms=pct(vals,.95),p99_ms=pct(vals,.99),bandwidth_gbps=size/med/1e6))
 return rows

def e2e(path):
 d=json.loads((ROOT/path).read_text()); rows=[]
 for t in d['trials']:
  if t['group']<0:continue
  for rid,r in t['requests'].items():
   # first ready→restored is state交接; final delivery is service tail.
   hand=(r['restored']-r['ready'])/1e6
   transfer=(r['received']-r['posted'])/1e6
   rows.append(dict(file=path,fmt=t.get('fmt'),name=t['name'],backend=t['backend'],group=t['group'],
                    prompt_len=t['name'],handoff_ms=hand,transfer_ms=transfer,
                    e2e_ms=(r['deliveries'][-1]-r['arrival'])/1e6,
                    first_delivery_ms=(r['deliveries'][0]-r['arrival'])/1e6,
                    state_bytes=r['size'],output_tokens=len(r['tokens']),clean=True,
                    logits_max_abs=r.get('logit_error')))
 return rows

if __name__=='__main__':
 m=micro(); e=e2e('e2e-96.json')+e2e('e2e-long.json')+e2e('e2e-mixed.json')
 with (ROOT/'micro-summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=m[0]);w.writeheader();w.writerows(m)
 with (ROOT/'e2e-summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=e[0]);w.writeheader();w.writerows(e)
 (ROOT/'report-metrics.json').write_text(json.dumps(dict(micro=m,e2e=e),indent=2)+'\n')
 print('micro rows',len(m),'e2e rows',len(e))
