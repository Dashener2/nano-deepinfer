"""Extract protocol-level HCCL P2P timing evidence from formal PD raw rows only."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def q(v,p):
    v=sorted(x for x in v if x is not None)
    if not v:return None
    if len(v)==1:return v[0]
    pos=(len(v)-1)*p/100;lo=int(pos);hi=min(lo+1,len(v)-1)
    return v[lo]+(pos-lo)*(v[hi]-v[lo])

def dist(v):
    return dict(n=len(v),p50=q(v,50),p95=q(v,95),p99=q(v,99),max=max(v) if v else None)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); d=json.loads(a.input.read_text())
    formal=[t for t in d['trials'] if not t.get('warmup') and t.get('backend')=='hccl_p2p']
    groups={}
    for t in formal:
        key=f"{t['fmt']}/{t['case']}"
        g=groups.setdefault(key,dict(fmt=t['fmt'],case=t['case'],rows=[]))
        for r in t['requests'].values():
            recv=r.get('recv') or {}; send=r.get('send') or {}
            g['rows'].append(dict(launch_us=(recv.get('launch_ns') or 0)/1000,
                wait_us=(recv.get('wait_ns') or 0)/1000,event_ms=recv.get('event_ms'),
                send_launch_us=(send.get('launch_ns') or 0)/1000,
                handoff_ms=r.get('handoff_ms'),transfer_ms=r.get('transfer_ms'),
                restore_ms=((r['restored']-r['received'])/1e6 if r.get('restored') is not None and r.get('received') is not None else None)))
    for g in groups.values():
        rows=g.pop('rows'); g['samples']=len(rows)
        g['recv_launch_us']=dist([r['launch_us'] for r in rows]);g['recv_wait_us']=dist([r['wait_us'] for r in rows])
        g['recv_event_ms']=dist([r['event_ms'] for r in rows if r['event_ms'] is not None])
        g['send_launch_us']=dist([r['send_launch_us'] for r in rows]);g['handoff_ms']=dist([r['handoff_ms'] for r in rows if r['handoff_ms'] is not None])
        g['transfer_ms']=dist([r['transfer_ms'] for r in rows if r['transfer_ms'] is not None]);g['restore_ms']=dist([r['restore_ms'] for r in rows if r['restore_ms'] is not None])
    out=dict(schema_version=1,revision=d.get('revision'),source_performance_sha256=__import__('hashlib').sha256(a.input.read_bytes()).hexdigest(),
        backend='hccl_p2p',formal_warmup_rule='warmup=true rows excluded; group>=0 formal only',
        physical_mapping={'logical0':'physical2','logical1':'physical3','logical2':'physical4','logical3':'physical5'},
        tested_links={'logical0->1':'SIO (physical2->3)','logical0->2':'HCCS_SW (physical2->4)'},
        ub_claim='not used; UB/灵衢 UB was not observed in topology evidence',groups=groups)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
    print('wrote',a.output,'groups',len(groups),'formal_trials',len(formal))
if __name__=='__main__':main()
