"""Paired production-shaped request replay. Diagnostics are separate runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from minideepinfer.pd_direct import PDSession, usage
from minideepinfer.verify_pd_process import prompt_ids, workload


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',default='/model')
    parser.add_argument('--devices',default='npu:0,npu:1')
    parser.add_argument('--np',type=int,default=1)
    parser.add_argument('--lengths',default='32,64,96,128,512,1024,2048,4096,mixed')
    parser.add_argument('--formats',default='fp32,int8_head,int8_group')
    parser.add_argument('--mode',choices=['check','pair','ablate','profile','cancel','fault'],default='check')
    parser.add_argument('--output',type=Path,required=True)
    a = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    cases = {}
    for label in a.lengths.split(','):
        if label=='mixed':
            cases[label]=workload(tokenizer)
        else:
            n=int(label)
            cases[label]=[dict(name='single',prompt_ids=prompt_ids(tokenizer,n),max_new_tokens=8,
                               eos_token_id=None,arrival_ms=0)]
    trace = str(a.output.with_suffix(''))
    devices = a.devices.split(',')
    capacity = max(512,max(len(w['prompt_ids'])+w['max_new_tokens'] for work in cases.values() for w in work))
    begin = time.perf_counter_ns()
    session = PDSession(a.model,devices,a.np,capacity,32,timeout=300,profile=trace)
    report = dict(ready=session.ready,revision=os.environ['PD_REV'],argv=sys.argv,capacity=capacity,
                  budget=32,cases=cases,mode=a.mode,startup_ns=time.perf_counter_ns()-begin,trials=[])
    paths = ['host_staging','hccl_p2p']
    if a.mode=='ablate':
        paths[0]='hccl_rows'
    if a.mode in ('profile','fault','cancel'):
        paths = ['hccl_p2p']
    def save():
        a.output.write_text(json.dumps(report))
    try:
        if a.mode=='fault':
            for rank in (0,1):
                if rank:
                    session = PDSession(a.model,devices,a.np,capacity,32,timeout=300)
                session.queues[rank].put(('fail',None,None))
                try:
                    session.run(next(iter(cases.values())),backend='hccl_p2p')
                except RuntimeError as error:
                    report['trials'].append(dict(rank=rank,error=str(error),exits=[p.exitcode for p in session.ps]))
                else:
                    raise AssertionError('failure not detected')
            save()
            return
        for fmt in a.formats.split(','):
            for name,case in cases.items():
                expected = None
                groups = range(-2,5) if a.mode in ('pair','ablate') else ([-1,0] if a.mode=='profile' else [0])
                for group in groups:
                    for pos,backend in enumerate(paths[::1 if group%2==0 else -1]):
                        profile = a.mode=='profile' and group==0
                        if profile:
                            session.broadcast('profile',True)
                        initial = usage()
                        row = session.run(case,fmt,backend,validate=a.mode=='check',
                                          cancel_after={case[0]['name']:1} if a.mode=='cancel' else None)
                        row['parent']=usage()
                        row['parent']['cpu_s']-=initial['cpu_s']
                        if profile:
                            session.broadcast('profile',False)
                        row.update(name=name,group=group,position=pos)
                        report['trials'].append(row)
                        actual = {k:r['tokens'] for k,r in row['requests'].items()}
                        if a.mode!='cancel':
                            if expected is None:
                                expected = actual
                            if actual!=expected or any(len(actual[w['name']])!=w['max_new_tokens'] for w in case):
                                raise RuntimeError('different outputs')
                        elif not row['requests'][case[0]['name']].get('cancelled'):
                            raise RuntimeError('cancel was not acknowledged')
                        print(fmt,name,group,backend,[(round((r['ack']-r['ready'])/1e6,3),r.get('logit_error'))
                                                     for r in row['requests'].values()],flush=True)
                    save()
    except BaseException:
        save()
        if any(p.is_alive() for p in session.ps):
            session.close(abort=True)
        raise
    session.close()
    report['exits']=[p.exitcode for p in session.ps]
    save()


if __name__=='__main__':
    main()
