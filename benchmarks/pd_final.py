"""Final frozen-source PD high-speed transport acceptance runner."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, time
from pathlib import Path
from statistics import quantiles
import torch
from minideepinfer.pd_direct import PDSession, usage
from minideepinfer.verify_pd_process import prompt_ids, workload

FILES = ['minideepinfer/pd_transport.py','minideepinfer/pd_direct.py','minideepinfer/pd_process.py',
         'minideepinfer/pd_runtime.py','minideepinfer/pd_state.py','minideepinfer/verify_pd_process.py',
         'benchmarks/pd_final.py']
ROOT = Path(__file__).resolve().parents[1]

def hashes():
    return {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}

def p95(v):
    if not v:return None
    v=sorted(v)
    return v[min(len(v)-1,max(0,math.ceil(.95*len(v))-1))]

def norm_trial(res, case, fmt, backend, group, position, warmup=False):
    rows={}
    for rid,r in res.get('requests',{}).items():
        deliveries=list(r.get('deliveries',[]))
        gaps=[(b-a)/1e6 for a,b in zip(deliveries,deliveries[1:])]
        ready=r.get('ready'); restored=r.get('restored'); recv_start=r.get('recv_start'); received=r.get('received'); ack=r.get('ack')
        rows[rid]=dict(source=r.get('source'),target=r.get('target'),generation=r.get('generation'),
            state_bytes=r.get('size'),state_checks=r.get('state_checks'),logits_max_abs=r.get('logit_error'),
            tokens=r.get('tokens',[]),deliveries=deliveries,arrival=r.get('arrival'),submitted=r.get('submitted'),
            ready=ready,packed=r.get('packed'),
            posted=r.get('posted'),relay=r.get('relay'),recv_start=recv_start,received=received,
            restored=restored,ack=ack,released=r.get('released'),cancelled=bool(r.get('cancelled')),
            cancel_stage=r.get('cancel_stage'),
            stage_events=r.get('stage_events',[]),recv=r.get('recv',{}),send=r.get('send',{}),
            handoff_ms=((restored-ready)/1e6 if ready is not None and restored is not None else None),
            transfer_ms=((received-recv_start)/1e6 if received is not None and recv_start is not None else None),
            ready_to_ack_ms=((ack-ready)/1e6 if ready is not None and ack is not None else None),
            ttft_ms=((deliveries[0]-r.get('arrival',0))/1e6 if deliveries else None),
            e2e_ms=((deliveries[-1]-r.get('arrival',0))/1e6 if deliveries else None),
            itl_p95_ms=p95(gaps),itl_max_ms=max(gaps) if gaps else None,
            output_tokens=len(deliveries),max_batch=r.get('max_batch'))
    total_tokens=sum(x['output_tokens'] for x in rows.values())
    elapsed=(res.get('end',0)-res.get('start',0))/1e9
    return dict(fmt=fmt,backend=backend,case=case,group=group,position=position,warmup=warmup,
                start=res.get('start'),end=res.get('end'),requests=rows,
                resources={str(k):v for k,v in res.get('resources',{}).items()},
                routes=res.get('routes',[]),validate=res.get('validate'),
                stage_events=res.get('stage_events',[]),total_tokens=total_tokens,elapsed_s=elapsed)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['check','pair','cancel','fault','topology'],required=True)
    ap.add_argument('--model',default='/model');ap.add_argument('--devices',default='npu:0,npu:1')
    ap.add_argument('--np',type=int,default=1);ap.add_argument('--formats',default='fp32,int8_head,int8_group')
    ap.add_argument('--lengths',default='32,64,96,128,512,1024,2048,4096,mixed')
    ap.add_argument('--backends',default='host_staging,hccl_p2p');ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    devices=a.devices.split(',');formats=a.formats.split(',');backends=a.backends.split(',');lengths=a.lengths.split(',')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    cases={}
    for n in lengths:
        cases[n]=workload(tok) if n=='mixed' else [dict(name='single',prompt_ids=prompt_ids(tok,int(n)),
                                                        max_new_tokens=8,eos_token_id=None,arrival_ms=0)]
    max_prompt=max(len(w['prompt_ids'])+w['max_new_tokens']-1 for w in (x for c in cases.values() for x in c))
    capacity=max(8192,max_prompt)
    config=json.loads((Path(a.model)/'config.json').read_text())
    cfg=config.get('text_config',config)
    model_config={k:cfg.get(k) for k in ('hidden_size','num_hidden_layers','num_attention_heads',
        'num_key_value_heads','head_dim','linear_num_key_heads','linear_num_value_heads',
        'linear_key_head_dim','linear_value_head_dim','linear_conv_kernel_dim','layer_types')}
    report=dict(kind='pd_final',revision=os.getenv('PD_REV'),source_sha256=hashes(),
                python=platform.python_version(),torch=torch.__version__,model=a.model,devices=devices,
                np=a.np,capacity=capacity,budget=32,formats=formats,lengths=lengths,backends=backends,
                model_config=model_config,model_config_sha256=hashlib.sha256((Path(a.model)/'config.json').read_bytes()).hexdigest(),
                cases=cases,trials=[],negative=[])
    try:
        import torch_npu
        report['torch_npu']=torch_npu.__version__
        report['cann']=__import__('torch_npu.utils.collect_env',fromlist=['get_cann_version']).get_cann_version()
    except Exception:pass
    if a.mode in ('check','pair'):
        s=PDSession(a.model,devices,a.np,capacity,32,timeout=300)
        try:
            for fmt in formats:
                for length in lengths:
                    case=cases[length]
                    if a.mode=='check':
                        for backend in backends:
                            report['trials'].append(norm_trial(s.run(case,fmt,backend,validate=True),length,fmt,backend,0,0))
                    else:
                        for wi in range(2):
                            for bi,backend in enumerate(backends):
                                report['trials'].append(norm_trial(s.run(case,fmt,backend,validate=False),length,fmt,backend,-2-wi,bi,True))
                        for g in range(a.repeats):
                            order=backends if g%2==0 else backends[::-1]
                            for pos,backend in enumerate(order):
                                report['trials'].append(norm_trial(s.run(case,fmt,backend,validate=False),length,fmt,backend,g,pos))
        finally:
            s.close();report['exits']=[p.exitcode for p in s.ps];report['parent']=usage()
    elif a.mode in ('cancel','fault'):
        for fmt in formats:
            stages=(['after_pack_before_receive','during_transfer','after_restore_before_ack'] if a.mode=='cancel'
                    else ['after_source_pack','during_transfer','after_target_restore'])
            for stage in stages:
                s=PDSession(a.model,devices,a.np,capacity,32,timeout=120)
                try:
                    case=cases.get('mixed') or next(iter(cases.values()))
                    if a.mode=='cancel':
                        res=s.run(case,fmt,'hccl_p2p',validate=False,cancel_stage=stage)
                        report['trials'].append(dict(norm_trial(res,'mixed',fmt,'hccl_p2p',0,0),cancel_stage=stage))
                        s.close();report['exits']=[p.exitcode for p in s.ps]
                    else:
                        try:
                            s.run(case,fmt,'hccl_p2p',validate=False,fault_stage=stage)
                        except Exception as e:
                            report['negative'].append(dict(fmt=fmt,stage=stage,error=f'{type(e).__name__}: {e}',
                                stage_events=getattr(s,'stage_events',[]),fault_stage=getattr(s,'fault_observed',None),
                                exits=[p.exitcode for p in s.ps]))
                        report['exits']=[p.exitcode for p in s.ps]
                finally:
                    try:s.close(abort=True)
                    except Exception:pass
    elif a.mode=='topology':
        s=PDSession(a.model,devices,a.np,capacity,32,timeout=300)
        try:
            for fmt in formats:
                res=s.run(cases.get('mixed') or next(iter(cases.values())),fmt,'hccl_p2p',validate=False)
                report['trials'].append(dict(norm_trial(res,'mixed',fmt,'hccl_p2p',0,0),np=a.np))
        finally:
            s.close();report['exits']=[p.exitcode for p in s.ps]
    report['finished']=time.time()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('wrote',a.output,'trials',len(report['trials']),'negative',len(report['negative']))
if __name__=='__main__':main()
