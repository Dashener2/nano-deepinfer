"""Reproducible single-device Prefill/Decode baseline for PROF-002."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import platform
import time


def sync(device):
    import torch
    if str(device).startswith('npu'):
        torch.npu.synchronize(device)


def percentile(values, q):
    data=sorted(values)
    if not data:return None
    pos=(len(data)-1)*q; lo=int(pos); hi=min(lo+1,len(data)-1)
    return data[lo]+(data[hi]-data[lo])*(pos-lo)


def memory(device):
    if not str(device).startswith('npu'):
        return dict(available=False)
    import torch
    return dict(available=True, allocated=int(torch.npu.memory_allocated(device)),
                reserved=int(torch.npu.memory_reserved(device)),
                peak_allocated=int(torch.npu.max_memory_allocated(device)),
                peak_reserved=int(torch.npu.max_memory_reserved(device)))


def reset_memory(device):
    if str(device).startswith('npu'):
        import torch
        torch.npu.empty_cache(); torch.npu.reset_peak_memory_stats(device); sync(device)


def request_ids(length):
    return tuple(2+i for i in range(length))


def prefill(runner, prompt, request_id, slots):
    from minideepinfer.engine import Step
    step=Step(request_id,'prefill',prompt,tuple(range(len(prompt))),slots[:len(prompt)],slots[:len(prompt)])
    return int(runner.forward_batch((step,))[0][-1].argmax().item())


def one_prefill(model, device, length, capacity):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    reset_memory(device); base=memory(device)
    runner=ModelRunner(model,capacity); after_cache=memory(device); pool=SlotPool(capacity); slots=pool.reserve('p',length)
    try:
        sync(device); started=time.perf_counter_ns(); token=prefill(runner,request_ids(length),'p',slots); sync(device)
        elapsed=(time.perf_counter_ns()-started)/1e6
        peak=memory(device)
        result=dict(input_tokens=length, output_tokens=[token], prefill_ms=elapsed,
                    input_tokens_per_s=length/(elapsed/1000) if elapsed else None,
                    model_allocated_bytes=base.get('allocated'), cache_bytes=runner.cache.memory_bytes(),
                    after_cache_allocated_bytes=after_cache.get('allocated'),
                    peak_allocated_bytes=peak.get('peak_allocated'),
                    peak_increment_bytes=(peak.get('peak_allocated')-base.get('allocated')) if base.get('allocated') is not None else None)
        runner.release('p'); pool.release('p'); sync(device)
        result['release_allocated_bytes']=memory(device).get('allocated'); result['free_slots']=pool.free_count
        return result
    except Exception:
        runner.release('p'); pool.release('p'); sync(device); raise


def one_decode(model, device, prompt_len=128, output_len=65, capacity=512):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.engine import Request
    from minideepinfer.planning import plan_step
    reset_memory(device); base=memory(device); runner=ModelRunner(model,capacity); after_cache=memory(device)
    pool=SlotPool(capacity); slots=pool.reserve('d',prompt_len+output_len-1); req=Request('d',request_ids(prompt_len),output_len,None)
    try:
        sync(device); start=time.perf_counter_ns(); first=prefill(runner,req.prompt_ids,'d',slots); req.output_ids.append(first); req.num_cached_tokens=prompt_len; sync(device)
        first_delivery=time.perf_counter_ns(); deliveries=[first_delivery]
        for _ in range(output_len-1):
            step=plan_step(req,slots,req.num_cached_tokens,1,req.output_ids[-1]); token=runner.run_batch((step,))[0]
            req.num_cached_tokens+=1; req.output_ids.append(token); deliveries.append(time.perf_counter_ns())
        end=time.perf_counter_ns(); intervals=[(b-a)/1e6 for a,b in zip(deliveries,deliveries[1:])]
        peak=memory(device)
        result=dict(prompt_tokens=prompt_len,output_tokens=list(req.output_ids),ttft_ms=(first_delivery-start)/1e6,
                    steady_decode_ms=(deliveries[-1]-deliveries[0])/1e6,
                    tpot_ms=(deliveries[-1]-deliveries[0])/1e6/(len(deliveries)-1),
                    itl_ms=intervals,itl_p95=percentile(intervals,.95),e2e_ms=(end-start)/1e6,
                    steady_token_throughput=(len(deliveries)-1)/((deliveries[-1]-deliveries[0])/1e9),
                    e2e_token_throughput=(len(deliveries)-1)/((end-start)/1e9),
                    model_allocated_bytes=base.get('allocated'),cache_bytes=runner.cache.memory_bytes(),
                    after_cache_allocated_bytes=after_cache.get('allocated'),peak_allocated_bytes=peak.get('peak_allocated'),
                    peak_increment_bytes=(peak.get('peak_allocated')-base.get('allocated')) if base.get('allocated') is not None else None)
        runner.release('d'); pool.release('d'); sync(device)
        result['release_allocated_bytes']=memory(device).get('allocated'); result['free_slots']=pool.free_count
        return result
    except Exception:
        runner.release('d'); pool.release('d'); sync(device); raise


def batch_decode(model,device,concurrency,prompt_len=64,output_len=65,capacity=512):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.engine import Request,Step
    from minideepinfer.planning import plan_step
    reset_memory(device); base=memory(device); runner=ModelRunner(model,capacity); after_cache=memory(device)
    pool=SlotPool(capacity); requests=[]; steps=[]
    try:
        for i in range(concurrency):
            rid=f'b{i}'; prompt=request_ids(prompt_len); slots=pool.reserve(rid,prompt_len+output_len-1)
            requests.append((Request(rid,prompt,output_len,None),slots)); steps.append(Step(rid,'prefill',prompt,tuple(range(prompt_len)),slots[:prompt_len],slots[:prompt_len]))
        sync(device); start=time.perf_counter_ns(); logits=runner.forward_batch(tuple(steps)); sync(device)
        deliveries={};
        for (req,_),rows in zip(requests,logits):
            req.output_ids.append(int(rows[-1].argmax().item())); req.num_cached_tokens=prompt_len; deliveries[req.request_id]=[time.perf_counter_ns()]
        for _ in range(output_len-1):
            decode_steps=tuple(plan_step(req,slots,req.num_cached_tokens,1,req.output_ids[-1]) for req,slots in requests)
            tokens=runner.run_batch(decode_steps); stamp=time.perf_counter_ns()
            for (req,_),token in zip(requests,tokens):
                req.num_cached_tokens+=1; req.output_ids.append(token); deliveries[req.request_id].append(stamp)
        end=time.perf_counter_ns(); peak=memory(device); rows=[]
        for req,_ in requests:
            times=deliveries[req.request_id]; gaps=[(b-a)/1e6 for a,b in zip(times,times[1:])]
            rows.append(dict(request_id=req.request_id,output_tokens=list(req.output_ids),
                             ttft_ms=(times[0]-start)/1e6,tpot_ms=(times[-1]-times[0])/1e6/(len(times)-1),
                             itl_p95=percentile(gaps,.95),max_itl=max(gaps),itl_ms=gaps))
        steady=(max(deliveries[r][ -1] for r in deliveries)-min(deliveries[r][0] for r in deliveries))/1e9
        result=dict(concurrency=concurrency,prompt_tokens=prompt_len,output_tokens=output_len,
                    elapsed_ms=(end-start)/1e6,steady_decode_ms=steady*1000,
                    steady_token_throughput=concurrency*(output_len-1)/steady,
                    e2e_token_throughput=concurrency*(output_len-1)/((end-start)/1e9),
                    requests=rows,batch_size=concurrency,model_allocated_bytes=base.get('allocated'),
                    cache_bytes=runner.cache.memory_bytes(),after_cache_allocated_bytes=after_cache.get('allocated'),
                    peak_allocated_bytes=peak.get('peak_allocated'),
                    peak_increment_bytes=(peak.get('peak_allocated')-base.get('allocated')) if base.get('allocated') is not None else None)
        for req,_ in requests:
            runner.release(req.request_id); pool.release(req.request_id)
        sync(device); result['release_allocated_bytes']=memory(device).get('allocated'); result['free_slots']=pool.free_count
        return result
    except Exception:
        for req,_ in requests:
            runner.release(req.request_id); pool.release(req.request_id)
        sync(device); raise


def add_cleanup(row, before, after):
    row['release_allocated_bytes']=after.get('allocated') if after else None
    row['cleanup_bytes_delta']=(after.get('allocated')-before.get('allocated')) if after and before.get('allocated') is not None else None
    return row


def output_signature(row):
    if 'requests' in row:
        return tuple((item['request_id'], tuple(item['output_tokens'])) for item in row['requests'])
    return tuple(row.get('output_tokens', ()))


def run(model_dir,device='npu:0',repeats=3,output=None,warmups=1):
    import torch
    from minideepinfer.model_runner import ModelRunner
    model=ModelRunner.from_pretrained(model_dir,device,torch.float32,512).model
    cases={'prefill':[],'decode':[],'batch':[]}; warmup_count=0; references={}
    configs=[('prefill',x) for x in (32,128,256)]+[('decode',1)]+[('batch',x) for x in (1,2,3)]
    for kind,value in configs:
        if kind=='prefill': references[(kind,value)]=output_signature(one_prefill(model,device,value,512))
        elif kind=='decode': references[(kind,value)]=output_signature(one_decode(model,device))
        else: references[(kind,value)]=output_signature(batch_decode(model,device,value))
    for kind,value in configs:
        for _ in range(warmups):
            if kind=='prefill': one_prefill(model,device,value,512)
            elif kind=='decode': one_decode(model,device)
            else: batch_decode(model,device,value)
            warmup_count+=1
    for repeat in range(repeats):
        order=configs if repeat%2==0 else list(reversed(configs))
        for kind,value in order:
            before=memory(device)
            if kind=='prefill': row=one_prefill(model,device,value,512)
            elif kind=='decode': row=one_decode(model,device)
            else: row=batch_decode(model,device,value)
            if 'requests' in row:
                actual=tuple((q['request_id'],tuple(q['output_tokens'])) for q in row['requests'])
            else:
                actual=tuple(row.get('output_tokens', []))
            key=(kind,value)
            references.setdefault(key, actual)
            row.update(kind=kind,config=value,repeat=repeat,output_match=(actual==references[key]),
                       completed=bool(actual), resources_clean=(row.get('free_slots') == 512),
                       reference_output_sha256=hashlib.sha256(repr(references[key]).encode()).hexdigest(),
                       release_allocated_bytes=memory(device).get('allocated'))
            cases[kind].append(row)
    def valid(rows): return all(x['completed'] and x['resources_clean'] and x['output_match'] for x in rows)
    report=dict(prof_id='PROF-002',model=Path(model_dir).name,device=device,dtype='float32',eos_disabled=True,
                repeats=repeats,warmups=warmups,warmup_cases=warmup_count,
                reference_cases=len(references),reference_output_policy='independent runner/cache per configuration',cases=cases,
                execution_passed=all(valid(rows) for rows in cases.values()),quality_passed=None,
                source_sha256={name:hashlib.sha256((Path(__file__).parents[1]/name).read_bytes()).hexdigest() for name in ('minideepinfer/model_runner.py','minideepinfer/planning.py','minideepinfer/batch_engine.py','benchmarks/prof_baseline.py')})
    if output:
        output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--device',default='npu:0');p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmups',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.model,a.device,a.repeats,a.output,a.warmups)))
