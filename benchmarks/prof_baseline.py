"""Reproducible single-device prefill/decode baseline for PROF-002."""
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


def token_ids(tokenizer, length):
    base=tokenizer.encode('A fixed profiling prompt measures prefill and decode without EOS.',add_special_tokens=False)
    return tuple((base*(length//len(base)+1))[:length])


def prefill(runner, prompt, request_id, slots):
    from minideepinfer.engine import Request, Step
    step=Step(request_id,'prefill',prompt,tuple(range(len(prompt))),slots[:len(prompt)],slots[:len(prompt)])
    row=runner.forward_batch((step,))[0][-1]
    return int(row.argmax().item())


def single_prefill(model, device, length, capacity):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    runner=ModelRunner(model,capacity); pool=SlotPool(capacity); slots=pool.reserve('p',length)
    prompt=token_ids(None,length) if False else tuple(range(2,2+length))
    sync(device); started=time.perf_counter_ns(); token=prefill(runner,prompt,'p',slots); sync(device)
    elapsed=(time.perf_counter_ns()-started)/1e6
    runner.release('p'); pool.release('p'); sync(device)
    return dict(input_tokens=length, first_token=token, prefill_ms=elapsed,
                input_tokens_per_s=length/(elapsed/1000) if elapsed else None,
                allocated_bytes=int(torch.npu.memory_allocated(device)) if str(device).startswith('npu') else None)


def single_decode(model, device, prompt_len=128, output_len=65, capacity=512):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.engine import Request
    from minideepinfer.planning import plan_step
    runner=ModelRunner(model,capacity); pool=SlotPool(capacity); slots=pool.reserve('d',prompt_len+output_len-1)
    prompt=tuple(range(2,2+prompt_len)); req=Request('d',prompt,output_len,None)
    sync(device); start=time.perf_counter_ns(); first=prefill(runner,prompt,'d',slots); req.output_ids.append(first); req.num_cached_tokens=prompt_len; sync(device)
    first_ms=(time.perf_counter_ns()-start)/1e6; delivery=[time.perf_counter_ns()]
    for _ in range(output_len-1):
        step=plan_step(req,slots,req.num_cached_tokens,1,req.output_ids[-1]); row=runner.run_batch((step,))[0]
        req.num_cached_tokens+=1; req.output_ids.append(row); delivery.append(time.perf_counter_ns())
    end=time.perf_counter_ns(); runner.release('d'); pool.release('d'); sync(device)
    intervals=[(b-a)/1e6 for a,b in zip(delivery,delivery[1:])]
    return dict(prompt_tokens=prompt_len,output_tokens=len(req.output_ids),ttft_ms=first_ms,
                tpot_ms=((delivery[-1]-delivery[0])/1e6/(len(delivery)-1)) if len(delivery)>1 else None,
                itl_ms=intervals,itl_p95=percentile(intervals,.95),e2e_ms=(end-start)/1e6,
                token_throughput=(len(req.output_ids)-1)/((end-start)/1e9),
                allocated_bytes=int(torch.npu.memory_allocated(device)) if str(device).startswith('npu') else None)


def batch_decode(model,device,concurrency,prompt_len=64,output_len=65,capacity=512):
    import torch
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.kv_cache import SlotPool
    from minideepinfer.engine import Request,Step
    from minideepinfer.planning import plan_step
    runner=ModelRunner(model,capacity); pool=SlotPool(capacity); requests=[]; steps=[]
    for i in range(concurrency):
        rid=f'b{i}'; prompt=tuple(range(2+i,2+i+prompt_len)); slots=pool.reserve(rid,prompt_len+output_len-1)
        requests.append((Request(rid,prompt,output_len,None),slots)); steps.append(Step(rid,'prefill',prompt,tuple(range(prompt_len)),slots[:prompt_len],slots[:prompt_len]))
    sync(device); start=time.perf_counter_ns(); logits=runner.forward_batch(tuple(steps)); sync(device)
    deliveries={};
    for (req,_),rows in zip(requests,logits):
        token=int(rows[-1].argmax().item()); req.output_ids.append(token); req.num_cached_tokens=prompt_len; deliveries[req.request_id]=[time.perf_counter_ns()]
    for _ in range(output_len-1):
        decode_steps=tuple(plan_step(req,slots,req.num_cached_tokens,1,req.output_ids[-1]) for req,slots in requests)
        tokens=runner.run_batch(decode_steps); stamp=time.perf_counter_ns()
        for (req,_),token in zip(requests,tokens):
            req.num_cached_tokens+=1; req.output_ids.append(token); deliveries[req.request_id].append(stamp)
    end=time.perf_counter_ns()
    rows=[]
    for req,_ in requests:
        times=deliveries[req.request_id]; gaps=[(b-a)/1e6 for a,b in zip(times,times[1:])]
        rows.append(dict(request_id=req.request_id,ttft_ms=(times[0]-start)/1e6,tpot_ms=(times[-1]-times[0])/1e6/(len(times)-1),itl_p95=percentile(gaps,.95),max_itl=max(gaps)))
        runner.release(req.request_id); pool.release(req.request_id)
    sync(device)
    return dict(concurrency=concurrency,prompt_tokens=prompt_len,output_tokens=output_len,elapsed_ms=(end-start)/1e6,
                token_throughput=concurrency*(output_len-1)/((end-start)/1e9),requests=rows,
                batch_size=concurrency,allocated_bytes=int(torch.npu.memory_allocated(device)) if str(device).startswith('npu') else None)


def run(model_dir,device='npu:0',repeats=3,output=None):
    import torch
    from transformers import AutoTokenizer
    from minideepinfer.model_runner import ModelRunner
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=ModelRunner.from_pretrained(model_dir,device,torch.float32,512).model
    cases={'prefill':[],'decode':[],'batch':[]}
    for repeat in range(repeats):
        order=('prefill','decode','batch') if repeat%2==0 else ('batch','decode','prefill')
        for kind in order:
            if kind=='prefill':
                for length in (32,128,256):
                    cases[kind].append(dict(repeat=repeat,**single_prefill(model,device,length,512)))
            elif kind=='decode': cases[kind].append(dict(repeat=repeat,**single_decode(model,device)))
            else:
                for concurrency in (1,2,3): cases[kind].append(dict(repeat=repeat,**batch_decode(model,device,concurrency)))
    report=dict(prof_id='PROF-002',model=Path(model_dir).name,device=device,dtype='float32',eos_disabled=True,
                repeats=repeats,cases=cases,execution_passed=True,quality_passed=None,
                source_sha256={name:hashlib.sha256((Path(__file__).parents[1]/name).read_bytes()).hexdigest() for name in ('minideepinfer/model_runner.py','minideepinfer/planning.py','minideepinfer/batch_engine.py','benchmarks/prof_baseline.py')})
    if output:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--device',default='npu:0');p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.model,a.device,a.repeats,a.output)))
