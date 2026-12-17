"""Single-request FP32 compute, identical forced inputs, synchronized delivery."""
import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch_npu
from transformers import AutoTokenizer
from minideepinfer.model_runner import ModelRunner
from minideepinfer.engine import Step
from .longbench_kv import FORMATS, digest


def check_device():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    physical = ctypes.c_int(-1)
    assert ctypes.CDLL('libascendcl.so').aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(physical)) == 0
    assert physical.value == 8
    return torch.npu.mem_get_info()


def memory():
    return dict(allocated=torch.npu.memory_allocated(), reserved=torch.npu.memory_reserved(),
                peak_allocated=torch.npu.max_memory_allocated(), peak_reserved=torch.npu.max_memory_reserved())


@torch.inference_mode()
def trial(model, fmt, prompt, forced, diagnostic):
    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    baseline = memory()
    capacity = len(prompt)+len(forced)
    runner = ModelRunner(model, capacity, kv_format=fmt, group_size=32)
    slots = tuple(range(capacity))
    cache = runner.cache
    timings = []
    logits = []
    selected = []
    phases = {'read':0., 'write':0.}
    if diagnostic:
        for name in phases:
            method = getattr(cache, name)
            def timed(*args, method=method, name=name):
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                value = method(*args)
                torch.npu.synchronize()
                phases[name] += (time.perf_counter_ns()-start)/1e6
                return value
            setattr(cache, name, timed)
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    try:
        for i in range(0,len(prompt),128):
            end = min(i+128,len(prompt))
            step = Step('kv','prefill',prompt[i:end],slots[i:end],slots[i:end],slots[:end],end==len(prompt))
            last = runner.forward_batch((step,))[0][-1]
        for pos in range(len(forced)+1):
            if pos:
                i = len(prompt)+pos-1
                step = Step('kv','decode',forced[pos-1:pos],(i,),(i,),slots[:i+1])
                last = runner.forward_batch((step,))[0][-1]
            selected.append(int(last.argmax().item()))
            if diagnostic:
                logits.append(last.float().cpu())
            torch.npu.synchronize()
            now = time.perf_counter_ns()
            timings.append((now-start)/1e6)
            start = now
        mem = memory()
        kv = cache.memory_bytes()
        data = sum(t.numel()*t.element_size() for t in (cache.keys,cache.values))
        linear = sum(t.numel()*t.element_size() for pair in cache.linear_states.values() for t in pair)
    finally:
        runner.release('kv')
        if diagnostic:
            for name in phases:
                delattr(cache,name)
    assert not cache.linear_states and not runner._prefixes
    return dict(ttft_ms=timings[0],itl_ms=timings[1:],tpot_ms=sum(timings[1:])/len(forced),
                decode_tps=1000*len(forced)/sum(timings[1:]), outputs=selected,
                model_baseline=baseline, memory=mem, incremental_peak_allocated=mem['peak_allocated']-baseline['allocated'],
                incremental_peak_reserved=mem['peak_reserved']-baseline['reserved'], kv_data=data,scale=kv-data,
                linear=linear,total_cache=kv+linear,cache_sync_ms=phases if diagnostic else None), logits


def run(model_dir, n):
    info = check_device()
    tok = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model = ModelRunner.from_pretrained(model_dir,'npu:0',torch.float32,1).model
    ids = tuple(tok.encode('The cache stores projected keys and values. ',add_special_tokens=False))
    sequence = (ids*((n+32)//len(ids)+1))[:n+32]
    def measure(fmt, diagnostic=False):
        return trial(model,fmt,sequence[:n],sequence[n:],diagnostic)
    warm = {}
    for fmt in FORMATS:
        warm[fmt] = []
        for _ in range(6):
            r,_ = measure(fmt)
            elapsed = r['ttft_ms']+sum(r['itl_ms'])
            warm[fmt].append(elapsed)
            if len(warm[fmt])>=2 and abs(elapsed/warm[fmt][-2]-1)<.05:
                break
    rows = []
    for i in range(3):
        for fmt in FORMATS[i:]+FORMATS[:i]:
            row,_ = measure(fmt)
            rows.append(dict(row,fmt=fmt,repeat=i))
    diagnostic = {}
    for fmt in FORMATS:
        row,logits = measure(fmt,True)
        actual = torch.stack(logits).double()
        assert torch.isfinite(actual).all()
        if fmt=='fp32':
            ref = actual
        p,q = ref.log_softmax(-1),actual.log_softmax(-1)
        diagnostic[fmt] = dict(cache_sync_ms=row['cache_sync_ms'],max_abs=(actual-ref).abs().max().item(),
                               mean_abs=(actual-ref).abs().mean().item(), mean_kl=(p.exp()*(p-q)).sum(-1).mean().item(),
                               top1_matches=(actual.argmax(-1)==ref.argmax(-1)).sum().item(),positions=len(actual))
    return dict(context=n,capacity=n+32,physical=8,logical=0,free_total_preflight=info,torch=torch.__version__,
                torch_npu=torch_npu.__version__,python=platform.python_version(), command=sys.argv,
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                dirty=subprocess.check_output(['git','status','--porcelain'],text=True),
                model_sha256=digest(next(model_dir.glob('*.safetensors'))),
                input_sha256=hashlib.sha256(json.dumps(sequence).encode()).hexdigest(),
                warmup_ms=warm,rows=rows,diagnostic=diagnostic)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context',type=int,choices=(512,2048),required=True)
    parser.add_argument('--model',type=Path,default=Path('/home/daizijian/shared_models/Qwen3.5-0.8B'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.model,args.context)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(args.context, [(f,median(r['decode_tps'] for r in result['rows'] if r['fmt']==f)) for f in FORMATS])
