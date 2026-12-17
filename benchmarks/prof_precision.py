"""Fixed-prefix cross-dtype logits and numerical validation for PROF-004."""
import argparse, hashlib, json, os, platform, subprocess, time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from minideepinfer.engine import Step
from minideepinfer.model_runner import ModelRunner

def run(model_dir, device, dtype_name, output, reference=None):
 dtype=getattr(torch,dtype_name)
 tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
 model=ModelRunner.from_pretrained(model_dir,device,dtype,512).model
 prompt=tuple(range(2,130)); runner=ModelRunner(model,512)
 step=Step('prefix','prefill',prompt,tuple(range(128)),tuple(range(128)),tuple(range(128)))
 start=time.perf_counter_ns(); logits=runner.forward_batch((step,))[0][-1].float().cpu()
 torch.npu.synchronize(device); elapsed=(time.perf_counter_ns()-start)/1e6
 finite=bool(torch.isfinite(logits).all().item()); row=dict(dtype=dtype_name,actual_weight_dtype=str(next(model.parameters()).dtype),cache_dtype=str(runner.cache.dtype),
     logits_finite=finite,device=device,prompt_tokens=128,elapsed_ms=elapsed,
     top1_token=int(logits.argmax()),logits_hash=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
     allocated_bytes=int(torch.npu.memory_allocated(device)),peak_bytes=int(torch.npu.max_memory_allocated(device)))
 if reference:
  ref=json.load(open(reference)); expected=torch.tensor(ref['logits'],dtype=torch.float32)
  delta=(logits-expected).abs(); row.update(reference_dtype=ref['dtype'],max_abs=float(delta.max()),mean_abs=float(delta.mean()),
       top1_agreement=int(logits.argmax()==expected.argmax()),relative_max=float((delta/(expected.abs()+1e-8)).max()))
 row['source_sha256']={name:hashlib.sha256((Path(__file__).parent.parent/name).read_bytes()).hexdigest() for name in ('minideepinfer/model_runner.py','minideepinfer/tensor_cache.py','benchmarks/prof_precision.py')}
 row['model_config_sha256']=hashlib.sha256((Path(model_dir)/'config.json').read_bytes()).hexdigest()
 row['logits']=logits.tolist()
 Path(output).parent.mkdir(parents=True,exist_ok=True); Path(output).write_text(json.dumps(row,indent=1)+'\n')
 return row

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--device',default='npu:0');p.add_argument('--dtype',choices=('float32','bfloat16','float16'),required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path);a=p.parse_args(); r=run(a.model,a.device,a.dtype,a.output,a.reference);print({k:r[k] for k in r if k not in ('logits','source_sha256')})
