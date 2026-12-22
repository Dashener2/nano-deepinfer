"""SLO-019 G0/G1 x 9 scheduler matrix, three calibration repeats."""
import json, os
from pathlib import Path
from benchmarks.bench_002c import drive_round
from benchmarks.bench_002d import workload
from benchmarks.bench_002f import run_trial

def main(output, model_dir, device='npu:1', repeats=3):
    import torch
    from minideepinfer.model_runner import ModelRunner
    torch.set_num_threads(1);model=ModelRunner.from_pretrained(model_dir,device,torch.float32,512).model
    modes=[('OFF',False,None),('FIFO',True,None),('cap1',True,1),('cap2',True,2),('cap4',True,4),('cap8',True,8),('cap16',True,16),('cap64',True,64),('Deadline',True,None)]
    rows=[]
    for gdn in ('G0','G1'):
      for name,chunked,cap in modes:
       for repeat in range(repeats):
        old=os.environ.get('QWEN35_GDN_BATCHED')
        if gdn=='G1':os.environ['QWEN35_GDN_BATCHED']='1'
        else:os.environ.pop('QWEN35_GDN_BATCHED',None)
        from minideepinfer.model_runner import ModelRunner
        runner=ModelRunner(model,512)
        policy='deadline' if name=='Deadline' else 'fifo'
        row=drive_round(runner,workload(3),capacity=512,max_num_seqs=3,token_budget=128,chunked_prefill=chunked,prefill_token_limit=cap,prefill_policy=policy)
        if old is None:os.environ.pop('QWEN35_GDN_BATCHED',None)
        else:os.environ['QWEN35_GDN_BATCHED']=old
        rows.append(dict(gdn=gdn,mode=name,repeat=repeat,p95=row['requests']['decode']['p95_itl_ms'],max_itl=row['requests']['decode']['max_itl_ms'],throughput=row['output_tokens_per_s'],partial=row['partial_chunk_sizes'],forward_calls=row['forward_calls'],outputs=row['outputs'],clean=row['clean'],lengths_ok=row['lengths_ok']))
       print(gdn,name,flush=True)
    data=dict(model=model_dir,device=device,repeats=repeats,rows=rows)
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--device',default='npu:1');p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();main(a.output,a.model,a.device,a.repeats)
