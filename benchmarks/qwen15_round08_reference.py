import argparse,json
from pathlib import Path
import torch
from minideepinfer import Engine, BatchEngine
from minideepinfer.model_runner import ModelRunner

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 m=json.loads(a.manifest.read_text()); prompts={str(x['id']):x['token_ids'] for x in m['holdout']}; runner=ModelRunner.from_pretrained(a.model,'npu:0',torch.bfloat16,2048); expected={}
 keys=list(prompts)
 for start in (0,16):
  r=ModelRunner(runner.model,2048); e=BatchEngine(r,2048,16,1024,True)
  requests=[(key,e.submit(prompts[key],16,None)) for key in keys[start:start+16]]
  list(e.run())
  assert e.cache.free_count==2048 and not r._prefixes
  for key,req in requests: expected[key]=list(req.output_ids)
 torch.save({'prompts':prompts,'expected_sequences':expected},a.output)
 print(json.dumps({'prompts':len(prompts),'output':str(a.output)}))
if __name__=='__main__':main()
