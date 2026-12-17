"""Replay the first two untruncated CPU cases per Chinese task on NPU 8."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from minideepinfer.model_runner import ModelRunner
from .kv_cost import check_device
from .longbench_kv import FORMATS, REPORT, official, samples, infer


def run(inputs, model_dir):
    check_device()
    cpu = {(r['task'], r['id']): r for r in map(json.loads, (REPORT/'results/samples-zh.jsonl').read_text().splitlines())}
    functions, prompts, limits = official(inputs)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = ModelRunner.from_pretrained(model_dir, 'npu:0', torch.float32, 1).model
    results = []
    for task in ('passage_retrieval_zh', 'multifieldqa_zh'):
        selected = [r for r in samples(inputs, [task], 20) if cpu[task,r['_id']]['evidence']=='untruncated'][:2]
        assert len(selected) == 2
        for row in selected:
            base = cpu[task,row['_id']]
            text = tokenizer.apply_chat_template([dict(role='user', content=prompts[task].format(**row))],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(text, add_special_tokens=False)
            assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == base['input_sha256']
            ref = None
            modes = {}
            for fmt in FORMATS:
                record, first = infer(model,fmt,ids,limits[task],tokenizer.eos_token_id,ref)
                if ref is None:
                    ref = first
                pred = tokenizer.decode(record['tokens'],skip_special_tokens=True)
                score = max(functions[task](pred,a,all_classes=row['all_classes']) for a in row['answers'])
                old = base['modes'][fmt]
                modes[fmt] = dict(record,pred=pred,score=score,cpu_score=old['score'],same_tokens=record['tokens']==old['tokens'])
            results.append(dict(task=task,id=row['_id'],input_sha256=base['input_sha256'],modes=modes))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.inputs,args.model),ensure_ascii=False,indent=2)+'\n')
