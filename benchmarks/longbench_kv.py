"""Small paired LongBench-v1 quality evaluation for FP32/head-INT8/group32 KV."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
import random
import re
from statistics import mean

FORMATS = ('fp32','int8_head','int8_group')
TASKS = ('passage_retrieval_en','passage_retrieval_zh','multifieldqa_en','multifieldqa_zh','lcc')

def normalize(text):
    return re.sub(r'\s+', ' ', str(text).strip().lower())

def answers(value):
    if isinstance(value, list): return [str(x) for x in value]
    try:
        parsed=ast.literal_eval(value)
        return [str(x) for x in parsed] if isinstance(parsed,list) else [str(parsed)]
    except Exception:
        return [str(value)]

def f1(pred, gold):
    p=normalize(pred).split(); g=normalize(gold).split()
    if not p or not g: return float(p==g)
    common={x:min(p.count(x),g.count(x)) for x in set(p)&set(g)}
    overlap=sum(common.values())
    if not overlap: return 0.0
    precision=overlap/len(p); recall=overlap/len(g)
    return 2*precision*recall/(precision+recall)


def edit_similarity(pred, gold):
    """Normalized character edit similarity used by LongBench code completion."""
    pred, gold = str(pred), str(gold)
    if not pred and not gold: return 1.0
    previous = list(range(len(gold)+1))
    for i, left in enumerate(pred, 1):
        current = [i]
        for j, right in enumerate(gold, 1):
            current.append(min(current[-1]+1, previous[j]+1,
                               previous[j-1]+(left != right)))
        previous = current
    return 1.0 - previous[-1] / max(len(pred), len(gold), 1)

def score(task, prediction, golds):
    pred=normalize(prediction)
    if task.startswith('passage_retrieval'):
        return max(float(normalize(gold) in pred) for gold in golds)
    if task.startswith('multifieldqa'):
        return max(f1(prediction,gold) for gold in golds)
    if task == 'lcc':
        return max(edit_similarity(prediction,gold) for gold in golds)
    return max(f1(prediction,gold) for gold in golds)

def middle_truncate(tokenizer, text, max_tokens):
    ids=tokenizer.encode(text,add_special_tokens=False)
    if len(ids)<=max_tokens: return text,dict(raw_tokens=len(ids),input_tokens=len(ids),truncated=False)
    left=max_tokens//2; right=max_tokens-left
    kept=ids[:left]+ids[-right:]
    return tokenizer.decode(kept,skip_special_tokens=True),dict(raw_tokens=len(ids),input_tokens=len(kept),truncated=True)

def prompt(task, context, question):
    if task.startswith('passage_retrieval'):
        return f'Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer with the exact answer phrase only.'
    if task.startswith('multifieldqa'):
        return f'Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer concisely using the context.'
    return f'Complete the code using the context.\n\nContext:\n{context}\n\nCode:\n{question}'

def load_samples(data_dir, tasks, samples, seed):
    rng=random.Random(seed); selected=[]
    for task in tasks:
        path=Path(data_dir)/(task+'.jsonl')
        rows=[json.loads(line) for line in path.open(encoding='utf-8')]
        rng.shuffle(rows)
        selected.extend(rows[:samples])
    return selected

def run(model, data_dir, tasks=TASKS, samples=20, seed=2026, max_input_tokens=4096,
        max_new_tokens=64, formats=FORMATS, device='npu:0', output=None):
    import torch
    from transformers import AutoTokenizer
    from minideepinfer.engine import Engine
    from minideepinfer.model_runner import ModelRunner
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    rows=load_samples(data_dir,tasks,samples,seed)
    prepared=[]
    for row in rows:
        context,meta=middle_truncate(tokenizer,row['context'],max_input_tokens)
        text=prompt(row['dataset'],context,row['input'])
        ids=tokenizer.encode(text,add_special_tokens=False)
        prepared.append(dict(id=row['_id'],task=row['dataset'],input=row['input'],answers=answers(row['answers']),
                             context_meta=meta,prompt_ids=ids,raw_length=row['length']))
    results=[]
    model_obj=None
    for fmt in formats:
        if model_obj is None:
            model_obj=ModelRunner.from_pretrained(model,device,torch.float32,max_input_tokens+max_new_tokens).model
        for item in prepared:
            runner=ModelRunner(model_obj,max_input_tokens+max_new_tokens,kv_format=fmt)
            engine=Engine(runner,runner.cache.capacity)
            request=engine.submit(tuple(item['prompt_ids']),max_new_tokens,tokenizer.eos_token_id)
            for _ in engine.run(): pass
            prediction=tokenizer.decode(request.output_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            results.append(dict(id=item['id'],task=item['task'],format=fmt,prediction=prediction,
                                answers=item['answers'],score=score(item['task'],prediction,item['answers']),
                                output_tokens=len(request.output_ids),finish=request.finish_reason,
                                context_meta=item['context_meta'],raw_length=item['raw_length'],
                                cache_bytes=runner.cache.memory_bytes(),source_text_hash=hashlib.sha256(
                                    (' '.join(map(str,item['prompt_ids']))).encode()).hexdigest()))
            runner.release(request.request_id)
    grouped={}
    for row in results: grouped.setdefault(row['id'],[]).append(row)
    paired=[]
    for item in grouped.values():
        ref=next(x for x in item if x['format']=='fp32')
        paired.append(dict(id=ref['id'],task=ref['task'],scores={x['format']:x['score'] for x in item},
                          deltas={x['format']:x['score']-ref['score'] for x in item if x['format']!='fp32'},
                          truncation=ref['context_meta']['truncated']))
    report=dict(schema_version=1,benchmark='LongBench-v1-subset',model=Path(model).name,device=device,
                python=platform.python_version(),torch=torch.__version__,tasks=list(tasks),samples_per_task=samples,
                seed=seed,max_input_tokens=max_input_tokens,max_new_tokens=max_new_tokens,formats=list(formats),
                input_prompt='LongBench official input/context template adapted for local offline engine',
                truncation=dict(method='middle',count=sum(x['context_meta']['truncated'] for x in prepared),total=len(prepared)),
                results=results,paired=paired,execution_passed=all(x['finish']=='length' for x in results),
                quality_passed=None,source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                    for name in ('longbench_kv.py','../minideepinfer/model_runner.py','../minideepinfer/tensor_cache.py','../minideepinfer/kv_group.py')},
                dataset_sha256={task:hashlib.sha256((Path(data_dir)/(task+'.jsonl')).read_bytes()).hexdigest() for task in tasks})
    if output:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--tasks',default=','.join(TASKS));p.add_argument('--samples',type=int,default=20);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--max-input-tokens',type=int,default=4096);p.add_argument('--max-new-tokens',type=int,default=64)
    p.add_argument('--device',default='npu:0');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.model,a.data_dir,tuple(a.tasks.split(',')),a.samples,a.seed,a.max_input_tokens,a.max_new_tokens,device=a.device,output=a.output)
    print(json.dumps(dict(execution_passed=r['execution_passed'],truncation=r['truncation'])))
