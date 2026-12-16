"""Paired LongBench v1 evaluation. No network access or model changes."""
import argparse
import hashlib
import importlib.util
import json
import ctypes
import platform
import re
import time
from pathlib import Path
from zipfile import ZipFile

VERSION = '2e00731f8d0bff23dc4325161044d0ed8af94c1e'
OFFICIAL = {'metrics.py': 'e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323',
            'config/dataset2prompt.json': '56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30',
            'config/dataset2maxlen.json': '72966b3c0933e214591637fb085798c5e687ebff4ddaab5d99bbc31120532022'}
FORMATS = ('fp32', 'int8_head', 'int8_group')
REPORT = Path('docs/new_job/public_benchmarks/bench-004')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def official(inputs):
    root = inputs / ('LongBench-' + VERSION) / 'LongBench'
    for name, sha in OFFICIAL.items():
        if digest(root/name) != sha:
            raise ValueError('unexpected official file: ' + name)
    spec = importlib.util.spec_from_file_location('lb_metrics', root/'metrics.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    functions = dict(passage_retrieval_en=metrics.retrieval_score,
                     passage_retrieval_zh=metrics.retrieval_zh_score,
                     multifieldqa_en=metrics.qa_f1_score, multifieldqa_zh=metrics.qa_f1_zh_score,
                     lcc=metrics.code_sim_score)
    return (functions, json.loads((root/'config/dataset2prompt.json').read_text()),
            json.loads((root/'config/dataset2maxlen.json').read_text()))


def middle(ids, limit):
    if limit < 2 or limit % 2:
        raise ValueError('use a positive even prompt budget')
    return ids if len(ids) <= limit else ids[:limit//2] + ids[-(limit//2):]


def evidence(row, text, offsets, limit):
    if len(offsets) <= limit:
        return 'untruncated'
    left, right = offsets[limit//2-1][1], offsets[-(limit//2)][0]
    context = row['context']
    start = text.index(context)
    if row['dataset'].startswith('passage_retrieval'):
        labels = list(re.finditer(r'(?m)^(?:Paragraph \d+|段落\d+)[:：]', context))
        for i, label in enumerate(labels):
            if label[0][:-1] in row['answers']:
                lo = start + label.start()
                hi = start + (labels[i+1].start() if i+1 < len(labels) else len(context))
                if hi <= left or lo >= right:
                    return 'paragraph_kept'
                return 'paragraph_removed' if left <= lo and hi <= right else 'paragraph_partial'
    elif row['dataset'].startswith('multifieldqa'):
        prefix = context[:max(0,left-start)]
        suffix = context[max(0,right-start):]
        if any(a and (a in prefix or a in suffix) for a in row['answers']):
            return 'literal_kept'
        if any(a and a in context for a in row['answers']):
            return 'literal_removed'
    return 'unknown'


def samples(inputs, tasks, count):
    manifest = json.loads((REPORT/'longbench-v1-manifest.json').read_text())
    if digest(inputs/'data.zip') != manifest['archive_sha256']:
        raise ValueError('unexpected data.zip')
    seen = set()
    with ZipFile(inputs/'data.zip') as z:
        for task in tasks:
            meta = manifest['tasks'][task]
            raw = z.read(meta['file'])
            if hashlib.sha256(raw).hexdigest() != meta['file_sha256'] or not 1 <= count <= len(meta['selected']):
                raise ValueError(task)
            lines = raw.splitlines()
            for item in meta['selected'][:count]:
                row = json.loads(lines[item['index']])
                key = task, row['_id']
                if key in seen or key != (row['dataset'], item['id']) or row['answers'] != item['answers']:
                    raise ValueError('invalid sample identity')
                seen.add(key)
                yield row


def infer(model, fmt, ids, limit, eos, reference):
    import torch
    from minideepinfer.engine import Step
    from minideepinfer.model_runner import ModelRunner
    device = next(model.parameters()).device
    npu = device.type == 'npu'
    if npu:
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
    capacity = len(ids)+limit-1
    if capacity > model.config.max_position_embeddings:
        raise ValueError('model context exceeded')
    runner = ModelRunner(model, capacity, kv_format=fmt, group_size=32)
    slots = tuple(range(capacity))
    output = []
    cache = runner.cache
    try:
        started = time.perf_counter()
        for i in range(0,len(ids),512):
            end = min(i+512,len(ids))
            step = Step('lb','prefill',tuple(ids[i:end]),slots[i:end],slots[i:end],slots[:end],end==len(ids))
            scores = runner.forward_batch((step,))[0][-1].clone()
        first = scores.float().cpu()
        if npu:
            runner.synchronize()
        prefill = time.perf_counter()-started
        begin = time.perf_counter()
        for k in range(limit):
            token = int(scores.argmax())
            output.append(token)
            if token == eos or k+1 == limit:
                break
            pos = len(ids)+k
            step = Step('lb','decode',(token,),(pos,),(pos,),slots[:pos+1])
            scores = runner.forward_batch((step,))[0][-1]
        runner.synchronize()
        decode = time.perf_counter()-begin
        linear = sum(t.numel()*t.element_size() for pair in cache.linear_states.values() for t in pair)
        kv = cache.memory_bytes()
        data = sum(t.numel()*t.element_size() for t in (cache.keys,cache.values))
        row = dict(tokens=output, finish='eos' if token==eos else 'length', capacity=capacity,
                   kv_bytes=kv, scale_bytes=kv-data, linear_bytes=linear, total_cache_bytes=kv+linear,
                   prefill_s=prefill, decode_s=decode, decode_ms_per_token=decode*1000/len(output),
                   peak_allocated=torch.npu.max_memory_allocated(device) if npu else None,
                   peak_reserved=torch.npu.max_memory_reserved(device) if npu else None)
        if not torch.isfinite(first).all():
            raise ValueError('non-finite prefix logits')
        if reference is not None:
            p, q = [a.double().log_softmax(0) for a in (reference,first)]
            delta = (first-reference).abs()
            row.update(max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                       kl_nats=(p.exp()*(p-q)).sum().item(), top1=int(first.argmax())==int(reference.argmax()))
    finally:
        runner.release('lb')
    if runner._prefixes or cache.linear_states:
        raise RuntimeError('incomplete cleanup')
    return row, first


def run(args):
    import torch
    import transformers
    from minideepinfer.model_runner import ModelRunner
    if args.device == 'npu:0':
        import torch_npu
        if torch.npu.device_count() != 1:
            raise RuntimeError('expected one NPU')
        torch.npu.init()
        physical = ctypes.c_int(-1)
        rc = ctypes.CDLL('libascendcl.so').aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(physical))
        if rc or physical.value != 8:
            raise RuntimeError('logical NPU 0 does not map to physical 8')
    functions, prompts, limits = official(args.inputs)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    files = [Path(__file__), REPORT/'longbench-v1-manifest.json', args.model/'config.json',
             args.model/'tokenizer.json', args.model/'chat_template.jinja', *args.model.glob('*.safetensors'),
             *[Path('minideepinfer')/p for p in ('tensor_cache.py','kv_group.py','hybrid_cache.py',
                                                'model_runner.py','models/qwen3_5.py')]]
    config = dict(version=VERSION, official=OFFICIAL, hashes={p.name:digest(p) for p in files},
                  device=args.device, budget=args.budget, tasks=args.tasks, torch=torch.__version__,
                  transformers=transformers.__version__, python=platform.python_version(),
                  threads=torch.get_num_threads(), commit=args.commit, group_size=32, chunk=512)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('different run configuration')
    path.write_text(json.dumps(config,indent=2)+'\n')
    model = ModelRunner.from_pretrained(args.model,args.device,torch.float32,1).model
    start = time.monotonic()
    for i,row in enumerate(samples(args.inputs,args.tasks,args.samples)):
        task = row['dataset']
        path = args.out/(task+'-'+row['_id']+'.json')
        text = prompts[task].format(**row)
        encoded = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        raw = encoded['input_ids']
        ids = middle(raw,args.budget)
        if task != 'lcc':
            content = tokenizer.decode(ids,skip_special_tokens=True) if len(ids)<len(raw) else text
            chat = tokenizer.apply_chat_template([dict(role='user',content=content)], tokenize=False,
                                                 add_generation_prompt=True,enable_thinking=False)
            ids = tokenizer.encode(chat,add_special_tokens=False)
        result = dict(task=task,id=row['_id'],original=len(raw),input_tokens=len(ids),limit=limits[task],
                      dropped=max(0,len(raw)-args.budget), evidence=evidence(row,text,encoded['offset_mapping'],args.budget),
                      input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), modes={})
        if path.exists():
            prior = json.loads(path.read_text())
            if (any(prior.get(k) != v for k,v in result.items() if k != 'modes')
                    or set(prior['modes']) != set(FORMATS)):
                raise ValueError(f'incompatible checkpoint: {path}')
            continue
        ref = None
        for fmt in (FORMATS if i%2==0 else ('fp32','int8_group','int8_head')):
            record, first = infer(model,fmt,ids,limits[task],tokenizer.eos_token_id,ref)
            if fmt == 'fp32':
                ref = first
            pred = tokenizer.decode(record['tokens'],skip_special_tokens=True)
            score = max(functions[task](pred,a,all_classes=row['all_classes']) for a in row['answers'])
            record.update(pred=pred,score=score,delta=score-result['modes'].get('fp32',{'score':score})['score'])
            result['modes'][fmt] = record
        tmp = path.with_suffix('.partial')
        tmp.write_text(json.dumps(result,ensure_ascii=False)+'\n')
        tmp.replace(path)
        print(i+1,task,round(time.monotonic()-start,1),[result['modes'][k]['score'] for k in FORMATS],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('/outputs/inputs'))
    p.add_argument('--model',type=Path,default=Path('/model'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--commit',required=True)
    p.add_argument('--tasks',nargs='+',default=['passage_retrieval_zh','multifieldqa_zh'])
    p.add_argument('--samples',type=int,default=20)
    p.add_argument('--budget',type=int,default=6144)
    p.add_argument('--device',choices=['cpu','npu:0'],default='npu:0')
    run(p.parse_args())
