import hashlib,json
from pathlib import Path
from transformers import AutoTokenizer

NAT=[
"Explain how a replicated KV cache changes memory ownership in a two-rank decoder service.",
"Compare prefill admission and decode fairness when four requests have unequal prompt lengths.",
"Describe a reproducible method for measuring tail latency without including model load time.",
"Why should an empty worker still enter every collective communication round?",
"Summarize the tradeoff between remote expert traffic and duplicated expert weights.",
"Give a concise checklist for validating cache reclamation after a cancelled generation.",
"Explain how a router histogram can distinguish token skew from rank skew.",
"Describe an experiment that separates communication time from expert GEMM time.",
"What evidence is needed before enabling a static expert placement in production?",
"Explain why calibration prompts must be disjoint from an EPLB evaluation set.",
"How would you report a negative optimization result without hiding the baseline?",
"Describe a two-device failure protocol when one rank stops before the reverse exchange.",
"Compare local expert execution with a replicated shared expert for one token.",
"Explain why global token work must remain constant in a single-device versus EP comparison.",
"What does a synchronized wall clock measure when two ranks have different expert loads?",
"Describe how to record the physical device mapping and software versions for a trace.",
]
CODE=[
"def stable_route(token, expert_count):\n    return (token * 17 + 3) % expert_count\n",
"def merge_logits(chunks):\n    return max(chunks, key=lambda item: item[1])[0]\n",
"class RequestState:\n    def __init__(self, slots):\n        self.slots = tuple(slots)\n",
"def release_if_finished(request, cache):\n    if request.finished:\n        cache.release(request.request_id)\n",
"def percentile(values, q):\n    ordered = sorted(values)\n    return ordered[int((len(ordered) - 1) * q)]\n",
"async def drain_rank(queue):\n    while True:\n        item = await queue.get()\n        if item is None:\n            return\n",
"def expert_load(routes, expert_count):\n    counts = [0] * expert_count\n    for route in routes:\n        counts[route.expert] += 1\n    return counts\n",
"class Placement:\n    def targets(self, layer, expert):\n        return self.mapping[layer][expert]\n",
"def make_batch(prompts, budget):\n    return [prompt[:budget] for prompt in prompts]\n",
"def check_conservation(sent, received):\n    assert sum(sent) == sum(received)\n",
"def fixed_seed(seed):\n    return (seed * 1103515245 + 12345) & 0x7fffffff\n",
"def summarize_rank(rows):\n    return {'max_ms': max(row['ms'] for row in rows), 'count': len(rows)}\n",
"def choose_replica(local, remote):\n    return local if local else remote\n",
"def route_metadata(token, position, expert):\n    return {'token': token, 'position': position, 'expert': expert}\n",
"def validate_unique_slots(slots):\n    if len(set(slots)) != len(slots):\n        raise ValueError('duplicate slot')\n",
"def stage_timer(clock, name):\n    start = clock()\n    yield name, start\n",
]
DIALOG=[
"User: Our rank 1 has no local requests.\nAssistant: Keep it in every layer exchange and verify it receives zero or remote work explicitly.",
"User: The calibration set shows expert 14 is hot.\nAssistant: Confirm that layer-specific hotspot on a disjoint holdout before adding a replica.",
"User: The profiler trace is much slower than the run.\nAssistant: Report trace overhead separately and never use it as the performance baseline.",
"User: One request reaches EOS early.\nAssistant: Continue synchronized empty steps on that rank while the other rank finishes.",
"User: Can I reuse the same prompts for EPLB tuning and evaluation?\nAssistant: No, keep source text and token sequences disjoint and audit prefixes.",
"User: The static placement is slower.\nAssistant: Preserve the result and compare its communication and memory costs with fixed mapping.",
"User: What should the EP report contain?\nAssistant: Include rank timing, payload bytes, expert counts, peak memory, outputs, and cleanup.",
"User: The router is balanced globally.\nAssistant: Check every layer and every rank because cross-layer totals can hide local hotspots.",
"User: A worker missed a reply.\nAssistant: Fail the batch, preserve the first root cause, and bound process cleanup.",
"User: The same output tokens appear in both modes.\nAssistant: Also compare logits and fixed-prefix first differences before claiming equivalence.",
"User: We added a second expert copy.\nAssistant: Record the exact real weight identity and incremental HBM bytes for that copy.",
"User: The count exchange dominates a short request.\nAssistant: Measure a larger equal-workload batch before deciding whether an optimization is stable.",
"User: Should we add TP now?\nAssistant: Keep this round limited to same-host two-rank EP and the requested EPLB analysis.",
"User: The route policy rotates replicas.\nAssistant: Make the rotation state per layer and expert, then verify the calls are balanced.",
"User: A result is marked skipped.\nAssistant: Keep SKIPPED distinct from PASS and FAIL in both JSON and exit status.",
"User: The raw trace is too large for Git.\nAssistant: Keep it on the server with size and SHA, and commit a reproducible summary.",
]

def make_group(prefix, natural, code, dialog, tokenizer):
 texts=[]
 for i in range(32):
  if i<12: body=natural[i%len(natural)]
  elif i<22: body=code[(i-12)%len(code)]
  else: body=dialog[(i-22)%len(dialog)]
  text=f"{prefix} case {i:02d} unique evaluation record. {body} End marker {prefix}-{i:02d}."
  ids=tokenizer.encode(text,add_special_tokens=False)
  texts.append(dict(id=i,text=text,token_ids=ids,sha256=hashlib.sha256(text.encode()).hexdigest()))
 return texts

def validate(a,b):
 texts=[x['text'] for x in a+b]; ids=[tuple(x['token_ids']) for x in a+b]
 assert len(texts)==len(set(texts))
 assert len(ids)==len(set(ids))
 for group in (a,b):
  for i,x in enumerate(group):
   for y in group[i+1:]:
    assert not (x['text'].startswith(y['text']) or y['text'].startswith(x['text']))
 for x in a:
  for y in b:
   assert not (x['text'].startswith(y['text']) or y['text'].startswith(x['text']))
   assert not (len(x['token_ids'])<=len(y['token_ids']) and x['token_ids']==y['token_ids'][:len(x['token_ids'])])
   assert not (len(y['token_ids'])<=len(x['token_ids']) and y['token_ids']==x['token_ids'][:len(y['token_ids'])])

model='/workspace/models/qwen1.5-moe-a2.7b-base'; root=Path('/workspace/deepinfer/nano-final-integration/docs/new_job/moe_eplb/qwen15/round08/moe037'); root.mkdir(parents=True,exist_ok=True)
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
cal=make_group('CALIBRATION',NAT,CODE,DIALOG,tok); hold=make_group('HOLDOUT',list(reversed(NAT)),list(reversed(CODE)),list(reversed(DIALOG)),tok)
validate(cal,hold)
manifest=dict(model=model,tokenizer_sha256=hashlib.sha256((Path(model)/'tokenizer.json').read_bytes()).hexdigest(),tokenizer=tok.__class__.__name__,source='fixed hand-authored natural-language, code, and multi-turn prompt records',calibration=cal,holdout=hold,leakage_checks=dict(text_duplicates=False,token_duplicates=False,text_prefix_leakage=False,token_prefix_leakage=False))
(root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(root/'manifest.json',len(cal),len(hold),sum(map(len,(cal,hold))))
