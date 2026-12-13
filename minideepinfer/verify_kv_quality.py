"""FP32-prefix comparisons and same-format two-device KV continuation."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
import hashlib
import platform

from .benchmark_kv_long import generate
from .engine import Request, Step
from .kv_cache import SlotPool
from .model_runner import ModelRunner
from .planning import plan_step
from .sampling import TemperatureSampler
from .pd_codec import encode_state, decode_state
from .pd_state import export_state, import_state, model_identity


PROMPTS = {
    'chinese': '请用两句话解释为什么冬天的白昼比夏天短。',
    'english': 'A train travels 90 kilometres in 45 minutes. Its average speed in kilometres per hour is',
    'code': 'def count_even(values):\n    """Return the number of even integers."""\n    return',
    'retrieval': '\n'.join(f'Archive entry {i} has reference {i * 71 + 37}.' for i in range(96))
                 + '\nArchive entry 57 has reference',
    'retrieval2': '\n'.join(f'Archive entry {i} has reference {i * 71 + 37}.' for i in range(96))
                  + '\nArchive entry 12 has reference',
}
EXPECTED = {'retrieval': '4084', 'retrieval2': '889'}
KNOWN_LIMITATION = {
    'question_form_retrieval': '问答式检索在 8 token 限额下 FP32 与 INT8 都未命中；不是量化导致的差异',
}


def sample_generate(model, prompt, steps, capacity, fmt, sampler):
    runner = ModelRunner(model, capacity, kv_format=fmt)
    pool = SlotPool(capacity)
    slots = pool.reserve('sample', len(prompt) + steps - 1)
    request = Request('sample', prompt, steps, None)
    try:
        start = 0
        logits = None
        while start < len(prompt):
            step = plan_step(request, slots, start, min(32, len(prompt) - start))
            row = runner.forward_batch((step,))[0]
            request.num_cached_tokens += len(step.input_ids)
            if step.is_last_prompt_chunk:
                logits = row[-1].float().cpu()
            start = request.num_cached_tokens
        request.output_ids.append(sampler.sample(logits))
        while len(request.output_ids) < steps:
            step = plan_step(request, slots, request.num_cached_tokens, 1, request.output_ids[-1])
            row = runner.forward_batch((step,))[0]
            request.num_cached_tokens += 1
            request.output_ids.append(sampler.sample(row[-1].float().cpu()))
        return list(request.output_ids)
    finally:
        runner.release('sample')
        pool.release('sample')


def forward(runner, tokens, slots, start):
    end = start + len(tokens)
    step = Step('q', 'decode' if start else 'prefill', tuple(tokens), tuple(range(start, end)),
                slots[start:end], slots[:end])
    return runner.forward_batch((step,))[0][-1].float().cpu()


def run(model, p_device, d_device, steps=16):
    if steps < 2 or p_device == d_device:
        raise ValueError('use two devices and at least two positions')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    p_model, d_model = [ModelRunner.from_pretrained(model, device, torch.float32, 1).model
                        for device in (p_device, d_device)]
    identity = model_identity(model)
    report = dict(model_id=identity, devices=[p_device, d_device], compute_dtype='float32',
                  generation='greedy', positions_per_prompt=steps, prompt_count=len(PROMPTS),
                  python=platform.python_version(), torch=torch.__version__,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                 for name in ('verify_kv_quality.py','model_runner.py','tensor_cache.py','kv_group.py','pd_state.py','pd_codec.py')},
                  thresholds=dict(max_abs=1.0, max_kl_nats=0.02, handoff_atol=1e-4, handoff_rtol=2e-4),
                  seeds=[2026], sampling=dict(temperature=0.7, top_k=20, top_p=0.9,
                                               status='measured', cases=[]),
                  task_quality=dict(status='not_run', metrics={}), known_limitations=KNOWN_LIMITATION,
                  quality_passed=None, cases=[])
    for category, text in PROMPTS.items():
        prompt = tuple(tokenizer.encode(text, add_special_tokens=False))
        n = len(prompt)
        cap = n + steps
        slots = tuple(range(cap))
        other = slots[::-1]
        reference_free = generate(p_model, prompt, steps, cap, 'fp32', 32)
        reference_text = tokenizer.decode(reference_free['tokens'])
        reference_answer = EXPECTED.get(category)
        reference_answer_present = reference_answer is not None and reference_answer in reference_text
        ref = ModelRunner(p_model, cap)
        reference = []
        for i in range(steps):
            tokens = (reference[-1].argmax().item(),) if i else prompt
            reference.append(forward(ref, tokens, slots, n+i-1 if i else 0))
        ref.release('q')
        greedy = [row.argmax().item() for row in reference]
        for fmt in ('int8_head', 'int8_group'):
            p, d = [ModelRunner(m, cap, kv_format=fmt) for m in (p_model, d_model)]
            positions = []
            handoff = []
            for i, baseline in enumerate(reference):
                tokens = (greedy[i-1],) if i else prompt
                logits = forward(p, tokens, slots, n+i-1 if i else 0)
                if i == 0:
                    state = export_state(p, 'q', slots, model_id=identity, prompt_len=n,
                                         max_new_tokens=steps, eos_token_id=None, first_token=greedy[0])
                    packet = encode_state(state)
                    import_state(d, decode_state(packet), 'q', other, model_id=identity, prompt_len=n)
                else:
                    received = forward(d, tokens, other, n+i-1)
                    handoff.append(dict(max_abs=float((received-logits).abs().max()),
                                        close=torch.allclose(received, logits, atol=1e-4, rtol=2e-4),
                                        same_token=received.argmax().item() == logits.argmax().item()))
                logp, logq = [x.double().log_softmax(0) for x in (baseline, logits)]
                delta = (baseline-logits).abs()
                positions.append(dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                                      kl_nats=float((logp.exp()*(logp-logq)).sum()),
                                      same_top1=greedy[i] == logits.argmax().item()))
            for runner in (p, d):
                runner.release('q')
            free = generate(p_model, prompt, steps, cap, fmt, 32)
            text_out = tokenizer.decode(free['tokens'])
            expected_text = EXPECTED.get(category)
            answer_present = expected_text is not None and expected_text in text_out
            report['cases'].append(dict(category=category, prompt=text, prompt_tokens=n, format=fmt,
                                        positions=positions, handoff=handoff, payload_bytes=len(packet['payload']),
                                        reference_tokens=greedy, free_tokens=free['tokens'], finish=free['finish'],
                                        generated_text=text_out, expected_answer=expected_text,
                                        answer_present=answer_present,
                                        reference_generated_text=reference_text,
                                        reference_answer_present=reference_answer_present,
                                        answer_parity=answer_present == reference_answer_present,
                                        first_divergence=next((i for i,(a,b) in enumerate(zip(greedy,free['tokens']))
                                                               if a != b), None)))
    cases = report['cases']
    evaluated = [c for c in cases if c['expected_answer'] is not None]
    failures = [dict(category=c['category'], format=c['format'], expected=c['expected_answer'],
                     generated_text=c['generated_text']) for c in evaluated if not c['answer_present']]
    reference_failures = [dict(category=c['category'], expected=c['expected_answer'],
                               generated_text=c['reference_generated_text']) for c in evaluated
                          if not c['reference_answer_present']]
    parity_failures = [dict(category=c['category'], format=c['format']) for c in evaluated
                       if not c['answer_parity']]
    quality_status = 'failed' if failures else 'passed'
    report['task_quality'] = dict(status=quality_status, evaluated_samples=len(evaluated),
                                  failures=failures, reference_failures=reference_failures,
                                  quantization_parity_failures=parity_failures,
                                  failure_codes=sorted({c['category'] for c in failures}),
                                  metrics={'answer_present_rate': (len(evaluated)-len(failures))/max(1,len(evaluated)),
                                           'quantization_answer_parity_rate': (len(evaluated)-len(parity_failures))/max(1,len(evaluated))})
    sampling_prompt = tuple(tokenizer.encode(PROMPTS['retrieval'], add_special_tokens=False))
    sampling_cap = len(sampling_prompt) + steps
    sampling_tokens = {}
    for fmt in ('fp32', 'int8_head', 'int8_group'):
        sampler = TemperatureSampler(.7, 2026, top_k=20, top_p=.9)
        sampling_tokens[fmt] = sample_generate(p_model, sampling_prompt, steps,
                                               sampling_cap, fmt, sampler)
    sampling_text = {fmt: tokenizer.decode(tokens) for fmt, tokens in sampling_tokens.items()}
    report['sampling']['cases'] = [dict(format=fmt, tokens=tokens, text=sampling_text[fmt],
                                        same_as_fp32=tokens == sampling_tokens['fp32'],
                                        first_divergence=next((i for i, (a, b) in enumerate(
                                            zip(tokens, sampling_tokens['fp32'])) if a != b), None))
                                   for fmt, tokens in sampling_tokens.items()]
    report['quality_status'] = quality_status
    report['execution_passed'] = all(c['finish']=='length' and len(c['free_tokens'])==steps for c in cases)
    report['logit_guardrail_passed'] = all(x['max_abs'] <= 1 and x['kl_nats'] <= .02 for c in cases for x in c['positions'])
    report['handoff_equivalence_passed'] = all(x['close'] and x['same_token'] for c in cases for x in c['handoff'])
    report['task_quality_passed'] = quality_status == 'passed'
    report['numerical_passed'] = report['logit_guardrail_passed']
    report['handoff_passed'] = report['handoff_equivalence_passed']
    report['quality_passed'] = report['task_quality_passed']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--p-device', default='npu:0')
    parser.add_argument('--d-device', default='npu:1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.p_device, args.d_device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print({k:v for k,v in result.items() if k.endswith('_passed')})
    raise SystemExit(int(not all(result[k] for k in ('execution_passed','numerical_passed','handoff_passed'))))
