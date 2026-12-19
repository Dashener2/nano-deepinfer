"""Calibrate once, then compare identical source batches across placements."""
import hashlib
import json
import os
import sys

import torch
from benchmarks.qwen15_freeze import ROOT, MODEL, sha
from benchmarks.qwen15_replay import setup, trace, expected, MANIFEST, GROUPS
from minideepinfer.batch_engine import BatchEngine
from minideepinfer.model_runner import ModelRunner
from minideepinfer.models.qwen2_moe import Qwen2MoeEPForCausalLM
from minideepinfer.moe_collective import launch

OUT = ROOT.parent / 'moe044'


def load(split):
    raw = (ROOT / f'{split}.json').read_bytes()
    assert sha(raw) == json.loads((ROOT / 'audit.json').read_text())[split]['sha256']
    return [row['ids'] for row in json.loads(raw)]


def write(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(data, sort_keys=True))


def digest(tensor):
    return sha(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())


def weights(model, placement):
    result = {}
    for i, layer in enumerate(model.model.layers):
        for key, ranks in placement[str(i)].items():
            if len(ranks) == 2:
                result[f'{i}/{key}'] = {name: digest(p) for name,p in layer.mlp.experts[key].named_parameters()}
    return result


def check_weights(a, b):
    if not a or a != b or any(len(row) != 3 for row in a.values()):
        raise ValueError('missing or inconsistent replica parameters')


@torch.inference_mode()
def batch(model, prompts, steps, counts=None, reference=None):
    runner = ModelRunner(model, 4096)
    engine = BatchEngine(runner, 4096, 16, 4096, False)
    requests = [engine.submit(p, steps, None) for p in prompts]
    data, hashes, predictions = {}, [], []
    handles = trace(model, data)

    def observe(plan):
        data.clear()
        logits = runner.forward_batch(plan)
        assert len(logits) == len(prompts)
        last = torch.stack([x[-1] for x in logits])
        if counts is not None:
            for i in range(24):
                counts[i] += torch.bincount(data[f'{i}.ids'].flatten().cpu(), minlength=60)
        else:
            hashes.append({k: digest(v) for k,v in dict(data, logits=last).items()})
        predictions.append(last.argmax(-1).tolist())
        return tuple(predictions[-1] if reference is None else reference[len(predictions)-1])

    runner.run_batch = observe
    list(engine.run())
    assert engine.cache.free_count == 4096 and not runner._prefixes
    for handle in handles:
        handle.remove()
    for layer in model.model.layers:
        del layer.mlp.observe_routes
    return dict(predictions=predictions, hashes=hashes, outputs=[list(r.output_ids) for r in requests])


def calibrate(model):
    counts = torch.zeros(24, 60, dtype=torch.long)
    prompts = load('calibration')
    for i in range(0, 32, 8):
        batch(model, prompts[i:i+8], 4, counts)
    assert (counts.sum(1) == sum(len(p)+3 for p in prompts)*4).all()
    mapping = {}
    for i, best in enumerate(counts.argmax(1).tolist()):
        mapping[str(i)] = {str(e): [e//30] for e in range(60)}
        mapping[str(i)][str(best)].append(1-best//30)
    write('placement', dict(placement=mapping, counts=counts.tolist(),
                            calibration_sha256=sha((ROOT/'calibration.json').read_bytes())))


def groups(rank):
    return [load('holdout')[rank::2], [MANIFEST['prompts'][k] for k in GROUPS[rank]]]


def single():
    setup('npu:1')
    model = ModelRunner.from_pretrained(MODEL, 'npu:1', torch.bfloat16, 4096).model
    calibrate(model)
    for rank in [0, 1]:
        data = [batch(model, prompts, steps) for prompts,steps in zip(groups(rank), [4,16])]
        assert data[1]['outputs'] == [expected()[k] for k in GROUPS[rank]]
        write(f'reference-{rank}', data)


def worker(rank, device):
    setup(device)
    policy = os.environ['REPLICA_POLICY']
    placement = json.loads((OUT/'placement.json').read_text())['placement'] if policy != 'fixed' else None
    model, info = Qwen2MoeEPForCausalLM.from_pretrained_ep(MODEL, device, torch.bfloat16, rank,
        placement=placement, route_policy=policy)
    result = dict(info=info, weights=weights(model, placement) if placement else {}, cases=[])
    refs = json.loads((OUT/f'reference-{rank}.json').read_text())
    for prompts,ref in zip(groups(rank),refs):
        model.reset_ep_stats()
        steps = len(ref['predictions'])
        data = batch(model, prompts, steps, reference=ref['predictions'])
        mismatch = [[k for k in a if a[k] != b[k]] for a,b in zip(ref['hashes'],data['hashes'])]
        hits = [dict(layer.mlp.replica_hits) for layer in model.model.layers]
        stats = model.ep_stats()
        model.reset_ep_stats()
        runner = ModelRunner(model, 4096)
        engine = BatchEngine(runner, 4096, 16, 4096, False)
        requests = [engine.submit(p,steps,None) for p in prompts]
        list(engine.run())
        outputs = [list(r.output_ids) for r in requests]
        passed = (not any(mismatch) and data['predictions'] == ref['predictions'] and outputs == ref['outputs']
                  and engine.cache.free_count == 4096 and not runner._prefixes)
        result['cases'].append(dict(passed=passed, mismatch=mismatch, hits=hits, stats=stats,
                                    outputs=outputs, predictions=data['predictions']))
    return result


if __name__ == '__main__':
    policy = os.environ['REPLICA_POLICY'] = sys.argv[1]
    if policy == 'single':
        single()
    else:
        report = launch(['npu:0', 'npu:1'], experiment=worker, timeout=1200)
        a,b = report['ranks']
        write(policy, report)
        if policy != 'fixed':
            check_weights(a['weights'], b['weights'])
        for i in range(2):
            cases = [r['cases'][i] for r in (a,b)]
            assert sum(sum(c['stats']['expert_calls'].values()) for c in cases) == 96 * sum(
                len(p) + [3,15][i] for rank in range(2) for p in groups(rank)[i])
            assert cases[0]['stats']['sends'][1] == cases[1]['stats']['receives'][0]
            assert cases[1]['stats']['sends'][0] == cases[0]['stats']['receives'][1]
        report['passed'] = all(c['passed'] for r in (a,b) for c in r['cases'])
        write(policy, report)
        print(policy, report['passed'])
        sys.exit(int(not report['passed']))
