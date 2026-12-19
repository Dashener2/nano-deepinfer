"""Teacher-forced replay of the archived failure. Run single before EP."""
import json
import os
from pathlib import Path
import sys

import torch
from minideepinfer.batch_engine import BatchEngine
from minideepinfer.model_runner import ModelRunner
from minideepinfer.models.qwen2_moe import Qwen2MoeEPForCausalLM
from minideepinfer.moe_collective import launch
from benchmarks.qwen15_freeze import MODEL, ROOT

OLD = ROOT.parent.parent / 'round08'
OUT = ROOT.parent / 'moe043'
TARGETS = {'20': 1, '27': 5, '28': 9, '30': 8}
MANIFEST = json.loads((OLD / 'moe038-cases.json').read_text())
GROUPS = MANIFEST['cases'][0]['ranks']


def archive(name):
    return json.loads((OLD / 'moe038' / (name + '.json')).read_text())


def expected():
    records = [archive(name)['cases']['holdout32']['outputs'] for name in ('fixed-1', 'replica-fixed')]
    assert records[0] == records[1]
    return {r['prompt']: r['expected_ids'] for group in records[0] for r in group['requests']}


def old_placement():
    ranks = archive('replica-fixed')['rank_models']
    result = {}
    for i in range(24):
        layer = result[str(i)] = {str(e): [e // 30] for e in range(60)}
        for rank in [0, 1]:
            for expert in ranks[str(rank)]['model_info']['expert_ids_per_layer'][str(i)]:
                if rank != expert // 30:
                    layer[str(expert)].append(rank)
    return result


def delta(a, b):
    diff = a.float() - b.float()
    first = diff.flatten().nonzero()
    return [float(diff.abs().max()), float(diff.square().mean().sqrt()),
            int(first[0]) if first.numel() else None, bool(torch.allclose(a.float(), b.float(), atol=.125, rtol=.01))]


def trace(model, data):
    handles = []
    for i, layer in enumerate(model.model.layers):
        def watch(name, module, i=i):
            def hook(mod, args, output):
                data[f'{i}.{name}'] = output.detach()
            handles.append(module.register_forward_hook(hook))

        def routes(ids, weights, experts, i=i):
            data[f'{i}.ids'] = ids
            data[f'{i}.weights'] = weights
            data[f'{i}.experts'] = experts

        watch('rms', layer.input_layernorm)
        for name in ['q_proj', 'k_proj', 'v_proj']:
            watch(name, getattr(layer.self_attn, name))
        watch('attention', layer.self_attn)
        watch('post_rms', layer.post_attention_layernorm)
        watch('router', layer.mlp.gate)
        watch('shared', layer.mlp.shared_expert)
        watch('shared_gate', layer.mlp.shared_expert_gate)
        watch('combine', layer.mlp)
        watch('hidden', layer)
        layer.mlp.observe_routes = routes
    return handles


def snapshot(label, key, step, tensors):
    path = Path(f'/tmp/qwen09-{key}-{step}.pt')
    batch = Path(f'/tmp/qwen09-batch-{key}-{step}.pt')
    if label == 'batch':
        torch.save(tensors, batch)
    elif label != 'isolated':
        path = batch
    if label == 'isolated':
        torch.save(tensors, path)
    ref = torch.load(path, weights_only=True)
    logits = tensors['logits'].float()
    top = logits.topk(2)
    metrics = {k: delta(v, ref[k]) for k, v in tensors.items()}
    return dict(top=top.indices.tolist(), values=top.values.tolist(), argmax=int(logits.argmax()),
                margin=float(top.values[0]-top.values[1]), first=next((k for k,v in metrics.items() if v[0]), None),
                metrics=metrics, routes={k: v.tolist() for k,v in tensors.items() if k.endswith(('.ids','.weights'))})


@torch.inference_mode()
def replay(model, keys, label):
    ref = expected()
    data = {}
    handles = trace(model, data)
    runner = ModelRunner(model, 2048)
    engine = BatchEngine(runner, 2048, 16, 1024, True)
    requests = [engine.submit(MANIFEST['prompts'][k], 16, None) for k in keys]
    results = {k: [] for k in keys if k in TARGETS}
    predicted = {k: [] for k in keys}

    def force(steps):
        assert len(steps) == len(keys)
        data.clear()
        logits = runner.forward_batch(steps)
        offset = 0
        for key, row in zip(keys, logits):
            end = offset + len(row)
            predicted[key].append(int(row[-1].argmax()))
            if key in results and step <= TARGETS[key]:
                tensors = {k: v[offset:end].cpu().clone() for k,v in data.items()}
                tensors['logits'] = row[-1].cpu().clone()
                results[key].append(snapshot(label, key, step, tensors))
            offset = end
        return tuple(ref[key][step-1] for key in keys)

    runner.run_batch = force
    for step in range(1, 17):
        engine.step()
    assert all(list(r.output_ids) == ref[k] for r,k in zip(requests,keys))
    assert not runner._prefixes and engine.cache.free_count == 2048
    for handle in handles:
        handle.remove()
    for layer in model.model.layers:
        del layer.mlp.observe_routes
    first = {k: next((i+1 for i,(a,b) in enumerate(zip(ids, ref[k])) if a != b), None)
             for k,ids in predicted.items()}
    print(label, first, flush=True)
    return dict(first=first, forced_predictions=predicted, traces=results)


def setup(device):
    import torch_npu  # noqa: F401
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False


def ep(rank, device):
    setup(device)
    label = os.environ['REPLAY_MODE']
    placement = old_placement() if label == 'replica' else None
    model, info = Qwen2MoeEPForCausalLM.from_pretrained_ep(MODEL, device, torch.bfloat16, rank, placement=placement)
    shapes = []
    for layer in model.model.layers:
        layer.mlp.split_sources = label == 'split'
    if label == 'split':
        for i, layer in enumerate(model.model.layers):
            def compare(e, expert, x, split, sizes, i=i):
                if len(shapes) >= 8 or not all(sizes):
                    return
                packed = expert(x)
                if torch.equal(packed, split):
                    return
                import torch.nn.functional as F
                def fp(t):
                    a = F.linear(t, expert.gate_proj.weight.float())
                    b = F.linear(t, expert.up_proj.weight.float())
                    return F.linear(F.silu(a)*b, expert.down_proj.weight.float())
                ref = fp(x.float())
                separate = torch.cat([fp(part.float()) for part in x.split(sizes)])
                shapes.append(dict(layer=i, expert=e, sizes=sizes,
                    bf16=delta(packed.cpu(), split.cpu()), fp32=delta(ref.cpu(), separate.cpu()),
                    packed_error=delta(packed.cpu(), ref.cpu()), split_error=delta(split.cpu(), ref.cpu())))
            layer.mlp.split_sources = True
            layer.mlp.check_shape = compare
    result = dict(info=info, original=replay(model, GROUPS[rank], label), shapes=shapes)
    if label == 'fixed':
        result['swapped'] = replay(model, GROUPS[1-rank], label)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    mode = os.environ['REPLAY_MODE'] = sys.argv[1]
    if mode == 'single':
        setup('npu:1')
        model = ModelRunner.from_pretrained(MODEL, 'npu:1', torch.bfloat16, 2048).model
        report = {k: replay(model, [k], 'isolated') for k in TARGETS}
        report['batch'] = replay(model, GROUPS[1], 'batch')
    else:
        report = launch(['npu:0', 'npu:1'], experiment=ep, timeout=900)
    (OUT / (mode+'.json')).write_text(json.dumps(report))
