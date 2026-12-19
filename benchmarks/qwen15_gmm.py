"""Probe BF16 projections on captured layer-zero expert inputs."""
import time
import torch
import torch.nn.functional as F
from benchmarks.qwen15_round10 import MODEL, setup, save, provenance, load
from benchmarks.qwen15_replay import delta
from minideepinfer.batch_engine import BatchEngine
from minideepinfer.model_runner import ModelRunner


def projections(parts, experts, grouped):
    import torch_npu
    def mm(xs, name):
        weights = [getattr(e,name).weight for e in experts]
        if grouped:
            return torch_npu.npu_grouped_matmul(xs,[w.t() for w in weights],split_item=0,group_type=-1)
        return [F.linear(x,w) for x,w in zip(xs,weights)]
    gate = mm(parts,'gate_proj')
    up = mm(parts,'up_proj')
    hidden = [F.silu(a)*b for a,b in zip(gate,up)]
    return [gate,up,hidden,mm(hidden,'down_proj')]


@torch.inference_mode()
def main():
    import torch_npu
    setup('npu:1')
    runner = ModelRunner.from_pretrained(MODEL,'npu:1',torch.bfloat16,2048)
    experts = runner.model.model.layers[0].mlp.experts
    captured = {}
    def hook(expert, inputs, output):
        captured[expert] = inputs[0].clone()
    handles = [m.register_forward_hook(hook) for m in experts]
    engine = BatchEngine(runner,2048,4,1024,False)
    prompts = [load('calibration')[i][:160] for i in [6,14,16,17]]
    for p in prompts:
        engine.submit(p,1,None)
    list(engine.run())
    for h in handles:
        h.remove()
    active = sorted(captured,key=lambda m:len(captured[m]),reverse=True)[:30]
    report = dict(meta=provenance(prompts),schema=str(torch.ops.npu.npu_grouped_matmul.default._schema),
                  device=torch.npu.get_device_name(1), cases=[])
    for sizes in [[len(captured[e]) for e in active], [1]*8, [0,1,2,4,7], [256,1,1,1], [1,2,3,4,5,6,7,8]]:
        parts, layers = [], []
        for n,e in zip(sizes,active):
            if n:
                parts.append(captured[e].repeat((n+len(captured[e])-1)//len(captured[e]),1)[:n])
                layers.append(e)
        row = dict(sizes=sizes, times=[])
        report['cases'].append(row)
        ref = projections(parts,layers,False)
        try:
            test = projections(parts,layers,True)
            row['delta'] = [delta(torch.cat(a).cpu(),torch.cat(b).cpu()) for a,b in zip(test,ref)]
            fused = torch_npu.npu_swiglu(torch.cat([torch.cat(ref[0]),torch.cat(ref[1])],dim=-1),dim=-1)
            row['swiglu'] = delta(fused.cpu(),torch.cat(ref[2]).cpu())
            row['fp32'] = delta(torch.cat([F.linear(x.float(),e.gate_proj.weight.float()) for x,e in zip(parts,layers)]).cpu(),torch.cat(test[0]).cpu())
            for i in range(-2,5):
                for g in ([False,True] if i%2==0 else [True,False]):
                    torch.npu.synchronize()
                    torch.npu.reset_peak_memory_stats()
                    start,end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                    t = time.perf_counter()
                    start.record()
                    projections(parts,layers,g)
                    end.record()
                    torch.npu.synchronize()
                    row['times'].append(dict(pair=i,gmm=g,wall_ms=(time.perf_counter()-t)*1e3,
                        device_ms=start.elapsed_time(end),peak=torch.npu.max_memory_allocated()))
        except RuntimeError as err:
            row['error'] = str(err)[:2000]
        print(sizes[:4],row.get('delta'),row.get('swiglu'),row.get('error','')[:300],flush=True)
        save('moe048','operators',report)


if __name__ == '__main__':
    main()
