"""Probe Ascend NPUGraph and keep the model graph result separate."""
import json
from pathlib import Path
import time


def tensor_probe(device):
    import torch
    x=torch.randn(128,2048,device=device); y=torch.empty_like(x); graph=torch.npu.NPUGraph()
    stream=torch.npu.Stream(device=device)
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graph.capture_begin(); y.copy_(x*2+1); graph.capture_end()
    first=y.clone(); x.copy_(torch.randn_like(x)); torch.npu.synchronize(); start=time.perf_counter(); graph.replay(); torch.npu.synchronize(); elapsed=(time.perf_counter()-start)*1e3
    return dict(captured=True, replay_equal=bool(torch.allclose(y,x*2+1)), first_changed=bool(not torch.equal(first,y)), replay_ms=elapsed, shape=list(x.shape))


def model_boundary_probe(model_dir, device):
    # Full ModelRunner contains dynamic KV writes and request-keyed recurrent
    # state. We record the attempted boundary and leave it in Eager mode until
    # static addresses and state-update semantics are proven.
    import torch
    from minideepinfer.model_runner import ModelRunner
    runner=ModelRunner.from_pretrained(model_dir,device,torch.float32,512)
    layer=runner.model.model.layers[0]
    module=layer.linear_attn.in_proj_qkv
    x=torch.randn(1,runner.model.config.hidden_size,device=device)
    out=torch.empty(1,module.out_features,device=device)
    graph=torch.npu.NPUGraph();stream=torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        graph.capture_begin();out.copy_(module(x));graph.capture_end()
    eager_a=module(x).clone(); x.copy_(torch.randn_like(x)); eager_b=module(x).clone(); graph.replay(); torch.npu.synchronize()
    return dict(captured=True, submodule='layers.0.linear_attn.in_proj_qkv',
                replay_matches=bool(torch.allclose(out,eager_b)), first_diff=bool(not torch.equal(eager_a,out)),
                shape=list(x.shape), output_shape=list(out.shape), model=model_dir, device=device)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--device',default='npu:1');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch_npu
    report=dict(tensor=tensor_probe(a.device),model=model_boundary_probe(a.model,a.device),torch_npu=torch_npu.__version__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)
