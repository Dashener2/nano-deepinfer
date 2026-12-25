"""Real-NPU fragmented KV/state pack-restore probe for PD final acceptance."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import torch


ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    p=Path(path); p=p if p.is_absolute() else ROOT/p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='/model');ap.add_argument('--device',default='npu:0')
    ap.add_argument('--length',type=int,default=96);ap.add_argument('--limit',type=int,default=8)
    ap.add_argument('--capacity',type=int,default=8192);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    from minideepinfer.model_runner import ModelRunner
    from minideepinfer.pd_direct import prefill
    from minideepinfer.pd_transport import Layout
    from minideepinfer.kv_cache import SlotPool
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    base=tok.encode('fragmented KV restore uses deterministic synthetic ids. '*32,add_special_tokens=False)
    prompt=tuple((base*8)[:a.length]); rid='fragmented'
    model=ModelRunner.from_pretrained(a.model,a.device,torch.float32,a.capacity).model
    source=ModelRunner(model,a.capacity); target=ModelRunner(model,a.capacity)
    pool_s=SlotPool(a.capacity); pool_t=SlotPool(a.capacity)
    src_slots=pool_s.reserve(rid,a.length+a.limit-1)
    # Allocate a deliberately fragmented target lease with alternating holes.
    dst_slots=tuple(range(0,2*(a.length+a.limit-1),2))
    pool_t._owned[rid]=dst_slots
    layout=__import__('minideepinfer.pd_transport',fromlist=['Layout']).Layout(source,a.length)
    t0=time.perf_counter_ns(); first=prefill(source,rid,prompt,src_slots,256); torch.npu.synchronize(); prefill_ns=time.perf_counter_ns()-t0
    buf=torch.empty(layout.size,device=a.device,dtype=torch.int8)
    t1=time.perf_counter_ns(); layout.pack(source,rid,src_slots,buf); torch.npu.synchronize(); pack_ns=time.perf_counter_ns()-t1
    t2=time.perf_counter_ns(); layout.restore(target,rid,dst_slots,buf,bulk=True,fast_path=True,scale_check='combined'); torch.npu.synchronize(); restore_ns=time.perf_counter_ns()-t2
    src_idx=torch.tensor(src_slots[:a.length],device=a.device,dtype=torch.long)
    dst_idx=torch.tensor(dst_slots[:a.length],device=a.device,dtype=torch.long)
    checks=[torch.equal(target.cache.keys.index_select(1,dst_idx),source.cache.keys.index_select(1,src_idx)),
            torch.equal(target.cache.values.index_select(1,dst_idx),source.cache.values.index_select(1,src_idx))]
    checks += [torch.equal(a0,b0) for layer in layout.linear
               for a0,b0 in zip(source.cache.linear_states[(rid,layer)],target.cache.linear_states[(rid,layer)])]
    passed=bool(first>=0 and all(checks))
    source.release(rid); target.release(rid); pool_s.release(rid); pool_t.release(rid)
    clean=not source._prefixes and not target._prefixes and not source.cache.linear_states and not target.cache.linear_states
    report=dict(schema_version=1,kind='real_npu_fragmented_restore',revision=os.getenv('PD_REV'),device=a.device,
        physical_mapping='nano-pd-link logical npu:0 = physical Phy-ID 2',model=a.model,fmt='fp32',
        context_tokens=a.length,max_new_tokens=a.limit,source_slots=list(src_slots[:a.length]),
        target_slots=list(dst_slots[:a.length]),target_slots_kind='noncontiguous_even_slots',
        first_token=first,state_checks=len(checks),state_checks_passed=sum(checks),
        prefill_ms=prefill_ns/1e6,pack_ms=pack_ns/1e6,restore_ms=restore_ns/1e6,
        passed=passed,clean=clean,source_sha256={
            'minideepinfer/pd_transport.py':sha('minideepinfer/pd_transport.py'),
            'minideepinfer/pd_direct.py':sha('minideepinfer/pd_direct.py'),
            'benchmarks/pd_fragmentation_probe.py':sha(__file__)})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report)); raise SystemExit(0 if passed and clean else 1)
if __name__=='__main__':main()
