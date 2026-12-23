"""Independent-process PD link probe and one-way delivery benchmark."""
import argparse
import ctypes
from datetime import timedelta
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import queue
import tempfile
import time
import traceback

import torch
import torch.distributed as dist

SIZES = [4096, 65536] + [n << 20 for n in (1,4,16,20,32,64,128,256)]
clock = time.perf_counter_ns


def environment(device):
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version
    from minideepinfer.model_runner import select_device
    torch.set_num_threads(1)
    select_device(device)
    phy = ctypes.c_int()
    if ctypes.CDLL('libascendcl.so').aclrtGetPhyDevIdByLogicDevId(int(device.split(':')[1]),ctypes.byref(phy)):
        raise RuntimeError('cannot map logical chip')
    return dict(pid=os.getpid(),device=device,physical=phy.value,hardware=torch.npu.get_device_name(),
                torch=torch.__version__,torch_npu=torch_npu.__version__,cann=get_cann_version(),
                python=platform.python_version(),hccl=dist.is_backend_available('hccl'))


def entry(rank, device, store, worker, channels, results, args):
    try:
        env = environment(device)
        dist.init_process_group('hccl',init_method=Path(store).as_uri(),world_size=len(args.devices),
                                rank=rank,timeout=timedelta(seconds=180))
        with torch.inference_mode():
            data = worker(rank, device, channels, args)
        dist.barrier()
        dist.destroy_process_group()
        results.put(dict(rank=rank,env=env,data=data))
    except BaseException:
        results.put(dict(rank=rank,error=traceback.format_exc()))
        raise


def launch(worker, args, timeout=1800):
    ctx = mp.get_context('spawn')
    channels = [ctx.Queue() for _ in range(len(args.devices)+1)]
    results = ctx.Queue()
    with tempfile.TemporaryDirectory() as root:
        ps = [ctx.Process(target=entry,args=(i,d,root+'/store',worker,channels,results,args))
              for i,d in enumerate(args.devices)]
        rows = []
        try:
            for p in ps:
                p.start()
            deadline = time.monotonic()+timeout
            while len(rows)<len(ps):
                if time.monotonic()>deadline:
                    raise TimeoutError('PD group deadline')
                try:
                    row = results.get(timeout=.5)
                except queue.Empty:
                    if any(p.exitcode not in (None,0) for p in ps):
                        raise RuntimeError('PD worker exited')
                    continue
                if 'error' in row:
                    raise RuntimeError(row['error'])
                rows.append(row)
            for p in ps:
                p.join(20)
            if any(p.exitcode!=0 for p in ps):
                raise RuntimeError('unclean worker shutdown')
        finally:
            for p in ps:
                if p.is_alive():
                    p.terminate()
            for p in ps:
                if p.pid:
                    p.join(3)
                    if p.is_alive():
                        p.kill()
                        p.join(3)
            for q in channels+[results]:
                q.cancel_join_thread()
                q.close()
    return dict(revision=os.getenv('PD_REV'),workers=sorted(rows,key=lambda r:r['rank']),
                exits=[p.exitcode for p in ps])


def micro(rank, device, channels, args):
    payload, ack, _ = channels
    rows = []
    for size in args.sizes:
        x = torch.empty(size,device=device,dtype=torch.int8)
        for i in range(-3,args.repeats):
            for pos,backend in enumerate(('host_staging','hccl_p2p')[::1 if i%2==0 else -1]):
                value = 2*(i+3)%100+pos+1
                x.fill_(value if rank==0 else -1)
                dist.barrier()
                torch.npu.synchronize()
                start = clock()
                if backend=='hccl_p2p':
                    op = dist.isend(x,1) if rank==0 else dist.irecv(x,0)
                    launched = clock()
                    op.wait()
                elif rank==0:
                    payload.put(x.cpu().numpy().tobytes())
                    launched = clock()
                else:
                    packet = payload.get(timeout=60)
                    launched = clock()
                    x.copy_(torch.frombuffer(bytearray(packet),dtype=torch.int8))
                torch.npu.synchronize()
                done = clock()
                if rank:
                    ack.put(done)
                else:
                    end = ack.get(timeout=60)
                    rows.append(dict(size=size,group=i,position=pos,backend=backend,start=start,
                                     launched=launched,send_done=done,received=end))
                if rank and not bool((x==value).all()):
                    raise RuntimeError('wrong received bytes')
        print(rank,size,flush=True)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--devices',type=lambda s:s.split(','),required=True)
    parser.add_argument('--sizes',type=lambda s:list(map(int,s.split(','))),default=SIZES)
    parser.add_argument('--repeats',type=int,default=25)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(launch(micro,args)))
