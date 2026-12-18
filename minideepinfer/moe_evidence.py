"""Reproducibility metadata shared by EP experiments."""

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import sys

import torch


def fingerprint(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evidence(devices, *files):
    files = (*files, 'moe_evidence.py', 'moe_eplb.py')
    info = dict(command=sys.orig_argv, commit=os.getenv('EP_COMMIT'), python=platform.python_version(),
                torch=torch.__version__, processes=len(devices), devices=list(devices),
                source_sha256={f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest()
                               for f in files})
    if devices[0].startswith('npu'):
        import torch_npu
        from torch_npu.utils.collect_env import get_cann_version
        acl = ctypes.CDLL('libascendcl.so')
        torch.npu.init()
        mapping = {}
        for device in devices:
            physical = ctypes.c_int()
            if acl.aclrtGetPhyDevIdByLogicDevId(torch.device(device).index, ctypes.byref(physical)):
                raise RuntimeError('cannot determine physical NPU mapping')
            mapping[device] = physical.value
        info.update(physical_ids=mapping, torch_npu=torch_npu.__version__, cann=get_cann_version())
    return info
