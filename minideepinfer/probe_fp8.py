"""Probe FP8 storage and conversion support without claiming FP8 attention."""

import argparse
import json
from pathlib import Path

import torch


def run(device='npu:0'):
    formats = {}
    for name in ('float8_e4m3fn', 'float8_e5m2'):
        dtype = getattr(torch, name, None)
        row = dict(dtype=name, available=dtype is not None, cpu_storage=False,
                   cpu_roundtrip_fp32=False, npu_copy_attempted=False, npu_copy_passed=False,
                   npu_fp32_conversion_attempted=False, npu_fp32_conversion_passed=False,
                   npu_attention_called=False, npu_attention_passed=False)
        if dtype is not None:
            value = None
            try:
                value = torch.tensor([1.0, -2.0, 0.25], dtype=dtype)
                row['cpu_storage'] = True
                row['cpu_roundtrip_fp32'] = torch.allclose(value.float(), torch.tensor([1., -2., .25]), atol=.2)
            except Exception as error:
                row['cpu_error'] = str(error)
            if device.startswith('npu') and value is not None:
                row['npu_copy_attempted'] = True
                try:
                    target = value.to(device)
                    torch.npu.synchronize(device)
                    row['npu_copy_passed'] = True
                except Exception as error:
                    row['copy_error'] = str(error)
                    target = None
                if target is not None:
                    row['npu_fp32_conversion_attempted'] = True
                    try:
                        converted = target.float()
                        torch.npu.synchronize(device)
                        row['npu_fp32_conversion_passed'] = bool(torch.isfinite(converted).all().item())
                    except Exception as error:
                        row['conversion_error'] = str(error)
        formats[name] = row
    return dict(device=device, torch=torch.__version__, formats=formats,
                npu_attention_called=False, npu_attention_passed=False,
                native_attention='not_called',
                conclusion='CPU storage/roundtrip probe; NPU copy/conversion and native FP8 attention were not established')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='npu:0'); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.device); args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report))
