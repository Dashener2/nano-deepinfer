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
                   cpu_roundtrip_fp32=False, npu_copy=False, npu_fp32_conversion=False,
                   npu_attention_called=False, npu_attention_passed=False)
        if dtype is not None:
            try:
                value = torch.tensor([1.0, -2.0, 0.25], dtype=dtype)
                row['cpu_storage'] = True
                row['cpu_roundtrip_fp32'] = torch.allclose(value.float(), torch.tensor([1., -2., .25]), atol=.2)
                if device.startswith('npu'):
                    target = value.to(device)
                    row['npu_copy'] = True
                    row['npu_fp32_conversion'] = bool(torch.isfinite(target.float()).all().item())
            except Exception as error:
                row['error'] = str(error)
        formats[name] = row
    return dict(device=device, torch=torch.__version__, formats=formats,
                native_attention='not_called', not_supported_reason='npu copy or attention path was not available in this probe',
                conclusion='storage/conversion probe only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='npu:0'); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.device); args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report))
