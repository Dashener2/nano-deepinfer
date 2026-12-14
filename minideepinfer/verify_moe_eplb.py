"""Calibrate static EPLB on one route batch and verify it on another batch."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch

from .moe_eplb import MoEBlock, block_placement, plan_eplb, simulate
from .verify_moe_ep import run_case
from .eplb_control import StaticEPLBController


def calibration(seed, devices, extra_replicas, experts=8):
    torch.manual_seed(seed)
    moe = MoEBlock(16, 32, experts, 2, device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        moe.router.gate.bias.zero_()
        moe.router.gate.bias[:2] = 4.0
    torch.manual_seed(seed + 1)
    x = torch.randn(64, 16)
    indices, _ = moe.route(x)
    token_devices = (torch.arange(x.shape[0]) % devices).tolist()
    base = block_placement(experts, devices)
    planned, row, added = plan_eplb(indices, token_devices, base, devices, 16,
                                    extra_replicas, dtype_bytes=4)
    return dict(seed=seed, tokens=x.shape[0], expert_loads=torch.bincount(
        indices.flatten(), minlength=experts).tolist(), token_devices=token_devices,
        base=simulate(indices, token_devices, base, devices, 16, dtype_bytes=4),
        planned=row, base_placement={str(k): list(v) for k, v in base.items()},
        planned_placement={str(k): list(v) for k, v in planned.items()},
        added_replicas=added), planned


def run(model_devices=('npu:0', 'npu:1'), extra_replicas=2, output=None, experts=8):
    calibration_report, placement = calibration(2026, len(model_devices), extra_replicas, experts)
    base_placement = block_placement(experts, len(model_devices))
    round_robin = {expert: (expert % len(model_devices),) for expert in range(experts)}
    base = run_case(2026, model_devices, base_placement, hotspot=True, input_seed=4040, experts=experts)
    round_robin_row = run_case(2026, model_devices, round_robin, hotspot=True, input_seed=4040, experts=experts)
    planned = run_case(2026, model_devices, placement, hotspot=True, input_seed=4040, experts=experts)
    uniform_base = run_case(2026, model_devices, base_placement, hotspot=False, input_seed=5050, experts=experts)
    uniform_planned = run_case(2026, model_devices, placement, hotspot=False, input_seed=5050, experts=experts)
    rows = dict(base=base, round_robin=round_robin_row, calibrated_static_eplb=planned,
                uniform_base=uniform_base, uniform_calibrated_eplb=uniform_planned)
    execution_rows = list(rows.values())
    controller = StaticEPLBController(block_placement(experts, len(model_devices)),
                                      devices=tuple(range(len(model_devices))), expert_bytes=16*32*4*2)
    controller.begin_batch('held-out-4040')
    controller.prepare(placement)
    old_version_during_batch = controller.resolve('held-out-4040').version
    controller.end_batch('held-out-4040')
    report = dict(topology=f'{len(model_devices)}-device static EPLB toy EP', experts=experts, devices=list(model_devices),
                  dtype='float32', transport='host-staged CPU queues', calibration=calibration_report,
                  evaluation=dict(**rows,
                                  held_out_input_seed=4040,
                                  base_output_allclose=base['output_allclose'],
                                  planned_output_allclose=planned['output_allclose']),
                  layouts={name: dict(rank_calls=row['rank_calls'], remote_calls=row['remote_calls'],
                                       estimated_remote_transport_bytes=row['estimated_remote_transport_bytes'],
                                       host_orchestrated_elapsed_ms=row['host_orchestrated_elapsed_ms'],
                                       diagnostic_elapsed_including_reference_ms=row.get(
                                           'diagnostic_elapsed_including_reference_ms',
                                           row.get('host_orchestrated_elapsed_ms')),
                                      output_allclose=row['output_allclose'])
                           for name, row in rows.items()},
                  versioned_switch=dict(old_version_during_batch=old_version_during_batch,
                                        committed_version=controller.current.version,
                                        migration_bytes=controller.current.estimated_bytes,
                                        trace=controller.trace),
                  performance_claim=False,
                  placement_control=controller.snapshot(),
                  output_quality_passed=None,
                  execution_passed=all(row['output_allclose'] and row['workers_stopped']
                                       and all(code == 0 for code in row['worker_exitcodes'])
                                       for row in execution_rows),
                  python=platform.python_version(), torch=torch.__version__,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                 for name in ('verify_moe_eplb.py', 'verify_moe_ep.py', 'moe_eplb.py', 'eplb_control.py')})
    if output:
        output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', default='npu:0,npu:1')
    parser.add_argument('--extra-replicas', type=int, default=2)
    parser.add_argument('--experts', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(tuple(args.devices.split(',')), args.extra_replicas, args.output, args.experts)
    print(json.dumps({'execution_passed': result['execution_passed'],
                      'base': result['evaluation']['base']['rank_calls'],
                      'planned': result['evaluation']['calibrated_static_eplb']['rank_calls'],
                      'calibration': result['calibration']}, ensure_ascii=False))
    raise SystemExit(int(not result['execution_passed']))
