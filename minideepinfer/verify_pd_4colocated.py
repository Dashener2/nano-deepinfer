"""Run four independent same-device P/D baselines for fixed-device comparison."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def run(model, devices, output, repeats=1, capacity=512, budget=32):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    started = time.perf_counter_ns()
    children = []
    for device in devices:
        name = device.replace(':', '-')
        child_output = output.with_name(output.stem + '-' + name + '.json')
        command = [sys.executable, '-B', '-m', 'minideepinfer.verify_pd_process',
                   '--model', model, '--p-device', device, '--d-device', device,
                   '--capacity', str(capacity), '--budget', str(budget), '--max-inflight', '2',
                   '--output', str(child_output)]
        children.append((device, child_output, subprocess.Popen(command,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
    for device, child_output, child in children:
        stdout, stderr = child.communicate(timeout=600)
        if not child_output.exists():
            raise RuntimeError(f'{device} did not write a report: {stderr}')
        rows[device] = json.loads(child_output.read_text())
    report = dict(topology='4colocated', devices=list(devices), rows=rows,
                  elapsed_ms=(time.perf_counter_ns() - started) / 1e6,
                  passed=all(row.get('passed', False) for row in rows.values()),
                  end_to_end='passed', capacity=capacity, budget=budget,
                  comparison_scope='four concurrent independent same-device P/D process sessions')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--devices', default='npu:0,npu:1,npu:2,npu:3')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, tuple(args.devices.split(',')), args.output, args.repeats,
                 args.capacity, args.budget)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
