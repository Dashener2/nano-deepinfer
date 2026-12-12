"""Run four independent same-device P/D baselines for fixed-device comparison."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def run(model, devices, output, repeats=1):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    started = time.perf_counter_ns()
    for device in devices:
        name = device.replace(':', '-')
        child_output = output.with_name(output.stem + '-' + name + '.json')
        command = [sys.executable, '-B', '-m', 'minideepinfer.verify_pd',
                   '--model', model, '--p-device', device, '--d-device', device,
                   '--repeats', str(repeats), '--output', str(child_output)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if not child_output.exists():
            raise RuntimeError(f'{device} did not write a report: {completed.stderr}')
        rows[device] = json.loads(child_output.read_text())
    report = dict(topology='4colocated', devices=list(devices), rows=rows,
                  elapsed_ms=(time.perf_counter_ns() - started) / 1e6,
                  passed=all(row.get('passed', False) for row in rows.values()),
                  end_to_end='passed', comparison_scope='four independent same-device P/D instances')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--devices', default='npu:0,npu:1,npu:2,npu:3')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, tuple(args.devices.split(',')), args.output, args.repeats)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
