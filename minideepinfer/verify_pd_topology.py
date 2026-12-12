"""Verify scalable PD routing and report physical-device preflight honestly."""

import argparse
import json
from pathlib import Path
import time

from .pd_router import DecodeRouteError
from .pd_topology import TOPOLOGIES, TopologyController


def verify_topology(name, capacity=8, available_devices=2):
    prefill_count, decode_count = TOPOLOGIES[name]
    required_devices = prefill_count + decode_count or prefill_count
    controller = TopologyController(name, capacity=capacity)
    requests = []
    capacity_probe = None
    for worker in controller.decode.workers.values() if controller.decode else ():
        controller.update_capacity(worker.name, 0)
    if controller.decode:
        capacity_probe = next(iter(controller.decode.workers))
        controller.update_capacity(capacity_probe, 2)
    try:
        capacity_assignment = controller.submit('capacity-probe', 2)
        requests.append(capacity_assignment)
    except DecodeRouteError as error:
        capacity_assignment = dict(error=str(error))
    failover = dict(status='not_applicable')
    if controller.decode and len(controller.decode.workers) > 1:
        for worker in controller.decode.workers.values():
            controller.update_capacity(worker.name, worker.capacity)
        first = controller.submit('failover-probe', 3)
        failed = first['decode']
        affected = controller.fail_worker(failed, 'topology matrix injection')
        try:
            replacement = controller.failover('failover-probe')
            failover = dict(status='passed', affected=affected, failed_worker=failed,
                            replacement_worker=replacement)
        except DecodeRouteError as error:
            failover = dict(status='failed', affected=affected, failed_worker=failed,
                            error=str(error))
    control_plane_passed = bool(
        capacity_assignment.get('decode') == capacity_probe if controller.decode else
        capacity_assignment.get('prefill') is not None)
    return dict(topology=name, required_devices=required_devices,
                available_devices=available_devices,
                device_preflight='passed' if available_devices >= required_devices else 'blocked',
                end_to_end='not_run' if available_devices < required_devices else 'ready',
                control_plane_passed=control_plane_passed,
                capacity_filter=capacity_assignment,
                failover=failover,
                snapshot=controller.snapshot(), trace=controller.trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available-devices', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter_ns()
    report = dict(protocol_version=1, available_devices=args.available_devices,
                  generated_ns=started,
                  topologies={name: verify_topology(name, available_devices=args.available_devices)
                              for name in TOPOLOGIES})
    report['elapsed_ms'] = (time.perf_counter_ns() - started) / 1e6
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if all(row['control_plane_passed'] for row in report['topologies'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
