"""Verify that a fresh P/D session can start after a forced-fault session."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def run_recovery(model, stage, output, p_device='npu:0', d_device='npu:1'):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prior_path = output.with_name(output.stem + '-prior.json')
    new_path = output.with_name(output.stem + '-new.json')
    base = [sys.executable, '-B', '-m', 'minideepinfer.verify_pd_process',
            '--model', model, '--p-device', p_device, '--d-device', d_device]
    started = time.perf_counter_ns()
    prior_run = subprocess.run(base + ['--fault-stage', stage, '--output', str(prior_path)],
                                capture_output=True, text=True, timeout=90)
    prior = json.loads(prior_path.read_text())
    new_run = subprocess.run(base + ['--output', str(new_path)],
                             capture_output=True, text=True, timeout=90)
    new = json.loads(new_path.read_text())
    old_pids = {prior.get('p_pid'), prior.get('d_pid')}
    new_pids = {new.get('p_pid'), new.get('d_pid')}
    report = dict(
        recovery_id=f'{prior.get("session_id")}-{new.get("session_id")}',
        prior_session_id=prior.get('session_id'),
        prior_fault_stage=stage,
        prior_resource_confidence=prior.get('resource_confidence', {}),
        prior_p_pid=prior.get('p_pid'), prior_d_pid=prior.get('d_pid'),
        prior_p_alive_final=prior.get('p_alive_final'),
        prior_d_alive_final=prior.get('d_alive_final'),
        prior_exitcodes=(prior.get('p_exitcode'), prior.get('d_exitcode')),
        new_session_id=new.get('session_id'),
        new_p_pid=new.get('p_pid'), new_d_pid=new.get('d_pid'),
        new_pids_distinct=bool(old_pids.isdisjoint(new_pids)),
        device_preflight=dict(prefill_ready='prefill' in new.get('workers', {}),
                              decode_ready='decode' in new.get('workers', {}),
                              devices=(p_device, d_device)),
        new_request_passed=new.get('passed', False) and
                           all(row.get('status') == 'finished' for row in new.get('requests', {}).values()),
        new_cleanup=bool(new.get('clean_prefill') and new.get('clean_decode') and
                         new.get('workers_stopped') and not new.get('orphan_risk')),
        prior_fault_control_ok=prior.get('fault_control_ok', False),
        prior_processes_gone=prior.get('p_alive_final') is False and prior.get('d_alive_final') is False,
        elapsed_ms=(time.perf_counter_ns() - started) / 1e6,
        prior_returncode=prior_run.returncode,
        new_returncode=new_run.returncode,
    )
    report['passed'] = bool(
        report['prior_fault_control_ok'] and report['prior_processes_gone'] and
        report['new_pids_distinct'] and all(report['device_preflight'].values()) and
        report['new_request_passed'] and report['new_cleanup'] and
        report['prior_resource_confidence']
    )
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--stage', required=True,
                        choices=('after_prefill_export', 'after_import_before_ack',
                                 'parent_death_after_import'))
    parser.add_argument('--p-device', default='npu:0')
    parser.add_argument('--d-device', default='npu:1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run_recovery(args.model, args.stage, args.output, args.p_device, args.d_device)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
