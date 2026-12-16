"""BENCH-002 runner: one frozen Azure workload across four policies."""

import argparse
import hashlib
import json
import hashlib
from pathlib import Path
import platform

from minideepinfer.benchmark_arrivals_time import run as run_arrivals
from benchmarks.metrics import enrich_trial

POLICIES = ('fifo', 'admit_first', 'round_robin', 'round_robin_backfill')


def run_case(model, workload, dataset, load, output, device='npu:0', repeats=3,
             capacity=512, max_num_seqs=3, token_budget=16, slo_ttft_ms=2000.0,
             slo_e2e_ms=10000.0):
    workload = Path(workload)
    raw = json.loads(workload.read_text())
    report = run_arrivals(model, device=device, repeats=repeats, policies=POLICIES,
                          workload_path=workload, output=None, capacity=capacity,
                          max_num_seqs=max_num_seqs, token_budget=token_budget)
    for trial in report['trials']:
        trial['unified_metrics'] = enrich_trial(trial, slo_ttft_ms=slo_ttft_ms,
                                                slo_e2e_ms=slo_e2e_ms)
    report.update(bench_id='BENCH-002', dataset_kind=dataset, load_level=load,
                  workload_sha256=raw.get('workload_content_sha256'),
                  workload_file_sha256=hashlib.sha256(workload.read_bytes()).hexdigest(),
                  source_dataset_sha256=raw.get('source_sha256'),
                  workload_sampling=raw.get('sampling'), time_scale=raw.get('time_scale'),
                  workload_text_policy=raw.get('input_text_note'), policies=list(POLICIES),
                  environment=dict(python=platform.python_version(), torch=report.get('torch'),
                                   device=device, model=model),
                  slo=dict(ttft_ms=slo_ttft_ms, e2e_ms=slo_e2e_ms),
                  results_scope='offline engine replay; not HTTP service latency',
                  input_workload=requests_count(report),
                  source_sha256={**report.get('source_sha256', {}),
                                 'benchmarks/public_bench.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                 'benchmarks/metrics.py': hashlib.sha256((Path(__file__).parent/'metrics.py').read_bytes()).hexdigest()},
                  command=' '.join(__import__('sys').orig_argv),
                  execution_passed=bool(report.get('mechanical_passed')),
                  quality_passed=None)
    report['summary_unified'] = {policy: unified_summary(report['trials'], policy) for policy in POLICIES}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def requests_count(report):
    return len(report.get('workload', []))


def unified_summary(trials, policy):
    rows = [trial['unified_metrics'] for trial in trials if trial['policy'] == policy]
    if not rows: return {}
    numeric = ('ttft_ms', 'tpot_ms', 'itl_ms', 'per_request_max_itl_ms', 'e2e_ms')
    result = dict(trials=len(rows))
    for field in numeric:
        result[field] = rows[0][field]
    for field in ('request_throughput', 'token_throughput', 'slo_goodput', 'token_budget_utilization'):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = values
    result['completed_count'] = [row['completed_count'] for row in rows]
    result['failed_count'] = [row['failed_count'] for row in rows]
    result['kv_blocked_rounds'] = [row['kv_blocked_rounds'] for row in rows]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True); parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--dataset', required=True); parser.add_argument('--load', required=True)
    parser.add_argument('--device', default='npu:0'); parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--max-num-seqs', type=int, default=3); parser.add_argument('--token-budget', type=int, default=16)
    args = parser.parse_args()
    result = run_case(args.model, args.workload, args.dataset, args.load, args.output,
                      args.device, args.repeats, args.capacity, args.max_num_seqs, args.token_budget)
    print(json.dumps(dict(output=str(args.output), execution_passed=result['execution_passed'],
                          workload_sha256=result['workload_sha256']), ensure_ascii=False))
