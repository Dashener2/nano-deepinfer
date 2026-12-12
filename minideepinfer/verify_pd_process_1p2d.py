"""Run the first real 1P2D independent-process coordinator path."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import threading
import time

import torch

from .model_runner import ModelRunner
from .pd_process import (ProcessProxy, RoutedDecodeProxy, collect_status, decode_process_main,
                         get_ready, prefill_process_main, worker_entry)
from .pd_runtime import PDCoordinator, local_reference
from .pd_state import model_identity
from .verify_pd_process import prompt_ids, workload, write_report


def run(model_directory, p_device='npu:0', d_devices=('npu:1', 'npu:2'), capacity=512,
        budget=32, max_inflight=3, output=None, capacity_stress=False,
        failover_stage=None, failover_after_ms=None,
        max_inflight_bytes=64 * 1024 * 1024, prefill_capacity=None,
        stress_max_new_tokens=32):
    from transformers import AutoTokenizer
    from .models.qwen3_5 import Qwen3_5Config

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    work = ([dict(name=f'L{i}', prompt_ids=prompt_ids(tokenizer, 200), max_new_tokens=stress_max_new_tokens,
                  eos_token_id=None, arrival_ms=i * 20) for i in range(4)]
            if capacity_stress else workload(tokenizer))
    config = Qwen3_5Config.from_dict(json.loads((Path(model_directory) / 'config.json').read_text()))
    model_id = model_identity(model_directory)
    context = multiprocessing.get_context('spawn')
    prefill_capacity = prefill_capacity or capacity
    events, ready, status = context.Queue(), context.Queue(), context.Queue()
    p_inbox = context.Queue()
    d_inboxes = {f'decode-{i}': context.Queue() for i in range(len(d_devices))}
    d_events = {name: context.Queue() for name in d_inboxes}
    fault_clock = context.Value('q', 0)

    def process(target, role, args):
        return context.Process(target=worker_entry,
                               args=(target, __import__('os').getpid(), None, role,
                                     fault_clock, args), daemon=True)

    p_proc = process(prefill_process_main, 'prefill',
                     (model_directory, p_device, prefill_capacity, budget, p_inbox, events, ready, status))
    d_procs = {}
    for index, device in enumerate(d_devices):
        name = f'decode-{index}'
        d_procs[name] = process(decode_process_main, name,
                                (model_directory, device, capacity, d_inboxes[name],
                                 d_events[name], ready, status, name))
    p_proxy = ProcessProxy(p_inbox, p_proc)
    d_proxy = RoutedDecodeProxy({name: ProcessProxy(d_inboxes[name], d_procs[name])
                                 for name in d_procs},
                                {name: capacity for name in d_procs},
                                event_sink=events, event_queues=d_events)
    started = time.perf_counter_ns()
    p_proc.start()
    for process_obj in d_procs.values():
        process_obj.start()
    for inbox in (p_inbox, *d_inboxes.values()):
        inbox._ignore_epipe = True
        inbox._reader.close()
    expected = ('prefill', *d_procs)
    workers = get_ready(ready, timeout=180,
                        processes={'prefill': p_proc, **d_procs}, expected=expected)
    if any(workers[name]['model_id'] != model_id for name in expected):
        raise RuntimeError('worker model identity does not match parent checkpoint')
    startup_ms = (time.perf_counter_ns() - started) / 1e6
    status_rows = {}
    stopped = threading.Event()

    def watch():
        sent = set()
        processes = {'prefill': p_proxy, **d_proxy.proxies}
        while not stopped.wait(.1):
            for name, proxy in processes.items():
                if (name not in sent and name != fault.get('failed_worker')
                        and not proxy.exit_requested and not proxy.is_alive()):
                    sent.add(name)
                    coordinator.exit_events.put(dict(event='worker_failed', worker=name,
                                                     pid=proxy.process.pid, unsafe=True,
                                                     error=f'{name} exited with code {proxy.process.exitcode}'))

    def clean():
        rows = collect_status(status, timeout=3, expected=expected)
        status_rows.update(rows)
        return (rows.get('prefill', {}).get('clean', False),
                all(rows.get(name, {}).get('clean', False) for name in d_procs))

    reference_model = {}

    def reference(prompt, max_new, eos):
        if 'runner' not in reference_model:
            reference_model['runner'] = ModelRunner.from_pretrained(
                model_directory, p_device, torch.float32, capacity)
        return local_reference(reference_model['runner'].model, prompt, max_new, eos, capacity)

    coordinator = PDCoordinator(None, None, model_id, capacity=capacity,
                                capture_logits=True, max_inflight=max_inflight,
                                max_inflight_bytes=max_inflight_bytes,
                                budget=budget, prefill_worker=p_proxy, decode_worker=d_proxy,
                                events=events, model_config=config, reference_fn=reference,
                                clean_fn=clean)
    fault = {}

    def stage_hook(stage, request_id):
        if stage != failover_stage or fault:
            return False
        worker = d_proxy.assignments[request_id]
        proxy = d_proxy.proxies[worker]
        fault.update(stage=stage, request_id=request_id, failed_worker=worker,
                     pid=proxy.process.pid, origin_ns=time.perf_counter_ns())
        proxy.process.terminate()
        proxy.process.join(3)
        d_proxy.event_sink.put(dict(event='worker_failed', worker=worker,
                                    error=f'{worker} injected failure', failover=True,
                                    unsafe=False, request_id=request_id,
                                    origin_ns=fault['origin_ns']))
        return True
    coordinator.start()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        report = coordinator.run(work, timeout_seconds=300,
                                 stage_hook=stage_hook if failover_stage else None)
    finally:
        stopped.set()
        watcher.join(2)
        p_proxy.stop()
        d_proxy.stop()
        p_proxy.join(3)
        d_proxy.join(3)
        for channel in (events, ready, status, p_inbox, *d_inboxes.values(), *d_events.values()):
            channel.cancel_join_thread()
            channel.close()
    report.update(model=Path(model_directory).name, session_id=__import__('uuid').uuid4().hex,
                  p_device=p_device, d_devices=list(d_devices), dtype='float32',
                  python=platform.python_version(), torch=torch.__version__, startup_ms=startup_ms,
                  workers=workers, worker_status=status_rows,
                  p_pid=p_proc.pid, d_pids={name: proc.pid for name, proc in d_procs.items()},
                  topology='1p2d', fault_injection=fault, route_trace=d_proxy.router.trace,
                  route_rejected_count=d_proxy.router.route_rejected_count,
                  route_rejection_attempts=d_proxy.router.route_rejection_attempts,
                  routed_by_worker={name: sum(history.count(name) for history in d_proxy.route_history.values())
                                    for name in d_proxy.proxies},
                  per_request_final_worker={name: history[-1] for name, history in d_proxy.route_history.items()
                                            if history},
                  worker_health={'prefill': dict(health='ready', inflight=0), **d_proxy.status()},
                  all_prefill_ready=True,
                  all_decode_ready=all(row.health == 'ready' for row in d_proxy.router.workers.values()),
                  source_sha256={name: hashlib.sha256(
                      (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
                       ('verify_pd_process_1p2d.py', 'pd_process.py', 'pd_runtime.py',
                       'pd_router.py', 'pd_state.py')})
    if fault:
        request = report['requests'].get(fault['request_id'], {})
        routes = [row for row in d_proxy.router.trace
                  if row.get('event') == 'routed' and row.get('request_id') == fault['request_id']]
        report['fault_control_ok'] = bool(
            request.get('status') == 'finished' and request.get('output_match') is True
            and request.get('release_ack') is True and not report.get('outstanding')
            and len({row.get('worker') for row in routes}) >= 2)
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--p-device', default='npu:0')
    parser.add_argument('--d-devices', default='npu:1,npu:2')
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--max-inflight', type=int, default=3)
    parser.add_argument('--max-inflight-bytes', type=int, default=64 * 1024 * 1024)
    parser.add_argument('--prefill-capacity', type=int)
    parser.add_argument('--stress-max-new-tokens', type=int, default=32)
    parser.add_argument('--capacity-stress', action='store_true')
    parser.add_argument('--failover-stage', choices=('after_reserve_before_import',))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, args.p_device, tuple(args.d_devices.split(',')), args.capacity,
                 args.budget, args.max_inflight, args.output, args.capacity_stress,
                 args.failover_stage, None, args.max_inflight_bytes, args.prefill_capacity,
                 args.stress_max_new_tokens)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report.get('passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
