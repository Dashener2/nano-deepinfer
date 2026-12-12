"""Run a real multi-process PD topology on the requested NPU devices."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import threading
import time
import uuid

import torch

from .model_runner import ModelRunner
from .pd_process import (ProcessProxy, RoutedDecodeProxy, RoutedPrefillProxy,
                         collect_status, decode_process_main, get_ready,
                         prefill_process_main, worker_entry)
from .pd_runtime import PDCoordinator, local_reference
from .pd_state import model_identity
from .pd_topology import TOPOLOGIES
from .verify_pd_process import prompt_ids, workload, write_report


def run(model_directory, topology, devices, capacity=512, budget=32, max_inflight=4,
        output=None, capacity_stress=False):
    prefill_count, decode_count = TOPOLOGIES[topology]
    if decode_count == 0:
        raise ValueError('4colocated requires a separate colocated benchmark')
    if len(devices) != prefill_count + decode_count:
        raise ValueError(f'{topology} requires {prefill_count + decode_count} devices')
    from transformers import AutoTokenizer
    from .models.qwen3_5 import Qwen3_5Config

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    work = ([dict(name=f'L{i}', prompt_ids=prompt_ids(tokenizer, 200), max_new_tokens=32,
                  eos_token_id=None, arrival_ms=i * 20) for i in range(4)]
            if capacity_stress else workload(tokenizer))
    config = Qwen3_5Config.from_dict(json.loads((Path(model_directory) / 'config.json').read_text()))
    model_id = model_identity(model_directory)
    context = multiprocessing.get_context('spawn')
    events, ready, status = context.Queue(), context.Queue(), context.Queue()
    fault_clock = context.Value('q', 0)

    def make_process(target, role, args):
        return context.Process(target=worker_entry,
                               args=(target, __import__('os').getpid(), None, role,
                                     fault_clock, args), daemon=True)

    p_names = [f'prefill-{i}' for i in range(prefill_count)]
    d_names = [f'decode-{i}' for i in range(decode_count)]
    p_inboxes = {name: context.Queue() for name in p_names}
    p_events = {name: context.Queue() for name in p_names}
    d_inboxes = {name: context.Queue() for name in d_names}
    d_events = {name: context.Queue() for name in d_names}
    processes = {}
    for index, name in enumerate(p_names):
        processes[name] = make_process(
            prefill_process_main, name,
            (model_directory, devices[index], capacity, budget, p_inboxes[name],
             p_events[name], ready, status, name))
    for index, name in enumerate(d_names):
        processes[name] = make_process(
            decode_process_main, name,
            (model_directory, devices[prefill_count + index], capacity, d_inboxes[name],
             d_events[name], ready, status, name))
    p_proxy = RoutedPrefillProxy(
        {name: ProcessProxy(p_inboxes[name], processes[name]) for name in p_names},
        event_sink=events, event_queues=p_events)
    d_proxy = RoutedDecodeProxy(
        {name: ProcessProxy(d_inboxes[name], processes[name]) for name in d_names},
        {name: capacity for name in d_names}, event_sink=events, event_queues=d_events)
    started = time.perf_counter_ns()
    for process_obj in processes.values():
        process_obj.start()
    for inbox in (*p_inboxes.values(), *d_inboxes.values()):
        inbox._ignore_epipe = True
        inbox._reader.close()
    expected = tuple((*p_names, *d_names))
    workers = get_ready(ready, timeout=240, processes=processes, expected=expected)
    if any(workers[name]['model_id'] != model_id for name in expected):
        raise RuntimeError('worker model identity does not match parent checkpoint')
    startup_ms = (time.perf_counter_ns() - started) / 1e6
    status_rows = {}

    def clean():
        rows = collect_status(status, timeout=3, expected=expected)
        status_rows.update(rows)
        return (all(rows.get(name, {}).get('clean', False) for name in p_names),
                all(rows.get(name, {}).get('clean', False) for name in d_names))

    reference_model = {}

    def reference(prompt, max_new, eos):
        if 'runner' not in reference_model:
            reference_model['runner'] = ModelRunner.from_pretrained(
                model_directory, devices[0], torch.float32, capacity)
        return local_reference(reference_model['runner'].model, prompt, max_new, eos, capacity)

    coordinator = PDCoordinator(None, None, model_id, capacity=capacity,
                                capture_logits=True, max_inflight=max_inflight,
                                budget=budget, prefill_worker=p_proxy, decode_worker=d_proxy,
                                events=events, model_config=config, reference_fn=reference,
                                clean_fn=clean)
    coordinator.start()
    stopped = threading.Event()

    def watch():
        proxies = {**p_proxy.proxies, **d_proxy.proxies}
        while not stopped.wait(.1):
            for name, proxy in proxies.items():
                if not proxy.exit_requested and not proxy.is_alive():
                    coordinator.exit_events.put(dict(event='worker_failed', worker=name,
                                                     pid=proxy.process.pid, unsafe=True,
                                                     error=f'{name} exited with code {proxy.process.exitcode}'))

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        report = coordinator.run(work, timeout_seconds=600)
    finally:
        stopped.set()
        watcher.join(2)
        p_proxy.stop(); d_proxy.stop()
        p_proxy.join(3); d_proxy.join(3)
        channels = (*p_inboxes.values(), *p_events.values(), *d_inboxes.values(),
                    *d_events.values(), events, ready, status)
        for channel in channels:
            channel.cancel_join_thread()
            channel.close()
    report.update(model=Path(model_directory).name, session_id=uuid.uuid4().hex,
                  topology=topology, devices=list(devices), dtype='float32',
                  python=platform.python_version(), torch=torch.__version__, startup_ms=startup_ms,
                  workers=workers, worker_status=status_rows,
                  p_pids={name: processes[name].pid for name in p_names},
                  d_pids={name: processes[name].pid for name in d_names},
                  prefill_routes=p_proxy.assignments, decode_routes=d_proxy.assignments,
                  decode_route_trace=d_proxy.router.trace,
                  worker_health={**p_proxy.status(), **d_proxy.status()},
                  all_prefill_ready=all(row['health'] == 'ready' for row in p_proxy.health.values()),
                  all_decode_ready=all(row.health == 'ready' for row in d_proxy.router.workers.values()),
                  source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                 for name in ('verify_pd_process_topology.py', 'pd_process.py',
                                              'pd_runtime.py', 'pd_router.py', 'pd_state.py')})
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--topology', choices=('1p2d', '2p1d', '2p2d', '1p3d', '3p1d'), required=True)
    parser.add_argument('--devices', required=True, help='comma-separated device list')
    parser.add_argument('--capacity', type=int, default=512)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--max-inflight', type=int, default=4)
    parser.add_argument('--capacity-stress', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model, args.topology, tuple(args.devices.split(',')), args.capacity,
                 args.budget, args.max_inflight, args.output, args.capacity_stress)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report.get('passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
