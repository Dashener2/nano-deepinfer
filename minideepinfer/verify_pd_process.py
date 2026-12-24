"""Independent-process 1P1D: spawn resident P/D workers, explicit wire protocol."""

import argparse
import hashlib
import json
import multiprocessing
import os
import threading
from pathlib import Path
import platform
import time
import uuid

import torch

from .model_runner import ModelRunner
from .pd_process import (ProcessProxy, collect_status, decode_process_main,
                         get_ready, prefill_process_main, worker_entry)
from .pd_runtime import PDCoordinator, local_reference
from .pd_state import model_identity


def prompt_ids(tokenizer, count=96):
    text = ("A prefill worker computes the prompt state. A decode worker imports that state "
            "and continues generating while the prefill worker starts the next request. ")
    base = tokenizer.encode(text, add_special_tokens=False)
    ids = base
    while len(ids) < count:
        ids = ids + base
    return tuple(ids[:count])


def workload(tokenizer):
    return [
        dict(name="A", prompt_ids=prompt_ids(tokenizer, 96), max_new_tokens=12,
             eos_token_id=None, arrival_ms=0),
        dict(name="B", prompt_ids=prompt_ids(tokenizer, 64), max_new_tokens=10,
             eos_token_id=None, arrival_ms=0),
        dict(name="C", prompt_ids=prompt_ids(tokenizer, 32), max_new_tokens=8,
             eos_token_id=None, arrival_ms=300),
    ]


def write_report(output, report):
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + '.partial')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(output)


def shutdown(proxies, channels, status_rows):
    for proxy in proxies:
        proxy.stop()
    for proxy in proxies:
        proxy.join(3)
    result = dict(parent_stopped_accepting=True, worker_exit_requested={},
                  worker_exit_observed={}, escalation={}, resource_confidence={})
    for role, prefix, proxy in zip(('prefill', 'decode'), ('p', 'd'), proxies):
        alive = proxy.is_alive()
        result[prefix + '_alive_final'] = alive
        result[prefix + '_exitcode'] = proxy.process.exitcode
        result['worker_exit_requested'][role] = proxy.exit_requested
        result['worker_exit_observed'][role] = not alive
        result['escalation'][role] = proxy.escalation
        clean = status_rows.get(role, {}).get('clean') and proxy.process.exitcode == 0
        result['resource_confidence'][role] = 'confirmed' if clean else 'unknown'
    result['orphan_risk'] = any(not v for v in result['worker_exit_observed'].values())
    result['session_end_ns'] = time.perf_counter_ns()
    for channel in channels:
        channel.cancel_join_thread()
        channel.close()
    return result


def run(model_directory, p_device="npu:0", d_device="npu:1", capacity=512, budget=32,
        max_inflight=2, max_inflight_bytes=64 * 1024 * 1024, output=None,
        cancel_after=None, capacity_stress=False, corrupt_state=False,
        fault_worker=None, fault_after_ms=800, fault_stage=None, supervisor=None, kv_format='fp32'):
    from transformers import AutoTokenizer
    from .models.qwen3_5 import Qwen3_5Config

    session_id = uuid.uuid4().hex
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    if capacity_stress:
        work = [dict(name=f"L{i}", prompt_ids=prompt_ids(tokenizer, 200), max_new_tokens=32,
                     eos_token_id=None, arrival_ms=i * 20) for i in range(4)]
    else:
        work = workload(tokenizer)
    config = Qwen3_5Config.from_dict(json.loads((Path(model_directory) / "config.json").read_text()))
    model_id = model_identity(model_directory)
    context = multiprocessing.get_context("spawn")
    fault_clock = context.Value('q', 0)
    events, ready, status = context.Queue(), context.Queue(), context.Queue()
    p_inbox, d_inbox = context.Queue(), context.Queue()
    def process(target, role, args):
        return context.Process(target=worker_entry, args=(target, os.getpid(), fault_stage,
                               role, fault_clock, args), daemon=True)
    p_proc = process(prefill_process_main, 'prefill', (model_directory, p_device, capacity,
                     budget, p_inbox, events, ready, status, 'prefill', kv_format))
    d_proc = process(decode_process_main, 'decode', (model_directory, d_device, capacity,
                     d_inbox, events, ready, status, 'decode', kv_format))
    p_proxy, d_proxy = ProcessProxy(p_inbox, p_proc), ProcessProxy(d_inbox, d_proc)
    channels = (events, ready, status, p_inbox, d_inbox)
    started = time.perf_counter_ns()
    p_proc.start(); d_proc.start()
    # Only children read inboxes. Drop the parent's inherited reader so a
    # feeder writing a stale import can see EOF/EPIPE when its child dies.
    for inbox in (p_inbox, d_inbox):
        inbox._ignore_epipe = True
        inbox._reader.close()
    try:
        workers = get_ready(ready, timeout=120, processes={'prefill': p_proc, 'decode': d_proc})
        if any(workers[name]["model_id"] != model_id for name in ("prefill", "decode")):
            raise RuntimeError("worker model identity does not match the parent checkpoint")
    except Exception as error:
        detected = time.perf_counter_ns()
        report = dict(session_id=session_id, passed=False, error=str(error), fault_stage=fault_stage, requests={},
                      p_pid=p_proc.pid, d_pid=d_proc.pid, start_ns=started, detected_ns=detected,
                      startup_ms=(detected-started)/1e6, clean_prefill=False, clean_decode=False)
        report.update(shutdown((p_proxy, d_proxy), channels, {}), origin_ns=fault_clock.value or None)
        prefix = 'p' if fault_stage == 'before_ready_prefill' else 'd'
        report['fault_control_ok'] = bool(fault_clock.value and report[prefix+'_exitcode'] == 71
                                          and not report['orphan_risk'])
        write_report(output, report)
        if fault_stage in ('before_ready_prefill', 'before_ready_decode'):
            return report
        raise
    startup_ms = (time.perf_counter_ns() - started) / 1e6
    stopped = threading.Event()
    def watch():
        sent = set()
        while not stopped.wait(0.1):
            for role, proxy in (('prefill', p_proxy), ('decode', d_proxy)):
                if role not in sent and not proxy.exit_requested and not proxy.is_alive():
                    sent.add(role)
                    coordinator.exit_events.put(dict(event='worker_failed', worker=role, pid=proxy.process.pid,
                                    error=f'{role} exited with code {proxy.process.exitcode}', unsafe=True))
    watcher = threading.Thread(target=watch, daemon=True)
    status_rows = {}

    def clean():
        rows = collect_status(status, timeout=1)
        status_rows.update(rows)
        return (rows.get("prefill", {}).get("clean", False),
                rows.get("decode", {}).get("clean", False))

    reference_model = {}

    def reference(prompt, max_new, eos):
        if "runner" not in reference_model:
            reference_model["runner"] = ModelRunner.from_pretrained(
                model_directory, p_device, torch.float32, capacity)
        return local_reference(reference_model['runner'].model, prompt, max_new, eos, capacity, budget, kv_format)

    state_filter = None
    if corrupt_state:
        def state_filter(packet):
            return {"meta": packet["meta"], "payload": packet["payload"][:-4]}
    coordinator = PDCoordinator(
        None, None, model_id, capacity=capacity, capture_logits=True,
        max_inflight=max_inflight, max_inflight_bytes=max_inflight_bytes, budget=budget,
        prefill_worker=p_proxy, decode_worker=d_proxy, events=events,
        model_config=config, reference_fn=reference, clean_fn=clean, state_filter=state_filter)
    coordinator.start()
    watcher.start()
    fault_stop = threading.Event()
    fault = [None]
    if fault_worker:
        def inject():
            if fault_stop.wait(fault_after_ms / 1000):
                return
            target = p_proc if fault_worker == "prefill" else d_proc
            fault[0] = f"terminated {fault_worker} pid {target.pid}"
            target.terminate()
        threading.Thread(target=inject, daemon=True).start()

    # At injection barriers observe the real child exit before delivering its
    # fault. Prioritize that notification over already queued data/ACKs.
    def stage_hook(stage, name):
        if supervisor and stage == 'after_import_before_ack':
            supervisor.send(dict(p_pid=p_proc.pid, d_pid=d_proc.pid, request_id=name,
                                 handoff_id=name, delivered_tokens=0, startup_ms=startup_ms,
                                 session_id=session_id,
                                 owners=dict(source='prefill', staging='parent', target='decode')))
            if not supervisor.poll(15):
                raise TimeoutError('supervisor missed parent death barrier')
            raise RuntimeError('supervisor disconnected')
        if fault_stage == 'prefill_cancel_ack' and stage == 'before_decode_cancel_ack':
            return True
        expected_stage = 'cancel_sent' if fault_stage == 'duplicate_fault' else fault_stage
        if stage != expected_stage or fault[0]:
            return False
        origin = time.perf_counter_ns()
        role, proc = ('prefill', p_proc) if stage == 'after_prefill_export' else ('decode', d_proc)
        proc.terminate()
        proc.join(3)
        if proc.exitcode is None:
            raise RuntimeError(f'injected {role} termination not observed')
        fault[0] = dict(stage=stage, request_id=name, handoff_id=name, origin_ns=origin)
        if stage in ('after_import_before_ack', 'after_prefill_export'):
            fault[0]['owners'] = dict(source='prefill', staging='parent',
                                target='decode' if stage == 'after_import_before_ack' else None)
        event = dict(event='worker_failed', worker=role, request_id=name, origin_ns=origin,
                     error=f'{role} exited with code {proc.exitcode}')
        coordinator.exit_events.put(event)
        if fault_stage == 'duplicate_fault':
            coordinator.exit_events.put(event.copy())
        return True

    if fault_stage:
        if fault_stage in ('before_cancel', 'cancel_sent', 'prefill_cancel_ack', 'duplicate_fault'):
            cancel_after = {'A': 0}
    try:
        report = coordinator.run(work, cancel_after=cancel_after, timeout_seconds=300,
                                 stage_hook=stage_hook if fault_stage else None)
    finally:
        fault_stop.set()
        stopped.set()
        watcher.join(timeout=2)
        exit_report = shutdown((p_proxy, d_proxy), channels, status_rows)
    report.update(exit_report)
    report.update(
        model=Path(model_directory).name, p_device=p_device, d_device=d_device,
        session_id=session_id,
        dtype="float32", python=platform.python_version(), torch=torch.__version__,
        protocol_version=1 if kv_format == 'fp32' else 2, kv_format=kv_format, model_id=model_id, capacity=capacity, budget=budget,
        startup_ms=startup_ms,
        workers=workers, worker_status=status_rows,
        p_pid=p_proc.pid, d_pid=d_proc.pid,
        fault_injection=fault[0], corrupt_state=corrupt_state, fault_stage=fault_stage,
        scope="independent P/D processes on two logical Ascend devices; host-staged "
              "versioned state protocol; no RDMA or multi P/D claim",
        workload=work,
        source_sha256={"minideepinfer/" + name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest() for name in
            ("verify_pd_process.py", "pd_process.py", "pd_codec.py", "pd_runtime.py",
             "pd_state.py", "model_runner.py", "planning.py", "engine.py", "kv_cache.py",
             "hybrid_cache.py", "tensor_cache.py", "models/qwen3_5.py")},
    )
    if p_device.startswith("npu") or d_device.startswith("npu"):
        import torch_npu
        report["torch_npu"] = torch_npu.__version__
    report["checkpoint_config_sha256"] = hashlib.sha256(
        (Path(model_directory) / "config.json").read_bytes()).hexdigest()
    if fault_stage or corrupt_state or fault_worker:
        role = 'prefill' if fault_stage == 'after_prefill_export' else (fault_worker or 'decode')
        report['fault_control_ok'] = bool(report['faults'].get(role) and not report['orphan_risk']
                                          and not report['outstanding'] and not report['passed'])
    write_report(output, report)
    return report


def parent_death_probe(options):
    # A dedicated Linux subreaper can waitpid both adopted workers and record
    # their actual exit status even after the coordinator receives SIGKILL.
    import ctypes
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise RuntimeError('subreaper setup failed')
    ctx = multiprocessing.get_context('spawn')
    reader, writer = ctx.Pipe()
    parent = ctx.Process(target=run, kwargs=dict(options, output=None, supervisor=writer))
    parent.start()
    writer.close()
    try:
        if not reader.poll(120):
            raise TimeoutError('parent did not reach import barrier')
        report = reader.recv()
        origin = time.perf_counter_ns()
        parent.kill()
        parent.join(5)
        report.update(fault_stage='parent_death_after_import', origin_ns=origin,
                      detected_ns=time.perf_counter_ns(), parent_exitcode=parent.exitcode,
                      resource_confidence={'prefill':'unknown', 'decode':'unknown'}, passed=False)
        for prefix in ('p', 'd'):
            pid = report[prefix+'_pid']
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                reaped, status = os.waitpid(pid, os.WNOHANG)
                if reaped:
                    break
                time.sleep(.02)
            report[prefix+'_alive_final'] = not bool(reaped)
            report[prefix+'_exitcode'] = os.waitstatus_to_exitcode(status) if reaped else None
            if not reaped:
                import signal
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
        report.update(orphan_risk=report['p_alive_final'] or report['d_alive_final'],
                      session_end_ns=time.perf_counter_ns())
        report['fault_control_ok'] = all(report[k] == -9 for k in ('parent_exitcode','p_exitcode','d_exitcode'))
        write_report(options['output'], report)
        return report
    finally:
        reader.close()
        if parent.is_alive():
            parent.kill()
        parent.join(5)



def run_direct_transport(model_directory, p_device, d_device, capacity, budget,
                         output, kv_format, transport, cancel_after=None):
    """Integrated explicit data-plane backend; host_staging remains the legacy path."""
    from transformers import AutoTokenizer
    from .pd_direct import PDSession
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    work = workload(tokenizer)
    session = PDSession(model_directory, [p_device, d_device], np=1,
                        capacity=capacity, budget=budget, timeout=300)
    report = session.run(work, fmt=kv_format, backend=transport, validate=True,
                         cancel_after=cancel_after)
    resources = {str(k): v for k, v in report.get("resources", {}).items()}
    rows = {}
    for name, row in report["requests"].items():
        cancelled = bool(row.get("cancelled"))
        clean_source = bool(resources.get(str(row.get("source")), {}).get("clean", False))
        clean_target = bool(resources.get(str(row.get("target")), {}).get("clean", False))
        rows[name] = dict(
            status="cancelled" if cancelled else "finished",
            finish="cancelled" if cancelled else "length",
            output=list(row.get("tokens", [])),
            output_match=None if cancelled else bool(report.get("validate", False)),
            numerical_logits_checked=bool(report.get("validate", False)) and not cancelled,
            first_logits_max_abs=row.get("logit_error"),
            state_checks=row.get("state_checks"),
            release_ack=bool(row.get("released") is not None),
            clean=bool(clean_source and clean_target),
            source=row.get("source"), target=row.get("target"),
            handoff_ms=((row.get("restored", row.get("ack", 0)) - row.get("ready", 0)) / 1e6
                        if row.get("restored") else None),
            transfer_ms=(row.get("recv", {}).get("event_ms") if row.get("recv") else None),
            first_delivery_ms=((row["deliveries"][0] - row["arrival"]) / 1e6
                               if row.get("deliveries") else None),
            e2e_ms=((row["deliveries"][-1] - row["arrival"]) / 1e6
                    if row.get("deliveries") else None),
            delivered_tokens=len(row.get("tokens", [])),
        )
    session.close()
    report.update(
        backend=transport, transport_path=transport, transport=transport, dtype="float32",
        p_device=p_device, d_device=d_device, kv_format=kv_format,
        protocol_version=2 if kv_format != "fp32" else 1,
        requests=rows,
        passed=all(row["status"] in ("finished", "cancelled") and row["clean"]
                   and (row["output_match"] is not False) for row in rows.values()),
        outputs_match_reference=all(row["output_match"] is not False for row in rows.values()),
        numerical_logits_checked=all(row["numerical_logits_checked"] for row in rows.values()),
        clean_prefill=bool(resources.get("0", {}).get("clean", False)),
        clean_decode=bool(resources.get("1", {}).get("clean", False)),
        workers_stopped=True,
        scope="integrated PDSession HCCL P2P data plane; source and target payloads stay on NPU",
    )
    write_report(output, report)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--p-device", default="npu:0")
    parser.add_argument("--d-device", default="npu:1")
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--max-inflight-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--cancel", help="request name to cancel")
    parser.add_argument("--cancel-after-ms", type=int, default=900)
    parser.add_argument("--capacity-stress", action="store_true")
    parser.add_argument("--corrupt-state", action="store_true")
    parser.add_argument("--fault-worker", choices=("prefill", "decode"))
    parser.add_argument("--fault-after-ms", type=int, default=800)
    parser.add_argument('--kv-format', choices=('fp32', 'int8_head', 'int8_group'), default='fp32')
    parser.add_argument('--fault-stage', choices=('before_ready_prefill', 'before_ready_decode',
                        'after_import_before_ack', 'cancel_sent', 'prefill_cancel_ack', 'after_finished',
                        'parent_death_after_import', 'before_cancel', 'duplicate_fault', 'after_prefill_export'))
    parser.add_argument('--transport', choices=('host_staging', 'hccl_p2p'), default='host_staging')
    parser.add_argument("--output", type=Path, default=Path("outputs/pd-process.json"))
    args = parser.parse_args()
    cancel_after = {args.cancel: args.cancel_after_ms} if args.cancel else None
    if args.transport == "hccl_p2p":
        result = run_direct_transport(args.model, args.p_device, args.d_device,
                                      args.capacity, args.budget, args.output,
                                      args.kv_format, args.transport, cancel_after)
        print(f"backend={result['backend']} passed={result['passed']} clean="
              f"{result['clean_prefill'] and result['clean_decode']}")
        return 0 if result.get("passed") else 1
    if args.fault_stage == 'parent_death_after_import':
        result = parent_death_probe(dict(model_directory=args.model, p_device=args.p_device,
                                 d_device=args.d_device, capacity=args.capacity, budget=args.budget,
                                 max_inflight=args.max_inflight, max_inflight_bytes=args.max_inflight_bytes,
                                 output=args.output, fault_stage=args.fault_stage))
        print(result)
        return 1
    report = run(args.model, args.p_device, args.d_device, args.capacity, args.budget,
                 args.max_inflight, args.max_inflight_bytes, args.output, cancel_after,
                 args.capacity_stress, args.corrupt_state, args.fault_worker,
                 args.fault_after_ms, args.fault_stage, kv_format=args.kv_format)
    report['backend'] = 'host_staging'
    report['transport'] = 'host_staging'
    write_report(args.output, report)
    for name, row in report["requests"].items():
        print(f"{name}: {row['status']} tokens={row['output_tokens']} "
              f"match={row.get('output_match')} logits={row.get('first_logits_max_abs')} "
              f"release_ack={row.get('release_ack')}")
    print(f"p_pid={report['p_pid']} d_pid={report['d_pid']} "
          f"startup={report['startup_ms']:.1f}ms passed={report['passed']} "
          f"clean={report['clean_prefill'] and report['clean_decode']}")
    return 0 if report.get('passed') else 1


if __name__ == "__main__":
    raise SystemExit(main())
