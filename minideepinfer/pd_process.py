"""Independent-process P/D workers and parent-side queue proxies."""

import json
import os
import queue
import signal
import sys
import threading
import time

from .model_runner import ModelRunner
from .pd_codec import decode_state, encode_state
from .pd_runtime import DecodeWorker, PrefillWorker
from .pd_state import model_identity
from .pd_router import PDDecodeRouter


def worker_entry(target, parent_pid, stage, role, fault_clock, args):
    if sys.platform.startswith('linux'):
        import ctypes
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise RuntimeError('cannot arm parent death signal')
        if os.getppid() != parent_pid:
            return
    if stage == 'before_ready_' + role:
        fault_clock.value = time.perf_counter_ns()
        raise SystemExit(71)
    target(*args)


def prefill_process_main(model_directory, device, capacity, budget, inbox, events, ready, status,
                         worker_name='prefill', kv_format=None):
    try:
        runner = ModelRunner.from_pretrained(model_directory, device, __import__('torch').float32, capacity, kv_format=kv_format)
        worker = PrefillWorker(runner, model_identity(model_directory), events, capacity, budget,
                               encode_state_fn=encode_state)
        worker.inbox = inbox
        ready.put(dict(event="ready", worker=worker_name, pid=os.getpid(), device=device,
                       model_id=worker.model_id, protocol=1))
        worker.run()
        # STOP ends consumption by the coordinator, including obsolete exports.
        events.cancel_join_thread()
        clean = (worker.pool.free_count == capacity and not runner._prefixes
                 and not runner.cache.linear_states and not worker.unsafe)
        status.put(dict(worker=worker_name, clean=clean, pid=os.getpid()))
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        ready.put(dict(event="error", worker=worker_name, pid=os.getpid(), error=message))
        events.put(dict(event="worker_failed", worker=worker_name, pid=os.getpid(),
                        error=message, unsafe=True))
        status.put(dict(worker=worker_name, clean=False, pid=os.getpid()))


def decode_process_main(model_directory, device, capacity, inbox, events, ready, status,
                        worker_name='decode', kv_format=None):
    try:
        runner = ModelRunner.from_pretrained(model_directory, device, __import__('torch').float32, capacity, kv_format=kv_format)
        worker = DecodeWorker(runner, model_identity(model_directory), events, capacity,
                              capture_logits=True, decode_state_fn=decode_state)
        worker.inbox = inbox
        ready.put(dict(event="ready", worker=worker_name, pid=os.getpid(), device=device,
                       model_id=worker.model_id, protocol=1))
        worker.run()
        events.cancel_join_thread()
        clean = (worker.pool.free_count == capacity and not runner._prefixes
                 and not runner.cache.linear_states and not worker.unsafe)
        status.put(dict(worker=worker_name, clean=clean, pid=os.getpid()))
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        ready.put(dict(event="error", worker=worker_name, pid=os.getpid(), error=message))
        events.put(dict(event="worker_failed", worker=worker_name, pid=os.getpid(),
                        error=message, unsafe=True))
        status.put(dict(worker=worker_name, clean=False, pid=os.getpid()))


class ProcessProxy:
    def __init__(self, inbox, process, events=None, worker_name=None):
        self.inbox, self.process = inbox, process
        self.events = events
        self.worker_name = worker_name
        self.exit_requested = False
        self.escalation = None

    def start(self):
        return None

    def stop(self):
        if not self.exit_requested and self.is_alive():
            self.inbox.put(dict(cmd="stop"))
            self.exit_requested = True

    def join(self, timeout=10):
        self.process.join(timeout)
        for method in ('terminate', 'kill'):
            if not self.is_alive():
                break
            self.escalation = method
            getattr(self.process, method)()
            self.process.join(2)

    def is_alive(self):
        return self.process.is_alive()

    def submit(self, request_id, prompt_ids, max_new_tokens, eos_token_id):
        self.inbox.put(dict(cmd="submit", request_id=request_id, prompt_ids=tuple(prompt_ids),
                            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id))

    def release(self, request_id):
        self.inbox.put(dict(cmd="release", request_id=request_id))

    def cancel(self, request_id):
        self.inbox.put(dict(cmd="cancel", request_id=request_id))

    def reserve(self, request_id, prompt_len, max_new_tokens, eos_token_id, handoff_id=None):
        self.inbox.put(dict(cmd="reserve", request_id=request_id, prompt_len=prompt_len,
                            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
                            handoff_id=handoff_id or request_id))

    def import_state(self, request_id, state):
        self.inbox.put(dict(cmd="import", request_id=request_id, state=state))


class RoutedDecodeProxy:
    """ProcessProxy-compatible adapter for multiple decode processes."""

    def __init__(self, proxies, capacities, event_sink=None, event_queues=None):
        if set(proxies) != set(capacities) or not proxies:
            raise ValueError('decode proxies and capacities must have the same non-empty names')
        self.proxies = dict(proxies)
        self.router = PDDecodeRouter(capacities)
        self.assignments = {}
        self.route_history = {}
        self.event_sink = event_sink
        self.event_queues = event_queues or {}
        if set(self.event_queues) - set(self.proxies):
            raise ValueError('event queues must use known decode worker names')
        self.event_stop = threading.Event()
        self.event_threads = []

    def start(self):
        for proxy in self.proxies.values():
            proxy.start()
        if self.event_sink is not None:
            for name, channel in self.event_queues.items():
                thread = threading.Thread(target=self._forward_events,
                                          args=(name, channel), daemon=True)
                thread.start()
                self.event_threads.append(thread)

    def stop(self):
        for proxy in self.proxies.values():
            proxy.stop()
        self.event_stop.set()

    def join(self, timeout=10):
        for proxy in self.proxies.values():
            proxy.join(timeout)
        for thread in self.event_threads:
            thread.join(timeout)

    def is_alive(self):
        return any(proxy.is_alive() for proxy in self.proxies.values())

    def reserve(self, request_id, prompt_len, max_new_tokens, eos_token_id, handoff_id=None):
        slots = prompt_len + max_new_tokens - 1
        try:
            worker = self.router.choose(request_id, slots)
        except Exception as error:
            if self.event_sink is None:
                raise
            self.event_sink.put(dict(event='reserved', request_id=request_id, ok=False,
                                     reason=str(error)))
            return
        self.assignments[request_id] = worker
        self.route_history.setdefault(request_id, []).append(worker)
        self.proxies[worker].reserve(request_id, prompt_len, max_new_tokens,
                                     eos_token_id, handoff_id=handoff_id)

    def import_state(self, request_id, state):
        self._proxy_for(request_id).import_state(request_id, state)

    def release(self, request_id):
        proxy = self._proxy_for(request_id)
        proxy.release(request_id)
        self.router.release(request_id, self.assignments.pop(request_id))

    def cancel(self, request_id):
        worker = self.assignments.get(request_id)
        if worker is None:
            for proxy in self.proxies.values():
                proxy.cancel(request_id)
            return
        self.proxies[worker].cancel(request_id)

    def mark_failed(self, worker, error):
        return self.router.mark_failed(worker, error)

    def failover(self, request_id, prompt_len=None, max_new_tokens=None, eos_token_id=None,
                 handoff_id=None):
        old_worker = self.assignments[request_id]
        required = ((prompt_len + max_new_tokens - 1) if prompt_len is not None else 1)
        new_worker = self.router.failover(request_id, required, failed_worker=old_worker)
        self.assignments[request_id] = new_worker
        self.route_history.setdefault(request_id, []).append(new_worker)
        if prompt_len is not None:
            self.proxies[new_worker].reserve(request_id, prompt_len, max_new_tokens,
                                             eos_token_id, handoff_id=handoff_id)
        return new_worker

    def status(self):
        return self.router.status()

    def _proxy_for(self, request_id):
        try:
            return self.proxies[self.assignments[request_id]]
        except KeyError as error:
            raise KeyError(f'no decode worker assigned to {request_id}') from error

    def _forward_events(self, worker, channel):
        while not self.event_stop.is_set():
            try:
                event = channel.get(timeout=0.05)
            except Exception:
                continue
            if event.get('event') in ('failed', 'worker_failed'):
                event = dict(event, worker=worker)
            if event.get('event') in ('finished', 'cancelled'):
                self.router.release(event.get('request_id'), worker)
                self.assignments.pop(event.get('request_id'), None)
            self.event_sink.put(event)


class RoutedPrefillProxy:
    """ProcessProxy-compatible adapter for multiple prefill processes."""

    def __init__(self, proxies, event_sink=None, event_queues=None):
        if not proxies:
            raise ValueError('at least one prefill proxy is required')
        self.proxies = dict(proxies)
        self.assignments = {}
        self.route_history = {}
        self.inflight = {name: 0 for name in self.proxies}
        self.health = {name: 'ready' for name in self.proxies}
        self.event_sink = event_sink
        self.event_queues = event_queues or {}
        self.event_stop = threading.Event()
        self.event_threads = []

    def start(self):
        for proxy in self.proxies.values():
            proxy.start()
        if self.event_sink is not None:
            for name, channel in self.event_queues.items():
                thread = threading.Thread(target=self._forward_events,
                                          args=(name, channel), daemon=True)
                thread.start()
                self.event_threads.append(thread)

    def stop(self):
        for proxy in self.proxies.values():
            proxy.stop()
        self.event_stop.set()

    def join(self, timeout=10):
        for proxy in self.proxies.values():
            proxy.join(timeout)
        for thread in self.event_threads:
            thread.join(timeout)

    def is_alive(self):
        return any(proxy.is_alive() for proxy in self.proxies.values())

    def submit(self, request_id, prompt_ids, max_new_tokens, eos_token_id):
        candidates = [name for name in self.proxies if self.health[name] == 'ready']
        if not candidates:
            raise RuntimeError('no healthy prefill worker')
        worker = min(candidates, key=lambda name: (self.inflight[name], name))
        self.assignments[request_id] = worker
        self.route_history.setdefault(request_id, []).append(worker)
        self.inflight[worker] += 1
        self.proxies[worker].submit(request_id, prompt_ids, max_new_tokens, eos_token_id)

    def release(self, request_id):
        worker = self.assignments.pop(request_id, None)
        if worker is None:
            return
        self.proxies[worker].release(request_id)
        self.inflight[worker] = max(0, self.inflight[worker] - 1)

    def cancel(self, request_id):
        worker = self.assignments.get(request_id)
        if worker is None:
            for proxy in self.proxies.values():
                proxy.cancel(request_id)
            return
        self.proxies[worker].cancel(request_id)

    def mark_failed(self, worker, error):
        self.health[worker] = 'failed'
        return sorted(request_id for request_id, assigned in self.assignments.items()
                      if assigned == worker)

    def status(self):
        return {name: dict(health=self.health[name], inflight=self.inflight[name])
                for name in self.proxies}

    def _forward_events(self, worker, channel):
        while not self.event_stop.is_set():
            try:
                event = channel.get(timeout=0.05)
            except Exception:
                continue
            if event.get('event') in ('failed', 'worker_failed'):
                event = dict(event, worker=worker)
            self.event_sink.put(event)


def get_ready(ready, timeout=60, processes=None, expected=None):
    expected = set(expected or ("prefill", "decode"))
    rows = {}
    deadline = time.time() + timeout
    while expected - set(rows) and time.time() < deadline:
        for role, proc in (processes or {}).items():
            if proc.exitcode is not None:
                raise RuntimeError(f'{role} exited before ready handshake: {proc.exitcode}')
        try:
            event = ready.get(timeout=min(1, max(0.01, deadline - time.time())))
        except queue.Empty:
            continue
        if event.get("event") == "error":
            raise RuntimeError(f"{event.get('worker')} worker failed: {event.get('error')}")
        if event.get("event") == "ready":
            rows[event["worker"]] = event
    if expected - set(rows):
        raise TimeoutError(f"workers not ready: {sorted(expected - set(rows))}")
    return rows


def collect_status(status, timeout=10, expected=None):
    rows = {}
    expected = set(expected or ('prefill', 'decode'))
    deadline = time.time() + timeout
    while expected - set(rows) and time.time() < deadline:
        try:
            row = status.get(timeout=0.2)
        except queue.Empty:
            continue
        rows[row["worker"]] = row
    return rows
