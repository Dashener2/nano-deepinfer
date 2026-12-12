"""Resident P/D workers, coordinator, explicit state handoff and 1P1D timeline."""

from dataclasses import dataclass, field
import queue
import threading
import time
from time import perf_counter_ns

from .engine import Request, Step
from .kv_cache import SlotPool
from .model_runner import ModelRunner
from .pd_state import import_state, validate_state
from .planning import plan_step


def prefill_request(runner, request, slots, budget=32):
    logits = None
    first = None
    start = 0
    while start < len(request.prompt_ids):
        step = plan_step(request, slots, start, min(budget, len(request.prompt_ids) - start))
        row = runner.forward_batch((step,))[0]
        request.num_cached_tokens += len(step.input_ids)
        if step.is_last_prompt_chunk:
            logits = row[-1].float().cpu()
            first = int(row[-1].argmax())
            request.output_ids.append(first)
        start = request.num_cached_tokens
    return request, first, logits


def local_reference(model, prompt, max_new_tokens, eos_token_id, capacity, budget=32, kv_format=None):
    """Full-prefix local path: output tokens plus first decode logits."""
    runner = ModelRunner(model, capacity, kv_format=kv_format)
    pool = SlotPool(capacity)
    slots = pool.reserve("reference", len(prompt) + max_new_tokens - 1)
    request = Request("reference", prompt, max_new_tokens, eos_token_id)
    try:
        request, first, _ = prefill_request(runner, request, slots, budget)
        first_logits = None
        if first != eos_token_id and max_new_tokens > 1:
            step = plan_step(request, slots, request.num_cached_tokens, 1, request.output_ids[-1])
            row = runner.forward_batch((step,))[0]
            first_logits = row[-1].float().cpu()
            request.num_cached_tokens += 1
            request.output_ids.append(int(row[-1].argmax()))
            while len(request.output_ids) < max_new_tokens:
                token = request.output_ids[-1]
                if token == eos_token_id:
                    break
                step = plan_step(request, slots, request.num_cached_tokens, 1, token)
                row = runner.forward_batch((step,))[0]
                request.num_cached_tokens += 1
                request.output_ids.append(int(row[-1].argmax()))
        return dict(tokens=list(request.output_ids), first_decode_logits=first_logits,
                    finish="eos" if request.output_ids[-1] == eos_token_id else "length")
    finally:
        runner.release("reference")
        pool.release("reference")


class PrefillWorker(threading.Thread):
    def __init__(self, runner, model_id, outbox, capacity, budget=32,
                 release_gate=None, release_entered=None, encode_state_fn=None):
        super().__init__(name="prefill-worker", daemon=True)
        self.runner, self.model_id, self.outbox = runner, model_id, outbox
        self.pool = SlotPool(capacity)
        self.inbox, self.pending, self.cancelled = queue.Queue(), {}, set()
        self.stop_event = threading.Event()
        self.budget = budget
        self.unsafe = False
        self.release_gate = release_gate
        self.release_entered = release_entered
        self.encode_state_fn = encode_state_fn

    def submit(self, request_id, prompt_ids, max_new_tokens, eos_token_id):
        self.inbox.put(dict(cmd="submit", request_id=request_id, prompt_ids=tuple(prompt_ids),
                            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id))

    def release(self, request_id):
        self.inbox.put(dict(cmd="release", request_id=request_id))

    def cancel(self, request_id):
        self.inbox.put(dict(cmd="cancel", request_id=request_id))

    def stop(self):
        self.inbox.put(dict(cmd="stop"))

    def _fail(self, request_id, error):
        self.outbox.put(dict(event="failed", request_id=request_id,
                             error=f"{type(error).__name__}: {error}"))

    def _release(self, request_id):
        self.pending.pop(request_id, None)
        self.runner.release(request_id)
        self.pool.release(request_id)

    def _prefill(self, command):
        request_id = command["request_id"]
        if self.unsafe:
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error="prefill worker is unsafe", unsafe=True))
            return
        if request_id in self.cancelled:
            self.outbox.put(dict(event="cancelled", request_id=request_id))
            return
        prompt = command["prompt_ids"]
        max_new = command["max_new_tokens"]
        eos = command["eos_token_id"]
        required = len(prompt) + max_new - 1
        try:
            slots = self.pool.reserve(request_id, required)
        except Exception as error:
            self._fail(request_id, error)
            return
        request = Request(request_id, prompt, max_new, eos)
        began = perf_counter_ns()
        try:
            request, first, _ = prefill_request(self.runner, request, slots, self.budget)
        except Exception as error:
            sync_error = None
            try:
                self.runner.synchronize()
            except Exception as failure:
                sync_error = failure
                self.unsafe = True
            if sync_error is None:
                self._release(request_id)
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error=f"{type(error).__name__}: {error}", worker="prefill",
                                 sync_error=None if sync_error is None else str(sync_error),
                                 unsafe=sync_error is not None))
            return
        ended = perf_counter_ns()
        if request_id in self.cancelled:
            self._release(request_id)
            self.outbox.put(dict(event="cancelled", request_id=request_id,
                                 source="prefill", prefill_start_ns=began, prefill_end_ns=ended))
            return
        if first == eos or max_new == 1:
            outputs = [first]
            self._release(request_id)
            self.outbox.put(dict(event="finished", request_id=request_id, outputs=outputs,
                                 source="prefill",
                                 finish="eos" if first == eos else "length",
                                 prefill_start_ns=began, prefill_end_ns=ended,
                                 p_prefill_ms=(ended - began) / 1e6,
                                 first_token=first, first_token_ns=ended,
                                 p_first_token_ns=ended))
            return
        from .pd_state import export_state
        export_start = perf_counter_ns()
        try:
            state = export_state(self.runner, request_id, slots, model_id=self.model_id,
                                 prompt_len=len(prompt), max_new_tokens=max_new,
                                 eos_token_id=eos, first_token=first)
        except Exception as error:
            sync_error = None
            try:
                self.runner.synchronize()
            except Exception as failure:
                sync_error = failure
                self.unsafe = True
            if sync_error is None:
                self._release(request_id)
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error=f"{type(error).__name__}: {error}", worker="prefill",
                                 sync_error=None if sync_error is None else str(sync_error),
                                 unsafe=sync_error is not None))
            return
        export_end = perf_counter_ns()
        self.pending[request_id] = state
        wire_state = self.encode_state_fn(state) if self.encode_state_fn is not None else state
        self.outbox.put(dict(event="prefilled", request_id=request_id, state=wire_state,
                             prefill_start_ns=began, prefill_end_ns=ended,
                             prefilled_ns=export_end,
                             p_prefill_ms=(ended - began) / 1e6,
                             export_ms=(export_end - export_start) / 1e6,
                             first_token=first, first_token_ns=ended,
                             nbytes=state["nbytes"]))

    def run(self):
        while not self.stop_event.is_set():
            try:
                command = self.inbox.get(timeout=0.05)
            except queue.Empty:
                continue
            kind = command.get("cmd")
            if kind == "stop":
                break
            if kind == "cancel":
                request_id = command["request_id"]
                self.cancelled.add(request_id)
                if request_id in self.pending:
                    self._release(request_id)
                self.outbox.put(dict(event="cancelled", request_id=request_id, source="prefill"))
                continue
            if kind == "release":
                request_id = command["request_id"]
                if self.release_gate is not None:
                    if self.release_entered is not None:
                        self.release_entered.set()
                    self.release_gate.wait()
                self._release(request_id)
                self.outbox.put(dict(event="released", request_id=request_id, source="prefill"))
                continue
            if kind == "submit":
                self._prefill(command)
        if not self.unsafe:
            for request_id in list(self.pending):
                self._release(request_id)
            self.runner.synchronize()


class DecodeWorker(threading.Thread):
    def __init__(self, runner, model_id, outbox, capacity, capture_logits=False,
                 decode_state_fn=None):
        super().__init__(name="decode-worker", daemon=True)
        self.runner, self.model_id, self.outbox = runner, model_id, outbox
        self.pool = SlotPool(capacity)
        self.inbox = queue.Queue()
        self.reservations, self.active = {}, {}
        self.stop_event = threading.Event()
        self.capture_logits = capture_logits
        self.decode_state_fn = decode_state_fn
        self.unsafe = False

    def reserve(self, request_id, prompt_len, max_new_tokens, eos_token_id, handoff_id=None):
        self.inbox.put(dict(cmd="reserve", request_id=request_id, prompt_len=prompt_len,
                            max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
                            handoff_id=handoff_id if handoff_id is not None else request_id))

    def import_state(self, request_id, state):
        self.inbox.put(dict(cmd="import", request_id=request_id, state=state))

    def cancel(self, request_id):
        self.inbox.put(dict(cmd="cancel", request_id=request_id))

    def stop(self):
        self.inbox.put(dict(cmd="stop"))

    def _release(self, request_id):
        self.reservations.pop(request_id, None)
        self.active.pop(request_id, None)
        self.runner.release(request_id)
        self.pool.release(request_id)

    def _reserve(self, command):
        request_id = command["request_id"]
        if self.unsafe:
            self.outbox.put(dict(event="reserved", request_id=request_id, ok=False,
                                 reason="worker unsafe"))
            return
        if request_id in self.reservations or request_id in self.active:
            self.outbox.put(dict(event="reserved", request_id=request_id, ok=False,
                                 reason="duplicate"))
            return
        required = command["prompt_len"] + command["max_new_tokens"] - 1
        try:
            slots = self.pool.reserve(request_id, required)
        except Exception as error:
            self.outbox.put(dict(event="reserved", request_id=request_id, ok=False,
                                 reason=f"{type(error).__name__}: {error}"))
            return
        self.reservations[request_id] = dict(
            slots=slots, prompt_len=command["prompt_len"],
            max_new_tokens=command["max_new_tokens"], eos=command["eos_token_id"],
            handoff_id=command.get("handoff_id", request_id))
        self.outbox.put(dict(event="reserved", request_id=request_id, ok=True,
                             reserved_ns=perf_counter_ns()))

    def _import(self, command):
        request_id = command["request_id"]
        if self.unsafe:
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error="decode worker is unsafe", worker="decode", unsafe=True))
            return
        reservation = self.reservations.get(request_id)
        if reservation is None:
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error="import without reservation", worker="decode",
                                 unsafe=False))
            return
        state = (self.decode_state_fn(command["state"])
                 if self.decode_state_fn is not None else command["state"])
        began = perf_counter_ns()
        try:
            info = import_state(self.runner, state, request_id, reservation["slots"],
                                model_id=self.model_id, prompt_len=reservation["prompt_len"],
                                handoff_id=reservation["handoff_id"],
                                max_new_tokens=reservation["max_new_tokens"],
                                eos_token_id=reservation["eos"])
        except ValueError as error:
            self._release(request_id)
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error=f"{type(error).__name__}: {error}", worker="decode",
                                 sync_error=None, unsafe=False))
            return
        except Exception as error:
            sync_error = None
            try:
                self.runner.synchronize()
            except Exception as failure:
                sync_error = failure
                self.unsafe = True
            if sync_error is None:
                self._release(request_id)
            self.outbox.put(dict(event="failed", request_id=request_id,
                                 error=f"{type(error).__name__}: {error}", worker="decode",
                                 sync_error=None if sync_error is None else str(sync_error),
                                 unsafe=sync_error is not None))
            return
        ended = perf_counter_ns()
        request = Request(request_id, tuple([0]) * reservation["prompt_len"],
                          reservation["max_new_tokens"], reservation["eos"])
        request.num_cached_tokens = reservation["prompt_len"]
        request.output_ids = [int(state["first_token"])]
        self.active[request_id] = dict(request=request, slots=reservation["slots"],
                                       first_logits=None, first_token=state["first_token"],
                                       import_ns=ended, import_ms=(ended - began) / 1e6,
                                       imported=True)
        self.reservations.pop(request_id, None)
        self.outbox.put(dict(event="imported", request_id=request_id,
                             import_ms=(ended - began) / 1e6,
                             nbytes=info["nbytes"], imported_ns=ended))

    def _step(self):
        if not self.active:
            return
        steps, ids = [], []
        began = perf_counter_ns()
        for request_id, record in self.active.items():
            request = record["request"]
            token = request.output_ids[-1]
            step = plan_step(request, record["slots"], request.num_cached_tokens, 1, token)
            steps.append(step)
            ids.append(request_id)
        try:
            logits = self.runner.forward_batch(tuple(steps))
            self.runner.synchronize()
        except Exception as error:
            sync_error = None
            try:
                self.runner.synchronize()
            except Exception as failure:
                sync_error = failure
                self.unsafe = True
            if sync_error is None:
                for request_id in list(self.active):
                    self._release(request_id)
                    self.outbox.put(dict(event="failed", request_id=request_id,
                                         error=f"{type(error).__name__}: {error}",
                                         sync_error=None, unsafe=False))
            else:
                for request_id in list(self.active):
                    self.outbox.put(dict(event="failed", request_id=request_id,
                                         error=f"{type(error).__name__}: {error}",
                                         sync_error=str(sync_error), unsafe=True))
            return
        device_end = perf_counter_ns()
        finished = []
        for request_id, step, row in zip(ids, steps, logits):
            record = self.active[request_id]
            request = record["request"]
            if record["first_logits"] is None and self.capture_logits:
                record["first_logits"] = row[-1].float().cpu()
                self.outbox.put(dict(event="first_logits", request_id=request_id,
                                     logits=record["first_logits"]))
            token = int(row[-1].argmax())
            request.num_cached_tokens += 1
            request.output_ids.append(token)
            sample_end = perf_counter_ns()
            self.outbox.put(dict(event="decoded", request_id=request_id, token=token,
                                 step_start_ns=began, step_end_ns=sample_end,
                                 device_end_ns=device_end, sample_ns=sample_end,
                                 batch_size=len(steps)))
            if token == request.eos_token_id or len(request.output_ids) == request.max_new_tokens:
                finished.append(request_id)
        for request_id in finished:
            record = self.active[request_id]
            request = record["request"]
            outputs = list(request.output_ids[1:])
            finish = "eos" if request.output_ids[-1] == request.eos_token_id else "length"
            self._release(request_id)
            self.outbox.put(dict(event="finished", request_id=request_id, outputs=outputs,
                                 source="decode", finish=finish, first_token=record["first_token"],
                                 finish_ns=sample_end))

    def run(self):
        while not self.stop_event.is_set():
            timeout = 0.001 if self.active or self.reservations else 0.05
            try:
                command = self.inbox.get(timeout=timeout)
            except queue.Empty:
                command = None
            if command is not None:
                kind = command.get("cmd")
                if kind == "stop":
                    break
                if kind == "reserve":
                    self._reserve(command)
                elif kind == "import":
                    self._import(command)
                elif kind == "cancel":
                    self._release(command["request_id"])
                    self.outbox.put(dict(event="cancelled", request_id=command["request_id"],
                                         source="decode"))
            if self.active and not self.unsafe:
                self._step()
        if not self.unsafe:
            for request_id in set(self.reservations) | set(self.active):
                self._release(request_id)
            self.runner.synchronize()


class PDCoordinator:
    """Single-process coordinator with resident P/D worker threads and host staging."""

    def __init__(self, prefill_runner, decode_runner, model_id, capacity=512,
                 capture_logits=False, max_inflight=2, max_inflight_bytes=64 * 1024 * 1024,
                 budget=32, prefill_release_gate=None, prefill_release_entered=None,
                 prefill_worker=None, decode_worker=None, events=None,
                 model_config=None, reference_fn=None, clean_fn=None, state_filter=None):
        self.p_runner, self.d_runner = prefill_runner, decode_runner
        self.model_id, self.capacity = model_id, capacity
        self.events = events or queue.Queue()
        self.exit_events = queue.SimpleQueue()
        self.prefill = prefill_worker or PrefillWorker(
            prefill_runner, model_id, self.events, capacity, budget,
            prefill_release_gate, prefill_release_entered)
        self.decode = decode_worker or DecodeWorker(
            decode_runner, model_id, self.events, capacity, capture_logits)
        self.model_config = model_config or (prefill_runner.model.config if prefill_runner else None)
        self.reference_fn = reference_fn
        self.clean_fn = clean_fn
        self.state_filter = state_filter
        self.max_inflight = max_inflight
        self.max_inflight_bytes = max_inflight_bytes
        self.worker_health = {"prefill": "ready", "decode": "ready"}

    def start(self):
        self.prefill.start()
        self.decode.start()

    def stop(self):
        self.prefill.stop()
        self.decode.stop()
        self.prefill.join(timeout=10)
        self.decode.join(timeout=10)
        return not (self.prefill.is_alive() or self.decode.is_alive())

    def cancel(self, request_id):
        self.prefill.cancel(request_id)
        self.decode.cancel(request_id)

    @staticmethod
    def _event_allowed(record, kind):
        status = record["status"]
        if kind == "released":
            return status in ("transferring", "decoding", "finished")
        if status in ("cancelled", "failed"):
            return kind in ("cancelled", "failed")
        if status == "cancelling":
            return kind in ("cancelled", "failed")
        if status == "finished":
            return False
        return True

    def _can_reserve(self, record):
        return (record["status"] == "waiting_for_D" and not record["cancel_requested"]
                and not record["cancel_pending"] and self.worker_health["decode"] == "ready"
                and not record.get("unsafe_worker", False)
                and perf_counter_ns() >= record.get("reserve_retry_after_ns", 0))

    def _begin_cancel(self, record):
        record["cancel_pending"] = {"prefill", "decode"}
        record["cancel_acks"] = set()
        if record["status"] != "failed":
            record["status"] = "cancelling"
        self.prefill.cancel(record["name"])
        self.decode.cancel(record["name"])

    def _ack_cancel(self, record, source):
        if source is None:
            return False
        record["cancel_acks"].add(source)
        if record["cancel_pending"] and record["cancel_pending"].issubset(record["cancel_acks"]):
            if record["status"] != "failed":
                record["status"] = "cancelled"
            record["cancel_pending"] = set()
            return True
        return False

    def run(self, workload, cancel_after=None, timeout_seconds=300, stage_hook=None):
        cancel_after = dict(cancel_after or {})
        self._cancel_after = set(cancel_after)
        start = perf_counter_ns()
        records = {}
        for entry in sorted(workload, key=lambda item: item["arrival_ms"]):
            name = entry["name"]
            records[name] = dict(
                name=name, prompt_ids=tuple(entry["prompt_ids"]),
                max_new_tokens=entry["max_new_tokens"],
                eos_token_id=entry.get("eos_token_id"),
                arrival_ns=start + int(entry["arrival_ms"] * 1e6),
                status="queued", submitted=False, reserve_sent=False,
                p_prefill_start_ns=None, p_prefill_end_ns=None,
                p_first_token_ns=None, p_prefill_ms=None,
                prefilled_ns=None, imported_ns=None, transfer_ms=None,
                first_delivery_ns=None, first_token=None, output=[],
                delivery_times=[], export_ms=None, import_ms=None,
                d_events=[], d_first_logits=None, d_first_decode_ns=None, error=None,
                state=None, state_bytes=0, accounted_bytes=0,
                estimate_bytes=0, d_batch_sizes=[], cancel_requested=False,
                cancel_pending=set(), cancel_acks=set(), unsafe=False,
                release_pending=False, release_ack=False, awaiting_release=False,
                 cancel_unconfirmed=False,
                 reserve_retry_after_ns=0, route_rejections=0,
            )
        pending = list(records.values())
        outstanding, held, reserve_sent = set(), {}, set()
        max_batch, peak_bytes = 0, 0
        reserve_rejections = backpressure = 0
        backpressure_trace = []
        done = set()
        finished = False
        worker_fault = False
        faults = {}
        def fail_worker(event):
            role = event.get('worker')
            if role in faults:
                faults[role]['duplicate_notifications'] += 1
                return
            faults[role] = dict(error=event.get('error'), origin_ns=event.get('origin_ns'),
                                detected_ns=perf_counter_ns(), request_id=event.get('request_id'),
                                duplicate_notifications=0)
            if role in self.worker_health:
                self.worker_health[role] = 'failed'
            for row in records.values():
                if row['cancel_pending']:
                    row['missing_acks'] = sorted(row['cancel_pending'] - row['cancel_acks'])
                    row['cancel_unconfirmed'] = bool(row['missing_acks'])
                    row['cancel_pending'].clear()
                if row['status'] not in ('finished', 'cancelled', 'failed'):
                    row.update(status='failed', unsafe=True, unsafe_worker=True,
                               error=event.get('error', 'worker failed'))
                row.update(state=None, accounted_bytes=0)
            outstanding.clear()
            held.clear()
            reserve_sent.clear()
            pending.clear()

        if stage_hook:
            stage_hook('before_cancel', None)
        while not finished:
            while not self.exit_events.empty():
                fail_worker(self.exit_events.get())
                worker_fault = True
            now = perf_counter_ns()
            if (now - start) / 1e9 > timeout_seconds:
                for record in records.values():
                    if record["status"] not in ("finished", "cancelled", "failed"):
                        record["status"] = "failed"
                        record["error"] = "coordinator timeout"
                break
            for name, after_ms in cancel_after.items():
                record = records[name]
                if (now - start) / 1e6 >= after_ms and record["status"] not in (
                        "finished", "cancelled", "failed", "cancelling") and not record["cancel_requested"]:
                    if record in pending:
                        pending.remove(record)
                    record["cancel_requested"] = True
                    self._begin_cancel(record)
                    if stage_hook:
                        stage_hook('cancel_sent', name)
            if not self.exit_events.empty():
                continue
            # Submit due arrivals only while below the in-flight/byte caps.
            from .pd_state import estimate_state_bytes
            for record in list(pending):
                if (worker_fault or self.worker_health["prefill"] != "ready"
                        or record["arrival_ns"] > now or record["status"] != "queued"):
                    continue
                if len(outstanding) >= self.max_inflight:
                    backpressure += 1
                    backpressure_trace.append(dict(request=record["name"], reason="inflight"))
                    break
                estimate = estimate_state_bytes(self.model_config, len(record["prompt_ids"]))
                if estimate > self.max_inflight_bytes:
                    pending.remove(record)
                    record["status"] = "failed"
                    record["error"] = "estimated state exceeds max_inflight_bytes"
                    record["estimate_bytes"] = estimate
                    done.add(record["name"])
                    continue
                accounted = sum(rows["accounted_bytes"] for name, rows in records.items()
                                if name in outstanding)
                if accounted + estimate > self.max_inflight_bytes:
                    backpressure += 1
                    backpressure_trace.append(dict(request=record["name"], reason="staging_bytes"))
                    break
                pending.remove(record)
                record["submitted"] = True
                record["status"] = "prefilling"
                record["estimate_bytes"] = estimate
                record["accounted_bytes"] = estimate
                outstanding.add(record["name"])
                self.prefill.submit(record["name"], record["prompt_ids"],
                                    record["max_new_tokens"], record["eos_token_id"])
                record["enqueue_ns"] = now
            # Held states are already accounted once; never add their own size twice.
            for name in list(held):
                if name in reserve_sent or not self._can_reserve(records[name]):
                    continue
                reserve_sent.add(name)
                held_record = records[name]
                self.decode.reserve(name, len(held_record["prompt_ids"]),
                                    held_record["max_new_tokens"],
                                    held_record["eos_token_id"], handoff_id=name)
            if (not pending and not outstanding and not held
                    and not any(record["cancel_pending"] for record in records.values())):
                finished = True
                continue
            try:
                event = self.events.get(timeout=0.01)
            except queue.Empty:
                if pending and not outstanding and not held:
                    delay = (pending[0]["arrival_ns"] - perf_counter_ns()) / 1e9
                    if delay > 0:
                        time.sleep(delay)
                continue
            kind = event.get("event")
            name = event.get("request_id")
            if kind == "worker_failed" or (kind == 'failed' and event.get('unsafe')):
                worker_name = event.get('worker', '')
                if (worker_name.startswith('decode-') and hasattr(self.decode, 'mark_failed')
                        and event.get('failover')):
                    self.worker_health[worker_name] = 'failed'
                    affected = self.decode.mark_failed(worker_name, event.get('error', 'worker failed'))
                    rerouted = False
                    for affected_name in affected:
                        affected_record = records.get(affected_name)
                        if (affected_record is not None and affected_name in held
                                and affected_record['status'] in ('waiting_for_D', 'transferring')):
                            affected_record['release_pending'] = False
                            affected_record['awaiting_release'] = False
                            affected_record['release_ack'] = False
                            self.decode.failover(
                                affected_name, len(affected_record['prompt_ids']),
                                affected_record['max_new_tokens'], affected_record['eos_token_id'],
                                handoff_id=affected_name)
                            affected_record['status'] = 'waiting_for_D'
                            # The adapter already sent reserve to the replacement.
                            # Keep the request marked in-flight until its reserved event.
                            reserve_sent.add(affected_name)
                            rerouted = True
                        elif affected_record is not None:
                            affected_record['status'] = 'failed'
                            affected_record['error'] = event.get('error', 'worker failed')
                    if rerouted:
                        continue
                worker_fault = True
                fail_worker(event)
                continue
            record = records.get(name)
            if record is None:
                continue
            if not self._event_allowed(record, kind):
                continue
            if kind == "prefilled":
                record.update(status="waiting_for_D", p_prefill_start_ns=event["prefill_start_ns"],
                              p_prefill_end_ns=event["prefill_end_ns"],
                              p_prefill_ms=event["p_prefill_ms"],
                              p_first_token_ns=event["first_token_ns"],
                              first_token=event["first_token"],
                              state=(self.state_filter(event["state"])
                                     if self.state_filter is not None else event["state"]),
                              state_bytes=event["nbytes"], accounted_bytes=event["nbytes"],
                              prefilled_ns=event.get("prefilled_ns", event["prefill_end_ns"]),
                              export_ms=event.get("export_ms"))
                held[name] = record
                if stage_hook:
                    stage_hook('after_prefill_export', name)
                peak_bytes = max(peak_bytes, sum(row["state_bytes"] for row in held.values()),
                                 sum(rows["accounted_bytes"] for rows in records.values()
                                     if rows["name"] in outstanding))
            elif kind == "finished" and record["status"] in ("prefilling", "waiting_for_D", "decoding"):
                outputs = event["outputs"]
                if event.get("source") == "prefill":
                    record["output"] = list(outputs)
                    record["first_token"] = outputs[0] if outputs else event.get("first_token")
                else:
                    if record["first_token"] is None:
                        record["first_token"] = event.get("first_token")
                    record["output"] = [record["first_token"]] + list(outputs)
                record["status"] = "finished"
                if stage_hook:
                    stage_hook('after_finished', name)
                record["finish"] = event.get("finish")
                record["finished_ns"] = event.get("finish_ns", perf_counter_ns())
                if event.get("source") == "prefill":
                    delivered = perf_counter_ns()
                    record["first_delivery_ns"] = delivered
                    record["delivery_times"] = [delivered]
                if record["p_first_token_ns"] is None:
                    record["p_first_token_ns"] = event.get("p_first_token_ns")
                record["first_delivery_ns"] = record["first_delivery_ns"] or record["p_first_token_ns"] or record["finished_ns"]
                record["d_batch_sizes"] = record.get("d_batch_sizes", [])
                if record.get("release_pending"):
                    record["awaiting_release"] = True
                    # A decode failover can race the first P release message.
                    # Re-send it when the replacement D reaches its terminal event.
                    self.prefill.release(name)
                else:
                    done.add(name)
                    outstanding.discard(name)
                    held.pop(name, None)
                    reserve_sent.discard(name)
                    record["accounted_bytes"] = 0
                    record["state"] = None
                    self.prefill.release(name)
            elif kind == "reserved":
                if not event["ok"]:
                    reserve_rejections += 1
                    reserve_sent.discard(name)
                    record["status"] = "waiting_for_D"
                    record["route_rejections"] += 1
                    record["reserve_retry_after_ns"] = perf_counter_ns() + 5_000_000
                    continue
                if name not in held:
                    continue
                record["status"] = "transferring"
                if stage_hook and stage_hook('after_reserve_before_import', name):
                    continue
                self.decode.import_state(name, held[name]["state"])
            elif kind == "imported":
                if stage_hook and stage_hook('after_import_before_ack', name):
                    continue
                record["status"] = "decoding"
                record["imported_ns"] = event["imported_ns"]
                record["import_ms"] = event.get("import_ms")
                record["transfer_ms"] = (event["imported_ns"] - record["prefilled_ns"]) / 1e6
                delivered = perf_counter_ns()
                record["first_delivery_ns"] = delivered
                record["delivery_times"] = [delivered]
                record["output"] = [record["first_token"]]
                record["release_pending"] = True
                self.prefill.release(name)
            elif kind == "released":
                record["release_pending"] = False
                record["release_ack"] = True
                held.pop(name, None)
                record["state"] = None
                record["accounted_bytes"] = 0
                if record["status"] == "finished":
                    outstanding.discard(name)
                    done.add(name)
            elif kind == "first_logits":
                record["d_first_logits"] = event["logits"]
            elif kind == "decoded":
                delivered = perf_counter_ns()
                event = dict(event, delivered_ns=delivered)
                record["d_events"].append(event)
                record["output"].append(event["token"])
                record["d_batch_sizes"].append(event["batch_size"])
                if record["d_first_decode_ns"] is None:
                    record["d_first_decode_ns"] = event["sample_ns"]
                record["delivery_times"].append(delivered)
                max_batch = max(max_batch, event["batch_size"])
            elif kind in ("cancelled", "failed"):
                source = event.get("source")
                if kind == "failed":
                    if record["status"] in ("cancelled", "failed"):
                        record["unsafe"] = bool(event.get("unsafe"))
                        record_done = False
                    elif record["status"] == "finished":
                        record_done = False
                    else:
                        record["status"] = "failed"
                        record["error"] = event.get("error")
                        record["unsafe"] = bool(event.get("unsafe"))
                        if not record["cancel_pending"]:
                            self._begin_cancel(record)
                        record_done = False
                else:
                    if record["status"] in ("cancelling", "failed"):
                        if stage_hook and stage_hook('before_' + str(source) + '_cancel_ack', name):
                            continue
                        record_done = self._ack_cancel(record, source)
                        if stage_hook:
                            stage_hook(str(source) + '_cancel_ack', name)
                    elif record["status"] in ("prefilling", "waiting_for_D", "transferring", "decoding"):
                        # A worker confirmed a cancellation initiated outside the coordinator.
                        record["status"] = "cancelled"
                        record_done = True
                    else:
                        record_done = False
                if record_done:
                    done.add(name)
                    outstanding.discard(name)
                    held.pop(name, None)
                    reserve_sent.discard(name)
                    record["accounted_bytes"] = 0
                    record["state"] = None
                    self.prefill.release(name)
            # D finish events arrive as `finished`; free capacity may unblock held states.
            if kind in ("finished", "cancelled", "failed"):
                for held_name in list(held):
                    record2 = records[held_name]
                    if held_name in reserve_sent or not self._can_reserve(record2):
                        continue
                    reserve_sent.add(held_name)
                    self.decode.reserve(held_name, len(record2["prompt_ids"]),
                                        record2["max_new_tokens"], record2["eos_token_id"],
                                        handoff_id=held_name)
        # Stop workers before the local reference and cleanup checks.
        service_end = perf_counter_ns()
        workers_stopped = self.stop()
        for record in records.values():
            if record["status"] not in ("finished", "cancelled", "failed"):
                record["status"] = "failed"
                record["error"] = record["error"] or "coordinator drained without final event"
        # Local reference and optional logits comparison after PD has stopped.
        reference_began = perf_counter_ns()
        if workers_stopped:
            for record in records.values():
                if record["status"] not in ("finished", "cancelled", "failed"):
                    continue
                if record["status"] == "finished":
                    if self.reference_fn is not None:
                        ref = self.reference_fn(record["prompt_ids"], record["max_new_tokens"],
                                                record["eos_token_id"])
                    else:
                        ref = local_reference(self.p_runner.model, record["prompt_ids"],
                                              record["max_new_tokens"], record["eos_token_id"],
                                              self.capacity)
                    record["reference"] = ref["tokens"]
                    record["output_match"] = ref["tokens"] == record["output"]
                    if record.get("d_first_logits") is not None and ref["first_decode_logits"] is not None:
                        delta = (record["d_first_logits"].float() -
                                 ref["first_decode_logits"].float()).abs()
                        record["first_logits_max_abs"] = float(delta.max())
                        record["first_logits_allclose"] = bool(torch_allclose(
                            record["d_first_logits"], ref["first_decode_logits"]))
                    else:
                        record["first_logits_max_abs"] = None
                        record["first_logits_allclose"] = None
                else:
                    record["reference"] = None
        reference_ms = (perf_counter_ns() - reference_began) / 1e6
        if self.clean_fn is not None:
            clean_p, clean_d = self.clean_fn()
        else:
            clean_p = (workers_stopped
                       and getattr(self.prefill, "pool").free_count == self.capacity
                       and not self.p_runner._prefixes and not self.p_runner.cache.linear_states)
            clean_d = (workers_stopped
                       and getattr(self.decode, "pool").free_count == self.capacity
                       and not self.d_runner._prefixes and not self.d_runner.cache.linear_states)
        end = perf_counter_ns()
        report = self._report(records, start, service_end, end, outstanding, clean_p, clean_d,
                            peak_bytes, max_batch, reserve_rejections, backpressure,
                             workers_stopped, reference_ms, backpressure_trace, worker_fault)
        return dict(report, faults=faults)

    def _report(self, records, start, service_end, end, outstanding, clean_p, clean_d,
                peak_bytes, max_batch, reserve_rejections, backpressure,
                workers_stopped, reference_ms, backpressure_trace, worker_fault):
        intervals_p = []
        intervals_d = []
        rows = {}
        for name, record in records.items():
            if record["p_prefill_start_ns"] is not None:
                intervals_p.append((name, record["p_prefill_start_ns"], record["p_prefill_end_ns"]))
            for event in record["d_events"]:
                intervals_d.append((name, event["step_start_ns"], event["step_end_ns"]))
            first = record["first_token"]
            commits = list(record.get("delivery_times", []))
            row = dict(
                prompt_len=len(record["prompt_ids"]), max_new_tokens=record["max_new_tokens"],
                arrival_ms=(record["arrival_ns"] - start) / 1e6,
                status=record["status"], finish=record.get("finish"),
                first_token=first, output=record["output"],
                p_prefill_ms=record["p_prefill_ms"],
                export_ms=record.get("export_ms"), import_ms=record.get("import_ms"),
                transfer_ms=record["transfer_ms"],
                p_first_token_ms=((record["p_first_token_ns"] - start) / 1e6
                                  if record["p_first_token_ns"] else None),
                d_first_decode_ms=((record["d_first_decode_ns"] - start) / 1e6
                                   if record["d_first_decode_ns"] else None),
                first_delivery_ms=((record["first_delivery_ns"] - record["arrival_ns"]) / 1e6
                                   if record["first_delivery_ns"] else None),
                e2e_ms=((commits[-1] - record["arrival_ns"]) / 1e6 if commits else None),
                itl_ms=[(b - a) / 1e6 for a, b in zip(commits, commits[1:])],
                output_tokens=len(record["output"]),
                d_steps=len(record["d_events"]), d_batch_sizes=record["d_batch_sizes"],
                reference=record.get("reference"), output_match=record.get("output_match"),
                first_logits_max_abs=record.get("first_logits_max_abs"),
                first_logits_allclose=record.get("first_logits_allclose"),
                state_bytes=record["state_bytes"], error=record.get("error"),
                release_ack=record.get("release_ack", False),
                cancel_unconfirmed=record.get("cancel_unconfirmed", False),
                 missing_cancel_acks=record.get('missing_acks', []),
                 route_rejections=record.get('route_rejections', 0),
                delivered_tokens=len(commits),
                p_prefill_start_ms=((record["p_prefill_start_ns"] - start) / 1e6
                                    if record["p_prefill_start_ns"] else None),
                p_prefill_end_ms=((record["p_prefill_end_ns"] - start) / 1e6
                                  if record["p_prefill_end_ns"] else None),
            )
            rows[name] = row
        overlaps = []
        for p_name, p_begin, p_end in intervals_p:
            for d_name, d_begin, d_end in intervals_d:
                overlap = max(0, min(p_end, d_end) - max(p_begin, d_begin))
                if overlap > 0:
                    overlaps.append(dict(p_request=p_name, d_request=d_name,
                                         overlap_ms=overlap / 1e6))
        numerical = [row for row in rows.values() if row["status"] == "finished"]
        numeric_rows = [row for row in numerical if row["first_logits_max_abs"] is not None]
        outputs_match = all(row["output_match"] for row in numerical) if numerical else None
        numerical_checked = (all(row["first_logits_allclose"] for row in numeric_rows)
                             if numeric_rows else None)
        expected = {name: ("cancelled" if name in self._cancel_after else "finished")
                    for name in rows}
        unexpected_failed = [name for name, row in rows.items()
                             if row["status"] == "failed"]
        expected_ok = all(row["status"] == expected[name] for name, row in rows.items())
        termination_ok = not outstanding and expected_ok and not unexpected_failed
        passed = (not worker_fault and termination_ok and clean_p and clean_d
                  and outputs_match is not False and numerical_checked is not False
                  and workers_stopped)
        return dict(
            protocol_version=1, capacity=self.capacity, max_inflight=self.max_inflight,
            max_inflight_bytes=self.max_inflight_bytes,
            start_ns=start, end_ns=end,
            service_elapsed_ms=(service_end - start) / 1e6,
            elapsed_ms=(end - start) / 1e6, reference_ms=reference_ms,
            requests=rows, overlaps=sorted(overlaps, key=lambda row: -row["overlap_ms"]),
            overlap_scope="host-side worker function intervals; not a synchronized NPU device timeline",
            peak_state_bytes=peak_bytes, max_d_batch=max_batch,
            backpressure_trace=backpressure_trace,
            reserve_rejections=reserve_rejections, backpressure_events=backpressure,
            clean_prefill=clean_p, clean_decode=clean_d,
            workers_stopped=workers_stopped,
            outputs_match_reference=outputs_match,
            numerical_logits_checked=numerical_checked,
            numerical_rows_compared=len(numeric_rows),
            expected_terminals=expected,
            unexpected_failures=unexpected_failed,
            worker_fault=worker_fault,
            worker_health=dict(self.worker_health),
            cancel_unconfirmed=[name for name, row in rows.items() if row.get("cancel_unconfirmed")],
            finished_count=sum(row["status"] == "finished" for row in rows.values()),
            cancelled_count=sum(row["status"] == "cancelled" for row in rows.values()),
            failed_count=sum(row["status"] == "failed" for row in rows.values()),
            passed=passed,
            outstanding=sorted(outstanding),
        )


def torch_allclose(actual, expected, atol=1e-4, rtol=2e-4):
    import torch
    return torch.allclose(actual, expected, atol=atol, rtol=rtol)
