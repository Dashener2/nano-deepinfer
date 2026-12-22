"""Iteration-level scheduling: one batch execution, then one result commit.

See docs/SOURCE_MAP.md for the DeepInfer reference and teaching simplifications.
Request metadata and validation are shared with the first lesson's Engine.
"""

from collections import deque
import time
from typing import Iterator, Protocol

from .engine import Request, Status, Step, StepOutput, validate_request
from .kv_cache import SlotPool
from .planning import plan_step


class BatchRunner(Protocol):
    def run_batch(self, steps: tuple[Step, ...]) -> tuple[int | None, ...]:
        """Return tokens (None for partial prefill); finish device work even on error."""
        ...

    def release(self, request_id: str) -> None:
        """Discard host prefix metadata after device work has completed."""
        ...


class BatchResult(Protocol):
    releasable: bool

    def wait(self): ...
    def result(self) -> tuple[int | None, ...]: ...
    def cancel(self, request_id: str): ...
    def close(self): ...


class DeferredBatchRunner(Protocol):
    pending: BatchResult | None

    def launch(self, steps: tuple[Step, ...]) -> BatchResult: ...
    def release(self, request_id: str): ...


class BatchEngine:
    """FIFO admission, optional prompt chunks, and decode-first token budgeting.

    Requests reserve their maximum KV footprint before admission. A waiting head
    that does not fit holds up later requests, but existing decodes keep running.
    All public methods run on one CPU thread. Deferred execution allows submit
    and cancel between launch_step and finish_step, with one batch in flight.

    The default ``fifo`` policy gives the oldest running prefill the remaining
    budget before admitting a waiting request. ``round_robin`` keeps decode-first
    accounting, admits eligible waiting requests before spending the prefill
    budget, and gives each prefill request a rotating per-step share. Both still
    reserve the full KV footprint and stop at a waiting head that cannot fit.
    """

    def __init__(self, runner: BatchRunner | DeferredBatchRunner, cache_capacity=128,
                 max_num_seqs=4, max_num_batched_tokens=None, chunked_prefill=False,
                 *, deferred=False, prefill_policy="fifo", prefill_backfill=False,
                 admission_observer=None, decision_observer=None, prefill_token_limit=None):
        budget = cache_capacity if max_num_batched_tokens is None else max_num_batched_tokens
        if type(max_num_seqs) is not int or max_num_seqs < 1:
            raise ValueError("max_num_seqs must be a positive integer")
        if type(budget) is not int or budget < max_num_seqs:
            raise ValueError("token budget must be an integer >= max_num_seqs")
        if type(chunked_prefill) is not bool:
            raise ValueError("chunked_prefill must be a boolean")
        if type(deferred) is not bool:
            raise ValueError("deferred must be a boolean")
        if prefill_policy not in ("fifo", "admit_first", "round_robin", "deadline"):
            raise ValueError("prefill_policy must be fifo, admit_first, round_robin or deadline")
        if prefill_policy != "fifo" and not chunked_prefill:
            raise ValueError("non-fifo prefill policies require chunked_prefill")
        if type(prefill_backfill) is not bool:
            raise ValueError("prefill_backfill must be a boolean")
        if prefill_token_limit is not None and (type(prefill_token_limit) is not int or prefill_token_limit < 1):
            raise ValueError("prefill_token_limit must be a positive integer or None")
        if prefill_token_limit is not None and not chunked_prefill:
            raise ValueError("prefill_token_limit requires chunked_prefill=True")
        if prefill_token_limit is not None and prefill_policy not in ("fifo", "deadline"):
            raise ValueError("prefill_token_limit currently supports fifo and deadline")
        if prefill_token_limit is not None and prefill_token_limit > budget:
            raise ValueError("prefill_token_limit must not exceed token budget")
        if prefill_backfill and prefill_policy != "round_robin":
            raise ValueError("prefill_backfill requires the round_robin policy")
        if admission_observer is not None and not callable(admission_observer):
            raise ValueError("admission_observer must be callable or None")
        self.runner = runner
        self.cache = SlotPool(cache_capacity)
        self._requests: dict[str, Request] = {}
        self._waiting: deque[str] = deque()
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = budget
        self.chunked_prefill = chunked_prefill
        self._running: dict[str, tuple[int, ...]] = {}
        self.deferred = deferred
        self.prefill_policy = prefill_policy
        self.prefill_backfill = prefill_backfill
        self.admission_observer = admission_observer
        self.decision_observer = decision_observer
        self.prefill_token_limit = prefill_token_limit
        self._prefill_cursor = 0
        self._prefill_wait_rounds: dict[str, int] = {}
        self._deadline_ns = None
        self._last_step_end_ns = None
        self._deadline_safety_ms = 2.0
        self._deadline_decode_ms = 32.0
        self._deadline_prefill_ms_per_token = 31.0
        self._deadline_max_wait_rounds = 4
        self._plans: tuple[Step, ...] = ()
        self._pending: BatchResult | None = None

    def submit(self, prompt_ids, max_new_tokens=4, eos_token_id=None) -> Request:
        if self.decision_observer and type(max_new_tokens) is int and hasattr(prompt_ids, '__len__'):
            required = len(prompt_ids) + max_new_tokens - 1
            if required > self.cache.capacity or (not self.chunked_prefill and len(prompt_ids) > self.max_num_batched_tokens):
                self._decision(f'req-{len(self._requests)}', required, self.max_num_batched_tokens,
                               'permanent_capacity' if required > self.cache.capacity else 'permanent_budget')
        prompt = validate_request(prompt_ids, max_new_tokens, eos_token_id, self.cache.capacity)
        if not self.chunked_prefill and len(prompt) > self.max_num_batched_tokens:
            raise ValueError("whole prompt exceeds the batch token budget; enable chunked_prefill")
        request = Request(f"req-{len(self._requests)}", prompt, max_new_tokens, eos_token_id)
        self._requests[request.request_id] = request
        self._waiting.append(request.request_id)
        return request

    def cancel(self, request_id: str) -> bool:
        request = self._requests[request_id]
        if request.status not in (Status.WAITING, Status.RUNNING):
            return False
        request.status, request.finish_reason = Status.CANCELLED, "cancelled"
        if self._plans:
            if any(plan.request_id == request_id for plan in self._plans):
                self._pending.cancel(request_id)
            # Keep all retired running state until this batch is safely closed.
        elif request_id in self._running or not self.deferred:
            self._release(request_id)
        return True

    def _schedule(self) -> tuple[Step, ...]:
        if self.prefill_policy == "deadline":
            return self._schedule_deadline()
        if self.prefill_policy == "round_robin":
            return self._schedule_round_robin()
        if self.prefill_policy == "admit_first":
            return self._schedule_admit_first()
        plans = []
        for request_id, slots in self._running.items():
            request = self._requests[request_id]
            if request.num_cached_tokens >= len(request.prompt_ids):
                plans.append(self._plan(request, slots, 1))
        budget = self.max_num_batched_tokens - len(plans)
        # Optional candidate: reserve decode headroom while leaving total budget unchanged.
        prefill_budget = budget
        if self.prefill_token_limit is not None:
            prefill_budget = min(prefill_budget, self.prefill_token_limit)
        # Existing decodes get a turn before any prompt consumes the remaining budget.
        for request_id, slots in self._running.items():
            request = self._requests[request_id]
            if request.num_cached_tokens < len(request.prompt_ids) and prefill_budget:
                plan = self._plan(request, slots, prefill_budget)
                plans.append(plan)
                prefill_budget -= len(plan.input_ids)
        while (request := self._admit_one(prefill_budget)) is not None:
            plan = self._plan(request, self._running[request.request_id], prefill_budget)
            plans.append(plan)
            prefill_budget -= len(plan.input_ids)
        return tuple(plans)

    def _schedule_deadline(self) -> tuple[Step, ...]:
        """Decode-first budget with a bounded prefill wait.

        The prediction is deliberately conservative and only uses previous
        measured constants. A forced one-token prefill is recorded when the
        fairness bound expires, so a deadline miss remains visible.
        """
        plans = self._decode_plans()
        budget = self.max_num_batched_tokens - len(plans)
        prefill_ids = [request_id for request_id in self._running
                       if self._requests[request_id].num_cached_tokens < len(self._requests[request_id].prompt_ids)]
        prefill_ids = self._admit_waiting(prefill_ids, budget)
        if not prefill_ids or budget <= 0:
            return tuple(plans)
        now = time.monotonic_ns()
        if self._last_step_end_ns is None:
            remaining_ms = 50.0
        else:
            remaining_ms = 50.0 - (now - self._last_step_end_ns) / 1e6
        # Decode is already scheduled in this same round. Do not subtract its
        # cost again. The remaining deadline is budget for the additional
        # Prefill work, with only the safety margin reserved.
        if not plans:
            # There is no resident Decode to protect. Drain useful Prefill
            # work using the full valid budget, independent of the historical
            # cap1 experiment.
            allowed = budget
        else:
            allowed = int(max(0, (remaining_ms - self._deadline_safety_ms)
                              / self._deadline_prefill_ms_per_token))
            allowed = min(allowed, self.prefill_token_limit or budget)
        waited = max(self._prefill_wait_rounds.get(request_id, 0) for request_id in prefill_ids)
        forced = allowed < 1 and waited >= self._deadline_max_wait_rounds
        amount = min(budget, allowed if allowed else (1 if forced else 0))
        if not plans and amount:
            remaining = amount
            for request_id in prefill_ids:
                if remaining <= 0:
                    break
                request = self._requests[request_id]
                unmet = len(request.prompt_ids) - request.num_cached_tokens
                take = min(unmet, remaining)
                if take:
                    plans.append(self._plan(request, self._running[request_id], take))
                    remaining -= take
                    self._prefill_wait_rounds[request_id] = 0
            amount -= remaining
            reason = 'drain_no_decode'
            self._decision('deadline', 0, amount, dict(reason=reason, remaining_ms=remaining_ms,
                            predicted_ms=amount*self._deadline_prefill_ms_per_token,
                            waited=waited, active_decodes=0))
            return tuple(plans)
        if amount:
            request = self._requests[prefill_ids[0]]
            plans.append(self._plan(request, self._running[request.request_id], amount))
            self._prefill_wait_rounds[request.request_id] = 0
            reason = 'forced_fairness' if forced else 'deadline_fit'
        else:
            for request_id in prefill_ids:
                self._prefill_wait_rounds[request_id] = self._prefill_wait_rounds.get(request_id, 0) + 1
            reason = 'deadline_wait'
        self._decision('deadline', 0, amount, dict(reason=reason, remaining_ms=remaining_ms,
                        predicted_ms=self._deadline_decode_ms + amount*self._deadline_prefill_ms_per_token,
                        waited=waited, active_decodes=len(plans)))
        return tuple(plans)

    def _admit_one(self, budget):
        while self._waiting:
            request = self._requests[self._waiting[0]]
            if request.status == Status.CANCELLED:
                self._waiting.popleft()
                continue
            required = len(request.prompt_ids) + request.max_new_tokens - 1
            if len(self._running) >= self.max_num_seqs:
                reason = 'concurrency'
            elif not budget:
                reason = 'budget'
            elif required > self.cache.free_count:
                reason = 'kv_capacity'
            elif not self.chunked_prefill and len(request.prompt_ids) > budget:
                reason = 'budget'
            else:
                reason = 'admit'
            self._decision(request.request_id, required, budget, reason)
            if reason != 'admit':
                return None
            self._waiting.popleft()
            self._running[request.request_id] = self.cache.reserve(request.request_id, required)
            request.status = Status.RUNNING
            self._notify_admit(request.request_id)
            return request

    def _admit_waiting(self, prefill_ids, budget):
        while (request := self._admit_one(budget)) is not None:
            prefill_ids.append(request.request_id)
        return prefill_ids

    def _notify_admit(self, request_id):
        if self.admission_observer is not None:
            self.admission_observer("admit", request_id)

    def _decision(self, request_id, required, budget, reason):
        if self.decision_observer:
            self.decision_observer(request_id, dict(reason=reason, required=required,
                                   available=self.cache.free_count, budget=budget,
                                   free_sequences=self.max_num_seqs-len(self._running)))

    def _decode_plans(self):
        plans = []
        for request_id, slots in self._running.items():
            request = self._requests[request_id]
            if request.num_cached_tokens >= len(request.prompt_ids):
                plans.append(self._plan(request, slots, 1))
        return plans

    def _schedule_admit_first(self) -> tuple[Step, ...]:
        """Admit waiting requests first, but let prefills consume budget in FIFO order."""
        plans = self._decode_plans()
        budget = self.max_num_batched_tokens - len(plans)
        if budget <= 0:
            self._admit_one(budget)
            return tuple(plans)
        prefill_ids = [request_id for request_id, slots in self._running.items()
                       if self._requests[request_id].num_cached_tokens <
                       len(self._requests[request_id].prompt_ids)]
        prefill_ids = self._admit_waiting(prefill_ids, budget)
        for request_id in prefill_ids:
            if budget <= 0:
                break
            plan = self._plan(self._requests[request_id], self._running[request_id], budget)
            plans.append(plan)
            budget -= len(plan.input_ids)
        return tuple(plans)

    def _schedule_round_robin(self) -> tuple[Step, ...]:
        """Decode first, admit waiting requests, then rotate a capped prefill share."""
        plans = self._decode_plans()
        budget = self.max_num_batched_tokens - len(plans)
        if budget <= 0:
            self._admit_one(budget)
            return tuple(plans)
        prefill_ids = [request_id for request_id, slots in self._running.items()
                       if self._requests[request_id].num_cached_tokens <
                       len(self._requests[request_id].prompt_ids)]
        prefill_ids = self._admit_waiting(prefill_ids, budget)
        if not prefill_ids:
            return tuple(plans)
        count = len(prefill_ids)
        start = self._prefill_cursor % count
        ordered = [prefill_ids[(start + offset) % count] for offset in range(count)]
        share = max(1, budget // count)
        remaining = budget
        allocations = {}
        for request_id in ordered:
            request = self._requests[request_id]
            unmet = len(request.prompt_ids) - request.num_cached_tokens
            amount = min(share, unmet, remaining)
            allocations[request_id] = amount
            remaining -= amount
            if remaining <= 0:
                break
        if self.prefill_backfill and remaining:
            # Use unused shares without ever adding two steps for one request.
            while remaining:
                progressed = False
                for request_id in ordered:
                    request = self._requests[request_id]
                    unmet = (len(request.prompt_ids) - request.num_cached_tokens
                             - allocations[request_id])
                    extra = min(share, unmet, remaining)
                    if extra <= 0:
                        continue
                    allocations[request_id] += extra
                    remaining -= extra
                    progressed = True
                    if remaining <= 0:
                        break
                if not progressed:
                    break
        for request_id in ordered:
            amount = allocations[request_id]
            if amount <= 0:
                continue
            plan = self._plan(self._requests[request_id], self._running[request_id], amount)
            plans.append(plan)
        self._prefill_cursor = (start + 1) % count
        return tuple(plans)

    def _plan(self, request, slots, budget):
        start = request.num_cached_tokens
        token = request.output_ids[-1] if start >= len(request.prompt_ids) else 0
        return plan_step(request, slots, start, budget, token)

    def step(self) -> tuple[StepOutput, ...]:
        if self.deferred:
            return self.finish_step() if self.launch_step() else ()
        plans = self._schedule()
        if not plans:
            return ()
        try:
            tokens = tuple(self.runner.run_batch(plans))
            self._validate(plans, tokens)
        except Exception as error:
            # No partial output commit. The runner has already synchronized.
            self._fail(plans, error)
            for plan in plans:
                self._release(plan.request_id)
            raise
        return self._commit(plans, tokens)

    def launch_step(self) -> tuple[Step, ...]:
        """Choose and launch one batch; request progress still describes the last commit."""
        if not self.deferred:
            raise RuntimeError("launch_step requires a deferred runner")
        if self._plans:
            raise RuntimeError("finish or abort the pending step before launching another")
        self._plans = self._schedule()
        if not self._plans:
            return ()
        try:
            self._pending = self.runner.launch(self._plans)
        except Exception as error:
            # A failed drain leaves an owned handle; never return its slots early.
            self._pending = self.runner.pending
            self._fail(self._plans, error)
            if self._pending is None or self._pending.releasable:
                self._discard()
            raise
        return self._plans

    def finish_step(self) -> tuple[StepOutput, ...]:
        """Wait, validate the whole result, then commit request progress and cleanup."""
        if self._pending is None:
            raise RuntimeError("there is no pending step")
        try:
            self._pending.wait()
            tokens = tuple(self._pending.result())
            self._validate(self._plans, tokens)
        except Exception as error:
            self._fail(self._plans, error)
            if self._pending.releasable:
                self._discard()
            raise
        outputs = self._commit(self._plans, tokens)
        self._clear_pending()
        return outputs

    def abort_step(self) -> bool:
        """Abandon this batch, drain it, then fail its requests and reclaim state."""
        if not self._plans:
            return False
        error = RuntimeError("batch abandoned before result commit")
        try:
            self._pending.close()
            if not self._pending.releasable:
                raise RuntimeError("cannot confirm completion; keep pending resources")
        except Exception as failure:
            self._fail(self._plans, failure)
            raise
        self._fail(self._plans, error)
        self._discard()
        return True

    def _validate(self, plans, tokens):
        if len(tokens) != len(plans) or any(
            (t is not None if self._requests[p.request_id].status == Status.CANCELLED
             or not p.is_last_prompt_chunk else type(t) is not int or t < 0)
            for p, t in zip(plans, tokens)
        ):
            raise ValueError("runner must return tokens for sampling rows and None for partial/cancelled rows")

    def _commit(self, plans, tokens):
        outputs = []
        for plan, token in zip(plans, tokens):
            request = self._requests[plan.request_id]
            if request.status == Status.CANCELLED:
                outputs.append(StepOutput(plan.request_id, plan.phase, None,
                                          request.num_cached_tokens, "cancelled"))
                continue
            request.num_cached_tokens += len(plan.input_ids)
            if token is not None:
                request.output_ids.append(token)
                if token == request.eos_token_id:
                    request.finish_reason = "eos"
                elif len(request.output_ids) == request.max_new_tokens:
                    request.finish_reason = "length"
            if request.finish_reason is not None:
                request.status = Status.FINISHED
                self._release(plan.request_id)
            outputs.append(StepOutput(plan.request_id, plan.phase, token,
                                      request.num_cached_tokens, request.finish_reason))
        self._release_cancelled()
        self._last_step_end_ns = time.monotonic_ns()
        return tuple(outputs)

    def _fail(self, plans, error):
        for plan in plans:
            request = self._requests[plan.request_id]
            if request.status != Status.CANCELLED:
                request.status = Status.FAILED
            request.error = f"{type(error).__name__}: {error}"

    def _discard(self):
        for plan in self._plans:
            self._release(plan.request_id)
        self._release_cancelled()
        self._clear_pending()

    def _release_cancelled(self):
        for request_id in tuple(self._running):
            if self._requests[request_id].status == Status.CANCELLED:
                self._release(request_id)

    def _clear_pending(self):
        self._plans, self._pending = (), None

    def run(self) -> Iterator[StepOutput]:
        while outputs := self.step():
            yield from outputs

    def _release(self, request_id):
        self.runner.release(request_id)
        self.cache.release(request_id)
        self._running.pop(request_id, None)
