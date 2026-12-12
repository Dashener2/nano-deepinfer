"""Capacity-aware decode routing for the first 1P2D control-plane milestone."""

from dataclasses import dataclass, field


class DecodeRouteError(RuntimeError):
    """Raised when no healthy decode worker can accept a request."""


@dataclass
class DecodeTarget:
    name: str
    capacity: int
    free_slots: int
    health: str = "ready"
    reservations: dict = field(default_factory=dict)

    @property
    def used_slots(self):
        return self.capacity - self.free_slots


class PDDecodeRouter:
    """Route decode reservations across healthy workers by free capacity.

    The router owns only control-plane reservations. Tensor state remains owned
    by the selected decode process and is released by the caller after ACK.
    """

    def __init__(self, workers):
        if not workers:
            raise ValueError("at least one decode worker is required")
        self.workers = {}
        for name, capacity in workers.items():
            if capacity < 1:
                raise ValueError("decode capacity must be positive")
            self.workers[name] = DecodeTarget(name, capacity, capacity)
        self.trace = []
        self.route_rejected_count = 0
        self.route_rejection_attempts = 0
        self._rejection_keys = set()

    def update_capacity(self, name, free_slots):
        target = self._target(name)
        if not 0 <= free_slots <= target.capacity:
            raise ValueError("free capacity is outside the worker capacity")
        target.free_slots = free_slots
        self.trace.append(dict(event="capacity", worker=name, free_slots=free_slots))

    def choose(self, request_id, slots=1, exclude=()):
        if slots < 1:
            raise ValueError("requested slots must be positive")
        excluded = set(exclude)
        candidates = [target for target in self.workers.values()
                      if target.health == "ready" and target.name not in excluded
                      and target.free_slots >= slots
                      and request_id not in target.reservations]
        if not candidates:
            self.route_rejection_attempts += 1
            key = (request_id, slots, tuple((name, target.health, target.free_slots)
                                             for name, target in sorted(self.workers.items())))
            if key not in self._rejection_keys:
                self._rejection_keys.add(key)
                self.route_rejected_count += 1
                self.trace.append(dict(event="route_rejected", request_id=request_id,
                                       slots=slots, reason="no_healthy_capacity",
                                       count=self.route_rejected_count))
            raise DecodeRouteError("no healthy decode worker has enough capacity")
        target = min(candidates, key=lambda item: (item.used_slots, item.name))
        self.reserve(target.name, request_id, slots)
        self.trace.append(dict(event="routed", request_id=request_id,
                               worker=target.name, slots=slots))
        return target.name

    def reserve(self, name, request_id, slots=1):
        target = self._target(name)
        if target.health != "ready" or target.free_slots < slots:
            raise DecodeRouteError(f"decode worker {name} cannot reserve {slots} slots")
        if request_id in target.reservations:
            raise DecodeRouteError(f"request {request_id} is already reserved")
        target.reservations[request_id] = slots
        target.free_slots -= slots

    def release(self, request_id, name=None):
        targets = [self._target(name)] if name else self.workers.values()
        for target in targets:
            slots = target.reservations.pop(request_id, None)
            if slots is not None:
                target.free_slots = min(target.capacity, target.free_slots + slots)
                self.trace.append(dict(event="released", request_id=request_id,
                                       worker=target.name, slots=slots))
                return target.name
        return None

    def mark_failed(self, name, error):
        target = self._target(name)
        if target.health == "failed":
            return []
        target.health = "failed"
        affected = sorted(target.reservations)
        target.reservations.clear()
        target.free_slots = 0
        self.trace.append(dict(event="worker_failed", worker=name, affected=affected,
                               error=error))
        return affected

    def failover(self, request_id, slots=1, failed_worker=None):
        exclude = (failed_worker,) if failed_worker else ()
        return self.choose(request_id, slots, exclude=exclude)

    def status(self):
        return {name: dict(capacity=target.capacity, free_slots=target.free_slots,
                           health=target.health,
                           reservations=dict(target.reservations))
                for name, target in self.workers.items()}

    def _target(self, name):
        try:
            return self.workers[name]
        except KeyError as error:
            raise KeyError(f"unknown decode worker {name}") from error
