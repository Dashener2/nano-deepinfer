"""Versioned, batch-safe static EPLB placement switching."""

from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping


class EPLBTransitionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PlacementVersion:
    version: int
    placement: Mapping
    estimated_bytes: int


class StaticEPLBController:
    """Prepare and commit placement changes only at an empty batch boundary."""

    def __init__(self, placement, *, devices, expert_bytes=0):
        self.devices = tuple(devices)
        self.expert_bytes = expert_bytes
        initial = self._normalize(placement)
        self.current = PlacementVersion(1, initial, self._bytes(initial))
        self._experts = frozenset(initial)
        self.pending = None
        self.inflight = {}
        self.trace = []

    def begin_batch(self, batch_id):
        if batch_id in self.inflight:
            raise EPLBTransitionError(f'batch already active: {batch_id}')
        self.inflight[batch_id] = self.current.version
        self.trace.append(dict(event='batch_begin', batch_id=batch_id,
                               placement_version=self.current.version))
        return self.current

    def end_batch(self, batch_id):
        try:
            version = self.inflight.pop(batch_id)
        except KeyError as error:
            raise EPLBTransitionError(f'unknown batch: {batch_id}') from error
        self.trace.append(dict(event='batch_end', batch_id=batch_id,
                               placement_version=version))
        self._commit_if_ready()

    def prepare(self, placement, *, migration_budget_bytes=None):
        if self.pending is not None:
            raise EPLBTransitionError('a placement transition is already pending')
        normalized = self._normalize(placement)
        if normalized.keys() != self._experts:
            raise EPLBTransitionError('logical expert set must not change')
        estimated = self._migration_bytes(self.current.placement, normalized)
        if migration_budget_bytes is not None and estimated > migration_budget_bytes:
            self.trace.append(dict(event='prepare_rejected', reason='migration_budget',
                                   estimated_bytes=estimated, budget=migration_budget_bytes))
            raise EPLBTransitionError('placement migration exceeds budget')
        version = PlacementVersion(self.current.version + 1, normalized, estimated)
        self.pending = version
        self.trace.append(dict(event='prepare', version=version.version,
                               estimated_bytes=version.estimated_bytes))
        self._commit_if_ready()
        return version

    def abort(self):
        if self.pending is None:
            return False
        self.trace.append(dict(event='abort', version=self.pending.version))
        self.pending = None
        return True

    def resolve(self, batch_id):
        if batch_id in self.inflight:
            return self.current if self.inflight[batch_id] == self.current.version else None
        raise EPLBTransitionError(f'unknown batch: {batch_id}')

    def snapshot(self):
        return dict(current_version=self.current.version,
                    current_placement={str(k): list(v) for k, v in self.current.placement.items()},
                    pending_version=self.pending.version if self.pending else None,
                    pending_migration_bytes=self.pending.estimated_bytes if self.pending else 0,
                    inflight=dict(self.inflight), trace=list(self.trace))

    def _commit_if_ready(self):
        if self.pending is None or self.inflight:
            return False
        old = self.current.version
        self.current = self.pending
        self.pending = None
        self.trace.append(dict(event='commit', from_version=old,
                               to_version=self.current.version,
                               migration_bytes=self.current.estimated_bytes))
        return True

    def _normalize(self, placement):
        if not placement:
            raise EPLBTransitionError('placement must not be empty')
        normalized = {}
        for expert, targets in placement.items():
            if isinstance(expert, str) and expert.isdecimal():
                expert = int(expert)
            if type(expert) is not int or expert < 0 or expert in normalized:
                raise EPLBTransitionError('invalid or duplicate expert id')
            targets = tuple(sorted(set(targets)))
            if not targets or any(target not in self.devices for target in targets):
                raise EPLBTransitionError(f'invalid targets for expert {expert}')
            normalized[int(expert)] = targets
        return MappingProxyType(normalized)

    def _bytes(self, placement):
        return sum(len(set(targets)) for targets in placement.values()) * self.expert_bytes

    def _migration_bytes(self, old, new):
        moved = sum(len(set(new.get(expert, ())) - set(old.get(expert, ())))
                    for expert in set(old) | set(new))
        return moved * self.expert_bytes
