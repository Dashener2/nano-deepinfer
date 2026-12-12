"""Control-plane topology model for the PD scaling milestones."""

from dataclasses import dataclass

from .pd_router import DecodeRouteError, PDDecodeRouter


@dataclass
class PrefillTarget:
    name: str
    capacity: int
    health: str = 'ready'
    inflight: int = 0


TOPOLOGIES = {
    '1p2d': (1, 2),
    '2p1d': (2, 1),
    '2p2d': (2, 2),
    '3p1d': (3, 1),
    '1p3d': (1, 3),
    '4colocated': (4, 0),
}


class TopologyController:
    """Route requests through a named P/D topology without owning tensors."""

    def __init__(self, topology, capacity=512):
        try:
            prefill_count, decode_count = TOPOLOGIES[topology]
        except KeyError as error:
            raise ValueError(f'unknown topology {topology}') from error
        self.topology = topology
        self.prefill = {f'prefill-{i}': PrefillTarget(f'prefill-{i}', capacity)
                        for i in range(prefill_count)}
        self.decode = (PDDecodeRouter({f'decode-{i}': capacity for i in range(decode_count)})
                       if decode_count else None)
        self.assignments = {}
        self.trace = []

    def submit(self, request_id, slots=1):
        p = self._choose_prefill()
        if self.decode is not None:
            d = self.decode.choose(request_id, slots)
        else:
            d = p.name
        p.inflight += 1
        self.assignments[request_id] = dict(prefill=p.name, decode=d, slots=slots)
        self.trace.append(dict(event='submitted', request_id=request_id,
                               prefill=p.name, decode=d, slots=slots))
        return dict(self.assignments[request_id])

    def update_capacity(self, name, free_slots):
        if self.decode is None:
            raise KeyError(f'no decode worker {name} in colocated topology')
        self.decode.update_capacity(name, free_slots)

    def fail_worker(self, name, error='worker failed'):
        affected = []
        if name in self.prefill:
            self.prefill[name].health = 'failed'
            affected.extend(request_id for request_id, row in self.assignments.items()
                            if row['prefill'] == name)
        if self.decode is not None and name in self.decode.workers:
            affected.extend(self.decode.mark_failed(name, error))
        return sorted(set(affected))

    def failover(self, request_id):
        row = self.assignments[request_id]
        old_decode = row['decode']
        if self.decode is None or old_decode not in self.decode.workers or self.decode.workers[old_decode].health != 'failed':
            raise DecodeRouteError(f'{old_decode} is not failed')
        row['decode'] = self.decode.failover(request_id, row['slots'], failed_worker=old_decode)
        self.trace.append(dict(event='failover', request_id=request_id,
                               from_worker=old_decode, to_worker=row['decode']))
        return row['decode']

    def release(self, request_id):
        row = self.assignments.pop(request_id)
        if self.decode is not None:
            self.decode.release(request_id, row['decode'] if row['decode'] in self.decode.workers else None)
        self.prefill[row['prefill']].inflight = max(0, self.prefill[row['prefill']].inflight - 1)

    def snapshot(self):
        return dict(topology=self.topology,
                    prefill={name: dict(health=worker.health, inflight=worker.inflight)
                             for name, worker in self.prefill.items()},
                    decode=self.decode.status() if self.decode is not None else {},
                    assignments=dict(self.assignments))

    def _choose_prefill(self):
        candidates = [worker for worker in self.prefill if self.prefill[worker].health == 'ready']
        if not candidates:
            raise DecodeRouteError('no healthy prefill worker')
        return min((self.prefill[name] for name in candidates),
                   key=lambda worker: (worker.inflight, worker.name))
