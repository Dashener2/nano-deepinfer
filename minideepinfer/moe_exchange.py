"""Two-rank FP32 dispatch and inverse exchange with precomputed routing."""

import time

import torch
import torch.distributed as dist

from .moe_collective import cli, exchange
from .moe_evidence import fingerprint
from .moe_eplb import MoEBlock, block_placement, dispatch_plan


def fixture(seed, tokens, hidden, distribution):
    torch.manual_seed(2026)
    model = MoEBlock(hidden, 2*hidden, 8, 2).eval()
    model.router.gate.bias.data.zero_()
    x = torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(seed))
    logits = model.router.gate(x)
    if distribution == 'hot':
        logits[:, :2] += 4
    elif distribution == 'shift':
        logits[:, 4:6] += 4
    elif distribution == 'uniform':
        for i in range(tokens):
            logits[i, [i % 8, (i+3) % 8]] += 8
    elif distribution != 'natural':
        raise ValueError('unknown distribution')
    values, ids = logits.topk(2, dim=1)
    return model, x, ids, values.softmax(dim=1)


def check_routes(actual, expected):
    if actual.shape != expected.shape or not torch.equal(actual, expected):
        raise ValueError('wrong source, position, expert or replica')


class Layer:
    """A fixed placement, local expert bank and replayable source shard."""

    def __init__(self, rank, device, data, placement, sources):
        from copy import deepcopy
        model, x, ids, weights = data
        self.rank, self.device = rank, device
        self.bank = {e: deepcopy(model.experts[e]).to(device) for e, ranks in placement.items() if rank in ranks}
        self.weight_bytes = sum(p.numel()*p.element_size() for m in self.bank.values() for p in m.parameters())
        self.local = [i for i, source in enumerate(sources) if source == rank]
        self.x = x[self.local].to(device)
        self.weights = weights[self.local].to(device)
        routes = dispatch_plan(ids, sources, placement, 2)
        # Each record: source, global token, top-k position, expert, destination.
        trace = [(r['source_device'], r['token'], r['position'], r['expert'], r['target_device']) for r in routes]
        if len({t[:3] for t in trace}) != len(x)*2 or not torch.allclose(weights.sum(1), torch.ones(len(x))):
            raise ValueError('invalid logical routes')
        self.trace = sorted((t for t in trace if t[0] == rank), key=lambda t:t[4])
        incoming = sorted((t for t in trace if t[4] == rank), key=lambda t:t[0])
        self.sends = [sum(t[4] == r for t in self.trace) for r in range(2)]
        self.receives = [sum(t[0] == r for t in incoming) for r in range(2)]
        self.meta = torch.tensor(self.trace, dtype=torch.float32, device=device).reshape(-1, 5)
        self.expected = torch.tensor(incoming, dtype=torch.float32).reshape(-1, 5)
        local_id = {token:i for i, token in enumerate(self.local)}
        order = [2*local_id[t[1]] + t[2] for t in self.trace]
        if sorted(order) != list(range(2*len(self.local))):
            raise ValueError('missing or duplicate top-k position')
        self.gather = torch.tensor([i//2 for i in order], dtype=torch.long, device=device)
        self.inverse = torch.tensor(order, dtype=torch.long).argsort().to(device)
        self.groups = {e: torch.tensor([i for i,t in enumerate(incoming) if t[3] == e],
                                       dtype=torch.long, device=device) for e in sorted({t[3] for t in incoming})}

    def execute(self, host_group, *, corrupt=False):
        def transfer(tensor, send, recv):
            if host_group is None:
                return exchange(tensor, send, recv, dist.group.WORLD)
            return exchange(tensor.cpu(), send, recv, host_group).to(self.device)

        marks = {}
        def mark(name):
            torch.npu.synchronize(self.device)
            marks[name] = time.perf_counter_ns()

        mark('ready')
        dist.barrier()
        mark('start')
        packed = torch.cat((self.meta, self.x.index_select(0, self.gather)), dim=1)
        mark('pack')
        received = transfer(packed, self.sends, self.receives)
        mark('dispatch')
        reply = torch.empty_like(received)
        reply[:, :5] = received[:, :5]
        for expert, positions in self.groups.items():
            rows = received.index_select(0, positions)
            module = self.bank[expert]
            if corrupt and expert == min(self.groups):
                module = self.bank[next(e for e in self.bank if e != expert)]
            rows[:, 5:] = module(rows[:, 5:].contiguous())
            reply.index_copy_(0, positions, rows)
        mark('compute')
        returned = transfer(reply, self.receives, self.sends)
        mark('return')
        ordered = returned.index_select(0, self.inverse)[:, 5:]
        combined = (ordered.reshape(len(self.local), 2, self.x.shape[1])*self.weights.unsqueeze(-1)).sum(1)
        mark('combine')
        check_routes(received[:, :5].cpu(), self.expected)
        check_routes(returned[:, :5].cpu(), self.meta.cpu())
        return combined.cpu(), marks


@torch.no_grad()
def verify(rank, device):
    host = dist.new_group(backend='gloo')
    cases = []
    base = block_placement(8, 2)
    replicas = {**base, 0:(0, 1), 1:(0, 1)}
    try:
        for label, distribution, layout, count in (
                ('natural', 'natural', base, 32),
                ('uniform', 'uniform', base, 32), ('hot_empty_rank', 'hot', base, 32),
                ('replicas', 'hot', replicas, 32), ('uneven', 'natural', base, 33),
                ('wrong_mapping', 'uniform', base, 32)):
            data = fixture(4040, count, 16, distribution)
            model, x, ids, weights = data
            layer = Layer(rank, device, data, layout, [i%2 for i in range(count)])
            oracle = model.reference_forward(x, ids, weights)[layer.local]
            staged, _ = layer.execute(host)
            negative = label == 'wrong_mapping'
            actual, _ = layer.execute(None, corrupt=negative)
            close = torch.allclose(actual, oracle, atol=2e-4, rtol=2e-4)
            if close == negative or not torch.allclose(staged, oracle, atol=2e-4, rtol=2e-4):
                raise AssertionError(label)
            if not negative:
                torch.testing.assert_close(actual, staged, atol=2e-4, rtol=2e-4)
            cases.append(dict(case=label, input_seed=4040, weight_seed=2026, weights=fingerprint(model.experts),
                              local_ids=layer.local, output=actual.tolist() if label == 'natural' else None,
                              trace=layer.trace, sends=layer.sends, receives=layer.receives,
                              payload_bytes=sum(layer.sends)*16*4*2, metadata_bytes=sum(layer.sends)*5*4*2,
                              padding_bytes=0, output_allclose=close, negative=negative,
                              max_abs=float((actual-oracle).abs().max()), host_delta=float((actual-staged).abs().max()),
                              weight_bytes=layer.weight_bytes, exactly_once=True))
    finally:
        dist.destroy_process_group(host)
    return dict(cases=cases, dtype='float32', atol=2e-4, rtol=2e-4,
                trace_columns=['source','global_token','position','expert','target'])


def compare_original(report, devices):
    from .verify_moe_ep import run_case
    original = torch.empty(32, 16)
    row = run_case(2026, devices, block_placement(8, 2), input_seed=4040, capture=original)
    if not row['execution_passed']:
        raise RuntimeError(row)
    for rank in report['ranks']:
        case = rank['cases'][0]
        if case['weights'] != row['weights_sha256']:
            raise ValueError('different expert weights')
        torch.testing.assert_close(torch.tensor(case['output']), original[case['local_ids']],
                                   atol=2e-4, rtol=2e-4)
    report.update(original_host=row, original_host_match=True)


if __name__ == '__main__':
    cli(verify, 'moe_exchange.py', 'verify_moe_ep.py', finalize=compare_original)
