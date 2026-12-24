"""Offline request-level metrics for PD Goodput; no NPU dependency."""
from __future__ import annotations
import math

SLO = {
    'strict': dict(ttft_ms=1000.0, tpot_ms=50.0),
    'standard': dict(ttft_ms=2000.0, tpot_ms=75.0),
    'relaxed': dict(ttft_ms=5000.0, tpot_ms=100.0),
}
HISTORICAL_SLO = dict(ttft_ms=2000.0, e2e_ms=10000.0)


def percentile(values, p):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * p / 100.0
    lo = int(pos); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (pos - lo) * (v[hi] - v[lo])


def summary(values):
    v = [x for x in values if x is not None]
    if not v:
        return dict(n=0, p50=None, p95=None, p99=None, max=None, mean=None)
    return dict(n=len(v), p50=percentile(v, 50), p95=percentile(v, 95),
                p99=percentile(v, 99), max=max(v), mean=sum(v) / len(v))


def observed_finish(row):
    if row.get('cancelled'):
        return 'cancelled'
    if row.get('finish') in ('rejected', 'failed', 'timeout', 'unfinished', 'cancelled'):
        return row['finish']
    expected = row.get('max_new_tokens')
    tokens = row.get('tokens') or []
    deliveries = row.get('deliveries') or []
    if expected is not None and len(tokens) == expected and len(deliveries) == len(tokens):
        return 'length'
    return 'unfinished'


def compute_request_metrics(trial, num_npus=4):
    rows = trial.get('requests', {})
    start = trial.get('start')
    # Use request timestamps; start is virtual origin if present. If missing,
    # derive from the earliest arrival.
    arrivals = [r.get('arrival') for r in rows.values() if r.get('arrival') is not None]
    if start is None:
        start = min(arrivals) if arrivals else 0
    computed = {}
    for rid, r in rows.items():
        arrival = r.get('arrival'); deliveries = list(r.get('deliveries') or [])
        tokens = list(r.get('tokens') or [])
        finish = observed_finish(r)
        out_n = len(deliveries)
        ttft = (deliveries[0] - arrival) / 1e6 if deliveries and arrival is not None else None
        e2e = (deliveries[-1] - arrival) / 1e6 if deliveries and arrival is not None else None
        itl = [(b - a) / 1e6 for a, b in zip(deliveries, deliveries[1:])]
        tpot = (deliveries[-1] - deliveries[0]) / 1e6 / (out_n - 1) if out_n > 1 else None
        f2s = (deliveries[1] - deliveries[0]) / 1e6 if out_n > 1 else None
        submitted = r.get('submitted', r.get('dispatched'))
        queue_ms = ((submitted - arrival) / 1e6 if submitted is not None and arrival is not None else None)
        if r.get('replica') is not None:
            fe = r.get('first_execute'); enq = r.get('enqueue')
            queue_before_execute = ((fe - arrival) / 1e6 if fe is not None and arrival is not None else None)
            queue_worker = ((fe - enq) / 1e6 if fe is not None and enq is not None else None)
        else:
            begin = r.get('begin'); ready = r.get('ready'); packed = r.get('packed')
            posted = r.get('posted'); restored = r.get('restored'); ack = r.get('ack')
            queue_before_execute = ((begin - arrival) / 1e6 if begin is not None and arrival is not None else None)
            queue_worker = ((begin - submitted) / 1e6 if begin is not None and submitted is not None else None)
        p_prefill_ms = ((r['ready'] - r['begin']) / 1e6 if r.get('ready') is not None and r.get('begin') is not None else None)
        pack_ms = ((r['packed'] - r['ready']) / 1e6 if r.get('packed') is not None and r.get('ready') is not None else None)
        post_ms = ((r['posted'] - r['packed']) / 1e6 if r.get('posted') is not None and r.get('packed') is not None else None)
        handoff_ms = ((r['restored'] - r['ready']) / 1e6 if r.get('restored') is not None and r.get('ready') is not None else None)
        transfer_ms = ((r['received'] - r['recv_start']) / 1e6 if r.get('received') is not None and r.get('recv_start') is not None else None)
        restore_ms = ((r['restored'] - r['received']) / 1e6 if r.get('restored') is not None and r.get('received') is not None else None)
        ready_ack_ms = ((r['ack'] - r['ready']) / 1e6 if r.get('ack') is not None and r.get('ready') is not None else None)
        single = out_n == 1 and finish == 'length'
        slo = {}
        for name, th in SLO.items():
            # Pre-declared single-output rule: TPOT is undefined (not a fake 0);
            # these requests pass the TPOT component as N/A and are judged by TTFT only.
            tpot_ok = True if single else bool(tpot is not None and tpot <= th['tpot_ms'])
            joint = bool(finish == 'length' and ttft is not None and ttft <= th['ttft_ms'] and tpot_ok)
            slo[name] = dict(joint=joint, ttft_ok=bool(ttft is not None and ttft <= th['ttft_ms']),
                             tpot_ok=tpot_ok,
                             single_token_rule='TPOT undefined (N/A, not zero); TTFT-only joint rule')
        hist_ok = bool(finish == 'length' and ttft is not None and e2e is not None and
                       ttft <= HISTORICAL_SLO['ttft_ms'] and e2e <= HISTORICAL_SLO['e2e_ms'])
        computed[rid] = dict(
            finish=finish, output_tokens=out_n, expected_output_tokens=r.get('max_new_tokens'),
            context_tokens=r.get('context_tokens'), single_output_token=single,
            ttft_ms=ttft, tpot_ms=tpot, e2e_ms=e2e, itl_ms=itl,
            itl_p95_ms=summary(itl)['p95'], itl_max_ms=max(itl) if itl else None,
            first_to_second_ms=f2s, queue_ms=queue_ms,
            queue_before_execute_ms=queue_before_execute, queue_worker_ms=queue_worker,
            prefill_ms=p_prefill_ms, pack_ms=pack_ms, post_ms=post_ms,
            handoff_ms=handoff_ms, transfer_ms=transfer_ms, restore_ms=restore_ms,
            ready_to_ack_ms=ready_ack_ms,
            historical_good=hist_ok, slo=slo,
            worker=r.get('replica', r.get('source')),
            target=r.get('target'),
            tokens=tokens, deliveries=deliveries, arrival_ns=arrival,
        )
    # completion/backlog and observation boundaries
    completed = [c for c in computed.values() if c['finish'] == 'length']
    submitted = len(computed)
    arrivals_sorted = sorted((r.get('arrival'), rid) for rid, r in rows.items()
                             if r.get('arrival') is not None)
    arr_span_ms = ((arrivals_sorted[-1][0] - arrivals_sorted[0][0]) / 1e6
                   if len(arrivals_sorted) > 1 else 0.0)
    horizon_virtual = (arrivals_sorted[-1][0] if arrivals_sorted else start)
    horizon_s = (horizon_virtual - start) / 1e9 if start is not None else 0.0
    # End is last delivery or finish; include release only if no deliveries.
    last_delivery = max((c['deliveries'][-1] for c in computed.values() if c['deliveries']), default=start)
    full_end = max(last_delivery, horizon_virtual)
    full_s = (full_end - start) / 1e9 if start is not None and full_end is not None else 0.0
    # event sweep for backlog: +1 at arrival, -1 at last delivery; count active
    events = []
    for rid, c in computed.items():
        if c['arrival_ns'] is not None:
            events.append((c['arrival_ns'], 0, 1))  # arrivals before departures at tie
            if c['finish'] == 'length' and c['deliveries']:
                events.append((c['deliveries'][-1], 1, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    active = 0; max_backlog = 0
    backlog_at_horizon = None
    for ts, kind, delta in events:
        active += delta
        max_backlog = max(max_backlog, active)
        if ts <= horizon_virtual:
            backlog_at_horizon = active
    if backlog_at_horizon is None:
        backlog_at_horizon = 0
    unfinished_in_window = sum(1 for c in computed.values()
                               if c['arrival_ns'] is not None and c['arrival_ns'] <= horizon_virtual
                               and (c['finish'] != 'length' or not c['deliveries'] or c['deliveries'][-1] > horizon_virtual))
    first_delivery_in_window = [c for c in computed.values()
        if c['finish'] == 'length' and c['deliveries'] and c['deliveries'][0] <= horizon_virtual]
    # request goodput in fixed steady window uses first-token/steady observation? For
    # joint SLO, require completion and last delivery within window as well.
    def slo_counts(items, name):
        n = sum(1 for c in items if c['slo'][name]['joint'])
        return n
    steady_rows = [c for c in completed if c['deliveries'] and c['deliveries'][-1] <= horizon_virtual]
    result = dict(
        submitted_count=submitted, completed_count=len(completed),
        cancelled_count=sum(c['finish'] == 'cancelled' for c in computed.values()),
        rejected_count=sum(c['finish'] == 'rejected' for c in computed.values()),
        failed_count=sum(c['finish'] in ('failed','timeout','unfinished') for c in computed.values()),
        single_output_token_count=sum(c['single_output_token'] for c in computed.values()),
        single_output_token_completed=sum(c['single_output_token'] and c['finish']=='length' for c in computed.values()),
        arrival_span_ms=arr_span_ms,
        offered_load_rps=(submitted / (arr_span_ms / 1000.0) if arr_span_ms > 0 else None),
        observation_steady_s=horizon_s, observation_full_s=full_s,
        real_elapsed_s=trial.get('real_elapsed_s'), idle_skipped_s=trial.get('idle_skipped_s'),
        backlog_max=max_backlog, backlog_at_arrival_horizon=backlog_at_horizon,
        unfinished_in_arrival_window=unfinished_in_window,
        drain_time_ms=(last_delivery - horizon_virtual) / 1e6 if last_delivery is not None else None,
        max_backlog_growth=max_backlog,
        request_throughput=len(completed) / full_s if full_s > 0 else None,
        request_throughput_steady=len(steady_rows) / horizon_s if horizon_s > 0 else None,
        input_token_throughput=sum(c['context_tokens'] or 0 for c in completed) / full_s if full_s > 0 else None,
        output_token_throughput=sum(c['output_tokens'] for c in completed) / full_s if full_s > 0 else None,
        output_token_throughput_steady=sum(c['output_tokens'] for c in steady_rows) / horizon_s if horizon_s > 0 else None,
        slo=dict(), historical_goodput=dict(
            slo_count=sum(c['historical_good'] for c in computed.values()),
            attainment=sum(c['historical_good'] for c in computed.values()) / submitted if submitted else None,
            goodput_rps=sum(c['historical_good'] for c in computed.values()) / full_s if full_s > 0 else None,
            per_chip_goodput_rps=(sum(c['historical_good'] for c in computed.values()) / full_s / num_npus) if full_s > 0 and num_npus else None,
            slo_ttft_ms=HISTORICAL_SLO['ttft_ms'], slo_e2e_ms=HISTORICAL_SLO['e2e_ms']),
        per_request=computed,
        latency=dict(
            ttft_ms=summary([c['ttft_ms'] for c in completed]),
            tpot_ms=summary([c['tpot_ms'] for c in completed if c['tpot_ms'] is not None]),
            itl_ms=summary([x for c in completed for x in c['itl_ms']]),
            per_request_itl_p95_ms=summary([c['itl_p95_ms'] for c in completed]),
            first_to_second_ms=summary([c['first_to_second_ms'] for c in completed]),
            e2e_ms=summary([c['e2e_ms'] for c in completed]),
            queue_ms=summary([c['queue_ms'] for c in computed.values()]),
            queue_before_execute_ms=summary([c['queue_before_execute_ms'] for c in computed.values()]),
            queue_worker_ms=summary([c['queue_worker_ms'] for c in computed.values()]),
            prefill_ms=summary([c['prefill_ms'] for c in computed.values()]),
            pack_ms=summary([c['pack_ms'] for c in computed.values()]),
            post_ms=summary([c['post_ms'] for c in computed.values()]),
            handoff_ms=summary([c['handoff_ms'] for c in computed.values()]),
            transfer_ms=summary([c['transfer_ms'] for c in computed.values()]),
            restore_ms=summary([c['restore_ms'] for c in computed.values()]),
            ready_to_ack_ms=summary([c['ready_to_ack_ms'] for c in computed.values()]),
        ),
        itl_over_50ms_ratio=(sum(x > 50 for c in completed for x in c['itl_ms']) /
                             max(1, sum(len(c['itl_ms']) for c in completed))),
        itl_over_100ms_ratio=(sum(x > 100 for c in completed for x in c['itl_ms']) /
                              max(1, sum(len(c['itl_ms']) for c in completed))),
        per_chip_consumed_npus=num_npus,
    )
    for name, th in SLO.items():
        good = sum(c['slo'][name]['joint'] for c in computed.values())
        steady_good = sum(c['slo'][name]['joint'] for c in steady_rows)
        single_ttft_ok = sum(c['single_output_token'] and c['finish'] == 'length'
                             and c['ttft_ms'] is not None and c['ttft_ms'] <= th['ttft_ms'] for c in computed.values())
        result['slo'][name] = dict(
            ttft_ms=th['ttft_ms'], tpot_ms=th['tpot_ms'],
            slo_count=good, slo_attainment=good / submitted if submitted else None,
            goodput_rps=good / full_s if full_s > 0 else None,
            per_chip_goodput_rps=(good / full_s / num_npus) if full_s > 0 and num_npus else None,
            steady_window_slo_count=steady_good,
            steady_window_attainment=steady_good / submitted if submitted else None,
            steady_window_goodput_rps=steady_good / horizon_s if horizon_s > 0 else None,
            steady_window_per_chip_goodput_rps=(steady_good / horizon_s / num_npus) if horizon_s > 0 and num_npus else None,
            single_output_token_ttft_only_ok=single_ttft_ok,
            single_token_rule='TPOT undefined (N/A, not zero); single-output requests judged by TTFT only; reported separately',
            goodput_requests_seconds=full_s,
        )
    return result
