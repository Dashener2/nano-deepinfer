"""Per-run statistics; missing observations are not zeroes."""
from statistics import median


def percentile(values, fraction):
    data = sorted(values)
    if not data:
        return None
    pos = fraction * (len(data)-1)
    i = int(pos)
    return data[i] + (pos-i)*(data[min(i+1,len(data)-1)]-data[i])


def distribution(values):
    data = [v for v in values if v is not None]
    return dict(n=len(data), median=median(data) if data else None,
                p95=percentile(data,.95), maximum=max(data, default=None))


def latencies(rows):
    gaps = [r.get('itl_ms') or [] for r in rows]
    return dict(ttft_ms=distribution(r.get('ttft_ms') for r in rows),
                e2e_ms=distribution(r.get('e2e_ms') for r in rows),
                tpot_ms=distribution(sum(g)/len(g) for g in gaps if g),
                itl_ms=distribution(x for g in gaps for x in g),
                per_request_max_itl_ms=distribution(max(g) for g in gaps if g))


def enrich_trial(trial, *, slo_ttft_ms=2000., slo_e2e_ms=10000.):
    rows = list(trial['requests'].values())
    success = [r for r in rows if r.get('finish') == 'length']
    good = sum(all(r.get(k) is not None and 0 <= r[k] <= limit for k,limit in
                   [('ttft_ms',slo_ttft_ms),('e2e_ms',slo_e2e_ms)]) for r in success)
    seconds = (trial.get('elapsed_ms') or 0)/1000
    def rate(n):
        return n/seconds if seconds > 0 else None
    rounds = trial['rounds']
    used = sum(r['prefill_tokens']+r['decode_tokens'] for r in rounds)
    capacity = len(rounds)*trial['token_budget']
    observable = bool(rows) and all('admission_events' in r for r in rows)
    rejected = sum(r.get('finish') == 'rejected' for r in rows)
    cancelled = sum(r.get('finish') == 'cancelled' for r in rows)
    result = dict(**latencies(success), request_count=len(rows), submitted_count=len(rows),
                  completed_count=len(success), rejected_count=rejected, cancelled_count=cancelled,
                  failed_count=len(rows)-len(success)-rejected-cancelled, slo_count=good,
                  slo_fraction=good/len(rows) if rows else None, slo_goodput=rate(good),
                  slo_ttft_ms=slo_ttft_ms, slo_e2e_ms=slo_e2e_ms, observation_elapsed_s=seconds,
                  request_throughput=rate(len(success)), token_throughput=rate(sum(r['output_tokens'] for r in success)),
                  token_budget_utilization=used/capacity if capacity else None,
                  full_rounds=sum(r['free_slots']==0 for r in rounds) if rounds and all(
                      r.get('free_slots') is not None for r in rounds) else None, admission_observable=observable)
    for reason, label in [('kv_capacity','kv'), ('concurrency','concurrency'), ('budget','budget')]:
        events = [e for r in rows for e in r.get('admission_events',[]) if e['reason']==reason]
        indices = {e['round'] for e in events}
        result[label+'_blocked_rounds'] = len(indices) if observable else None
        result[label+'_blocked_requests'] = len({e['request_id'] for e in events}) if observable else None
        result[label+'_blocked_ms'] = sum(rounds[i]['wall_ms'] for i in indices) if observable else None
    return result
