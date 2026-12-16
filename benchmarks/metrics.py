"""Shared request/throughput/SLO metric calculations."""

from statistics import median


def percentile(values, fraction):
    values = sorted(values)
    if not values: return None
    if len(values) == 1: return values[0]
    pos = (len(values)-1)*fraction; lo=int(pos); hi=min(lo+1,len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(pos-lo)


def enrich_trial(trial, *, slo_ttft_ms=2000.0, slo_e2e_ms=10000.0):
    requests = trial.get("requests", {})
    ttft = [r["ttft_ms"] for r in requests.values()]
    tpot = [r["tpot_ms"] for r in requests.values() if r.get("tpot_ms") is not None]
    itl = [v for r in requests.values() for v in r.get("itl_ms", [])]
    max_itl = [r["max_itl_ms"] for r in requests.values()]
    success = [r for r in requests.values() if r.get("finish") == "length"]
    elapsed_s = trial.get("elapsed_ms", 0.0)/1000.0
    output_tokens = sum(r.get("output_tokens", 0) for r in requests.values())
    budget = trial.get("token_budget", 0)
    rounds = trial.get("rounds", [])
    used_budget = sum(r.get("prefill_tokens", 0)+r.get("decode_tokens", 0) for r in rounds)
    budget_capacity = len(rounds)*budget
    return dict(
        request_count=len(requests), completed_count=len(success), rejected_count=sum(r.get("finish") == "rejected" for r in requests.values()),
        cancelled_count=sum(r.get("finish") == "cancelled" for r in requests.values()), failed_count=sum(r.get("finish") not in ("length", "cancelled", "rejected") for r in requests.values()),
        ttft_ms=dict(median=median(ttft) if ttft else None,p95=percentile(ttft,.95),maximum=max(ttft) if ttft else None),
        tpot_ms=dict(median=median(tpot) if tpot else None,p95=percentile(tpot,.95)),
        itl_ms=dict(median=median(itl) if itl else None,p95=percentile(itl,.95),maximum=max(itl) if itl else None),
        per_request_max_itl_ms=dict(median=median(max_itl) if max_itl else None,p95=percentile(max_itl,.95)),
        e2e_ms=dict(median=median(r["e2e_ms"] for r in requests.values()) if requests else None,p95=percentile([r["e2e_ms"] for r in requests.values()],.95)),
        request_throughput=len(success)/elapsed_s if elapsed_s else None, token_throughput=output_tokens/elapsed_s if elapsed_s else None,
        slo_goodput=sum(r["e2e_ms"] <= slo_e2e_ms and r["ttft_ms"] <= slo_ttft_ms for r in requests.values())/elapsed_s if elapsed_s else None,
        slo_ttft_ms=slo_ttft_ms,slo_e2e_ms=slo_e2e_ms, token_budget_utilization=used_budget/budget_capacity if budget_capacity else None,
        kv_blocked_rounds=sum(1 for r in rounds if r.get("free_slots",0)==0), observation_elapsed_s=elapsed_s)
