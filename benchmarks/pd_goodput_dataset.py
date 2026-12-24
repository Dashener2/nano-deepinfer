"""Azure 2024 production trace audit and frozen workload builder for PD Goodput."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, random
from array import array
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

SOURCE = {
    'code': ('https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv',
             '71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f'),
    'conversation': ('https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv',
                     'a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941'),
}
CAP_CONTEXT = 4096
CAP_GENERATED = 512
CACHE_CAPACITY = 8192
WINDOW_OFFSETS_S = (0, 2 * 86400, 4 * 86400)
WINDOW_SECONDS = 3600
REQUESTS_PER_WINDOW = 512
MIXED_PER_SOURCE = 256
TOKEN_SEED = 2026
VOCAB_SIZE = 248320


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def quantile_sorted(values, p):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def hist_quantiles(hist, ps=(50, 90, 95, 99)):
    keys = sorted(k for k, v in hist.items() if v)
    total = sum(hist.values())
    out = {}
    for p in ps:
        target = total * p / 100.0
        cum = 0
        value = keys[-1] if keys else None
        for k in keys:
            cum += hist[k]
            if cum >= target:
                value = k
                break
        out[str(p)] = value
    return out


def hist_summary(hist, n=None):
    n = sum(hist.values()) if n is None else n
    if not n:
        return dict(n=0)
    keys = sorted(hist)
    total = sum(hist.values()) * 1.0
    mean = sum(k * v for k, v in hist.items()) / total
    var = sum((k - mean) ** 2 * v for k, v in hist.items()) / total
    return dict(n=n, mean=mean, std=math.sqrt(var), min=keys[0], max=keys[-1],
                **{f'p{p}': v for p, v in hist_quantiles(hist).items()})


def audit_and_select(path, kind, *, cap_context=CAP_CONTEXT, cap_generated=CAP_GENERATED):
    path = Path(path)
    digest = sha(path)
    expected = SOURCE[kind][1]
    if digest != expected:
        raise ValueError(f'{kind} source sha256 mismatch: {digest} != {expected}')
    context_hist = Counter(); generated_hist = Counter()
    accepted_context_hist = Counter(); accepted_generated_hist = Counter()
    rejected_context_hist = Counter(); rejected_generated_hist = Counter()
    ratios = array('f'); gaps_us = array('q')
    n = accepted_n = 0; invalid = 0; reject_ctx = reject_gen = reject_both = 0
    sum_c = sum_g = sum_cc = sum_gg = sum_cg = 0.0
    accepted_sum_c = accepted_sum_g = 0.0
    first_ts = last_ts = None; origin = None
    max_c = max_g = 0
    burst = {s: (Counter(), 0) for s in (1, 10, 60)}
    # Rolling timestamp deques are handled by simple queues of timestamps.
    from collections import deque
    windows = {w: [] for w in range(len(WINDOW_OFFSETS_S))}
    window_started = {w: False for w in windows}
    window_filtered = {w: {'rows_in_window': 0, 'selected': 0, 'reject_context': 0,
                           'reject_generated': 0, 'reject_invalid': 0,
                           'window_start': None, 'selected_first': None, 'selected_last': None}
                       for w in windows}
    started_wall = WINDOW_OFFSETS_S
    window_starts_abs = {}
    rolling = {s: deque() for s in burst}
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:3] != ['TIMESTAMP', 'ContextTokens', 'GeneratedTokens']:
            raise ValueError(f'unexpected header {header}')
        origin_dt = None; origin_date = None; origin_sec = 0.0; date_cache = {}
        for line_no, row in enumerate(reader, 2):
            stamp = row[0]
            if origin_dt is None:
                origin_dt = datetime.fromisoformat(stamp.replace('Z', '+00:00')).astimezone(timezone.utc)
                origin_date = origin_dt.date()
                origin_sec = (origin_dt.hour * 3600 + origin_dt.minute * 60 + origin_dt.second
                              + origin_dt.microsecond / 1e6)
                for w, off in enumerate(started_wall):
                    window_starts_abs[w] = origin_dt + timedelta(seconds=off)
            date_part = stamp[:10]
            day_base = date_cache.get(date_part)
            if day_base is None:
                d_obj = datetime.fromisoformat(date_part + 'T00:00:00+00:00').astimezone(timezone.utc)
                day_base = (d_obj.date() - origin_date).days * 86400.0
                date_cache[date_part] = day_base
            frac = (int(stamp[20:26]) / 1e6 if len(stamp) > 19 and stamp[19] == '.' else 0.0)
            time_sec = (int(stamp[11:13]) * 3600 + int(stamp[14:16]) * 60 + int(stamp[17:19]) + frac)
            t_s = day_base + time_sec - origin_sec
            ts_string = stamp
            c = int(row[1]); g = int(row[2])
            n += 1
            if n == 1:
                first_ts = origin_dt
                origin = origin_dt
            last_ts = origin_dt + timedelta(seconds=t_s)
            # exact length histograms and moments
            context_hist[c] += 1; generated_hist[g] += 1
            sum_c += c; sum_g += g; sum_cc += c*c; sum_gg += g*g; sum_cg += c*g
            max_c = max(max_c, c); max_g = max(max_g, g)
            ratios.append(c / max(1, g))
            # interarrival
            if n > 1:
                gap = t_s - prev_s
                gaps_us.append(max(0, int(round(gap * 1e6))))
            prev_s = t_s
            # rolling burst counters
            for sec in burst:
                q = rolling[sec]
                q.append(t_s)
                while q and q[0] < t_s - sec:
                    q.popleft()
                if len(q) > burst[sec][1]:
                    burst[sec] = (burst[sec][0], len(q))
            # global filtering stats
            bad = c <= 0 or g <= 0
            too_c = c > cap_context
            too_g = g > cap_generated
            if bad:
                invalid += 1
            else:
                if too_c and too_g:
                    reject_both += 1
                elif too_c:
                    reject_ctx += 1
                elif too_g:
                    reject_gen += 1
                else:
                    accepted_n += 1
                    accepted_context_hist[c] += 1; accepted_generated_hist[g] += 1
                    accepted_sum_c += c; accepted_sum_g += g
            if too_c or too_g or bad:
                if too_c:
                    rejected_context_hist[c] += 1
                if too_g:
                    rejected_generated_hist[g] += 1
            # fixed windows: collect first eligible requests; count all window rows/rejects
            for w, start in window_starts_abs.items():
                end = start + timedelta(seconds=WINDOW_SECONDS)
                start_s = WINDOW_OFFSETS_S[w]
                if start_s <= t_s < start_s + WINDOW_SECONDS:
                    wf = window_filtered[w]
                    wf['rows_in_window'] += 1
                    if bad:
                        wf['reject_invalid'] += 1
                    elif too_c:
                        wf['reject_context'] += 1
                    elif too_g:
                        wf['reject_generated'] += 1
                    elif len(windows[w]) < REQUESTS_PER_WINDOW:
                        if wf['window_start'] is None:
                            wf['window_start'] = start.isoformat()
                        if wf['selected_first'] is None:
                            wf['selected_first'] = ts_string
                        wf['selected_last'] = ts_string
                        windows[w].append(dict(source_line=line_no, timestamp=ts_string,
                                               context=c, generated=g,
                                               arrival_ms=(t_s - start_s) * 1000.0))
                        wf['selected'] += 1
                    break
    # finalize distributions
    ratio_sorted = sorted(ratios); gap_sorted = sorted(gaps_us)
    stats = dict(
        kind=kind, source_file=path.name, source_url=SOURCE[kind][0], source_sha256=digest,
        total_rows=n, first_timestamp=first_ts.isoformat(), last_timestamp=last_ts.isoformat(),
        span_seconds=(last_ts - first_ts).total_seconds(),
        raw_request_rate=n / (last_ts - first_ts).total_seconds(),
        context=hist_summary(context_hist, n), generated=hist_summary(generated_hist, n),
        input_output_ratio=dict(mean=float(sum_c / max(1e-9, sum_g)),
            p50=quantile_sorted(ratio_sorted, 50), p90=quantile_sorted(ratio_sorted, 90),
            p95=quantile_sorted(ratio_sorted, 95), p99=quantile_sorted(ratio_sorted, 99)),
        pearson_corr_context_generated=float((n*sum_cg - sum_c*sum_g) /
            math.sqrt(max(1e-12, (n*sum_cc - sum_c*sum_c) * (n*sum_gg - sum_g*sum_g)))),
        interarrival_ms=dict(mean=float(sum(gaps_us) / len(gaps_us) / 1000.0) if gaps_us else None,
            p50=quantile_sorted(gap_sorted, 50) / 1000.0 if gap_sorted else None,
            p90=quantile_sorted(gap_sorted, 90) / 1000.0 if gap_sorted else None,
            p95=quantile_sorted(gap_sorted, 95) / 1000.0 if gap_sorted else None,
            p99=quantile_sorted(gap_sorted, 99) / 1000.0 if gap_sorted else None,
            max=max(gap_sorted) / 1000.0 if gap_sorted else None,
            cv=float((lambda mean: math.sqrt(max(0.0, sum((x/1000.0-mean)**2 for x in gaps_us)/len(gaps_us)))/mean if mean else 0.0)(sum(gaps_us)/len(gaps_us)/1000.0)) if gaps_us else None,
            lt_1ms_fraction=sum(x < 1000 for x in gaps_us) / len(gaps_us) if gaps_us else None,
            lt_10ms_fraction=sum(x < 10000 for x in gaps_us) / len(gaps_us) if gaps_us else None),
        burstiness=dict(max_arrivals_1s=burst[1][1], max_arrivals_10s=burst[10][1],
            max_arrivals_60s=burst[60][1],
            peak_to_mean_1s=(burst[1][1] / (n / (last_ts-first_ts).total_seconds())) if n else None,
            peak_to_mean_10s=(burst[10][1] / (10 * n / (last_ts-first_ts).total_seconds())) if n else None,
            peak_to_mean_60s=(burst[60][1] / (60 * n / (last_ts-first_ts).total_seconds())) if n else None),
        capability=dict(cap_context=cap_context, cap_generated=cap_generated,
            cache_capacity=CACHE_CAPACITY,
            accepted=accepted_n, accepted_fraction=accepted_n / n,
            rejected_context_count=reject_ctx, rejected_generated_count=reject_gen,
            rejected_both=reject_both, rejected_invalid=invalid,
            reject_context_fraction=reject_ctx / n, reject_generated_fraction=reject_gen / n,
            accepted_mean_context=accepted_sum_c / accepted_n if accepted_n else None,
            accepted_mean_generated=accepted_sum_g / accepted_n if accepted_n else None,
            accepted_context=hist_summary(accepted_context_hist, accepted_n),
            accepted_generated=hist_summary(accepted_generated_hist, accepted_n),
            rejected_context_distribution=hist_summary(rejected_context_hist),
            rejected_generated_distribution=hist_summary(rejected_generated_hist),
            bias_note='Requests outside context/generated capability are counted and never silently dropped; accepted stream is shorter on average than raw production trace.'),
        windows={f'w{w}': dict(requested_offset_s=WINDOW_OFFSETS_S[w],
            requested_start=window_starts_abs[w].isoformat(),
            requested_end=(window_starts_abs[w] + timedelta(seconds=WINDOW_SECONDS)).isoformat(),
            **window_filtered[w], requests=len(windows[w])) for w in windows},
    )
    return stats, windows


def tokens_for(length, source_line, seed=TOKEN_SEED, vocab_size=VOCAB_SIZE):
    rng = random.Random(seed + source_line * 1000003)
    return [rng.randrange(2, vocab_size) for _ in range(length)]


def make_workload(kind, windows, source_stats, *, mixed=False):
    if mixed:
        requests = []
        for wi in range(3):
            code_rows = windows['code'][wi][:MIXED_PER_SOURCE]
            conv_rows = windows['conversation'][wi][:MIXED_PER_SOURCE]
            combined = ([('code', r) for r in code_rows] + [('conversation', r) for r in conv_rows])
            combined.sort(key=lambda x: (x[1]['arrival_ms'], x[0], x[1]['source_line']))
            for idx, (src, r) in enumerate(combined):
                rid = f'mixed-w{wi}-{src[:1]}-{r["source_line"]}'
                requests.append(dict(name=rid, source_dataset=src, source_line=r['source_line'],
                    source_timestamp=r['timestamp'], arrival_ms=round(r['arrival_ms'], 6),
                    context_tokens=r['context'], generated_tokens=r['generated'],
                    prompt_ids=tokens_for(r['context'], r['source_line']),
                    max_new_tokens=r['generated'], eos_token_id=None,
                    token_seed=TOKEN_SEED + r['source_line'] * 1000003))
            # window wrapper records the two source windows
        return dict(requests=requests, window_labels=['w0', 'w1', 'w2'], ratio='1:1_code:conversation')
    return None


def build_workloads(stats_by_kind, windows_by_kind, out_dir):
    out = Path(out_dir); (out / 'workloads').mkdir(parents=True, exist_ok=True)
    manifest = dict(schema_version=2, dataset='AzureLLMInferenceTrace2024', token_seed=TOKEN_SEED,
        vocab_size=VOCAB_SIZE, input_text_policy='deterministic synthetic token IDs from Azure trace lengths; not real user text',
        capability=stats_by_kind['code']['capability'], cache_capacity=CACHE_CAPACITY,
        eos_disabled=True, greedy=True, files={})
    for kind in ('code', 'conversation'):
        for wi in range(3):
            rows = windows_by_kind[kind][wi]
            reqs = []
            for idx, r in enumerate(rows):
                rid = f'{kind}-w{wi}-{idx:04d}'
                reqs.append(dict(name=rid, source_dataset=kind, source_line=r['source_line'],
                    source_timestamp=r['timestamp'], arrival_ms=round(r['arrival_ms'], 6),
                    context_tokens=r['context'], generated_tokens=r['generated'],
                    prompt_ids=tokens_for(r['context'], r['source_line']),
                    max_new_tokens=r['generated'], eos_token_id=None,
                    token_seed=TOKEN_SEED + r['source_line'] * 1000003))
            payload = dict(schema_version=2, dataset_kind=kind, window=f'w{wi}',
                source_file=SOURCE[kind][0].rsplit('/', 1)[-1], source_url=SOURCE[kind][0],
                source_sha256=SOURCE[kind][1], requested_window_start=stats_by_kind[kind]['windows'][f'w{wi}']['requested_start'],
                requested_window_end=stats_by_kind[kind]['windows'][f'w{wi}']['requested_end'],
                window_filtered=stats_by_kind[kind]['windows'][f'w{wi}'],
                time_scale_base=1.0, token_seed=TOKEN_SEED, vocab_size=VOCAB_SIZE,
                input_text_note=manifest['input_text_policy'], requests=reqs)
            content = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
            payload['workload_content_sha256'] = hashlib.sha256(content).hexdigest()
            gz_path = out / 'workloads' / f'{kind}-w{wi}.json.gz'
            with gzip.open(gz_path, 'wt', encoding='utf-8', compresslevel=6) as f:
                json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
            manifest['files'][f'{kind}-w{wi}.json.gz'] = dict(
                kind=kind, window=f'w{wi}', requests=len(reqs),
                source_sha256=SOURCE[kind][1],
                workload_content_sha256=payload['workload_content_sha256'],
                file_sha256=hashlib.sha256(gz_path.read_bytes()).hexdigest(),
                source_lines=[rows[0]['source_line'], rows[-1]['source_line']],
                selected_span_ms=round(rows[-1]['arrival_ms'] - rows[0]['arrival_ms'], 6),
                mean_context=sum(r['context'] for r in rows) / len(rows),
                mean_generated=sum(r['generated'] for r in rows) / len(rows),
                filtered=stats_by_kind[kind]['windows'][f'w{wi}'])
    # mixed 50:50 fixed ratio from the same frozen windows
    for wi in range(3):
        code_rows = windows_by_kind['code'][wi][:MIXED_PER_SOURCE]
        conv_rows = windows_by_kind['conversation'][wi][:MIXED_PER_SOURCE]
        combined = ([('code', r) for r in code_rows] + [('conversation', r) for r in conv_rows])
        combined.sort(key=lambda x: (x[1]['arrival_ms'], x[0], x[1]['source_line']))
        reqs = []
        for idx, (src, r) in enumerate(combined):
            rid = f'mixed-w{wi}-{idx:04d}'
            reqs.append(dict(name=rid, source_dataset=src, source_line=r['source_line'],
                source_timestamp=r['timestamp'], arrival_ms=round(r['arrival_ms'], 6),
                context_tokens=r['context'], generated_tokens=r['generated'],
                prompt_ids=tokens_for(r['context'], r['source_line']),
                max_new_tokens=r['generated'], eos_token_id=None,
                token_seed=TOKEN_SEED + r['source_line'] * 1000003))
        payload = dict(schema_version=2, dataset_kind='mixed', window=f'w{wi}',
            ratio='1:1_code:conversation', source_components=['code-w%d' % wi, 'conversation-w%d' % wi],
            source_urls=[SOURCE['code'][0], SOURCE['conversation'][0]],
            source_sha256s=[SOURCE['code'][1], SOURCE['conversation'][1]],
            time_scale_base=1.0, token_seed=TOKEN_SEED, vocab_size=VOCAB_SIZE,
            input_text_note=manifest['input_text_policy'], requests=reqs)
        content = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
        payload['workload_content_sha256'] = hashlib.sha256(content).hexdigest()
        gz_path = out / 'workloads' / f'mixed-w{wi}.json.gz'
        with gzip.open(gz_path, 'wt', encoding='utf-8', compresslevel=6) as f:
            json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
        manifest['files'][f'mixed-w{wi}.json.gz'] = dict(
            kind='mixed', window=f'w{wi}', requests=len(reqs), ratio='1:1_code:conversation',
            source_components=['code-w%d' % wi, 'conversation-w%d' % wi],
            source_sha256s=[SOURCE['code'][1], SOURCE['conversation'][1]],
            workload_content_sha256=payload['workload_content_sha256'],
            file_sha256=hashlib.sha256(gz_path.read_bytes()).hexdigest(),
            source_lines={'code': [code_rows[0]['source_line'], code_rows[-1]['source_line']],
                          'conversation': [conv_rows[0]['source_line'], conv_rows[-1]['source_line']]},
            selected_span_ms=round(combined[-1][1]['arrival_ms'] - combined[0][1]['arrival_ms'], 6),
            mean_context=sum(r['context_tokens'] for r in reqs) / len(reqs),
            mean_generated=sum(r['generated_tokens'] for r in reqs) / len(reqs),
            filtered=dict(code=stats_by_kind['code']['windows'][f'w{wi}'],
                          conversation=stats_by_kind['conversation']['windows'][f'w{wi}']))
    (out / 'workloads' / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--code-csv', type=Path, default=Path('/tmp/azure-llm/code.csv'))
    ap.add_argument('--conversation-csv', type=Path, default=Path('/tmp/azure-llm/conversation.csv'))
    ap.add_argument('--out-dir', type=Path, default=Path('docs/new_job/pd_goodput_benchmark'))
    ap.add_argument('--cap-context', type=int, default=CAP_CONTEXT)
    ap.add_argument('--cap-generated', type=int, default=CAP_GENERATED)
    args = ap.parse_args()
    stats = {}; windows = {}
    for kind, path in (('code', args.code_csv), ('conversation', args.conversation_csv)):
        print('auditing', kind, path, flush=True)
        s, w = audit_and_select(path, kind, cap_context=args.cap_context,
                                cap_generated=args.cap_generated)
        stats[kind] = s; windows[kind] = w
        print(kind, 'rows', s['total_rows'], 'rate', s['raw_request_rate'],
              'accepted', s['capability']['accepted_fraction'], flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'dataset_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    (args.out_dir / 'window_cache.json').write_text(json.dumps({k: {str(w): v for w, v in vv.items()} for k, vv in windows.items()}, ensure_ascii=False, indent=2) + '\n')
    manifest = build_workloads(stats, windows, args.out_dir)
    print('built workloads', len(manifest['files']), flush=True)


if __name__ == '__main__':
    main()
