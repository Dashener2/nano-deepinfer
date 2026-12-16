"""Download/convert Azure LLM traces into deterministic replay workloads."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

SOURCE_URLS = {
    "code": "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv",
    "conversation": "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv",
}


def parse_timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def synthetic_tokens(length, request_index, seed=2026, vocab_size=248320):
    rng = random.Random(seed + request_index * 1000003)
    return [rng.randrange(2, vocab_size) for _ in range(length)]


def convert(source, kind, output, *, window_start=None, window_seconds=None,
            limit=256, time_scale=1.0, seed=2026, vocab_size=248320,
            max_context=192, max_generated=32, include_csv=None):
    if time_scale <= 0 or limit < 1:
        raise ValueError("time_scale and limit must be positive")
    source = Path(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    start_bound = parse_timestamp(window_start) if window_start else None
    rows, filtered = [], {"before_window": 0, "after_window": 0, "context": 0, "generated": 0}
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        first_timestamp = None
        window_end = None
        for source_line, row in enumerate(reader, 2):
            timestamp = parse_timestamp(row["TIMESTAMP"])
            if first_timestamp is None:
                first_timestamp = timestamp
            if start_bound and timestamp < start_bound:
                filtered["before_window"] += 1
                continue
            if start_bound is None:
                start_bound = timestamp
            if window_seconds is not None and window_end is None:
                window_end = start_bound.timestamp() + window_seconds
            if window_end is not None and timestamp.timestamp() >= window_end:
                filtered["after_window"] += 1
                if rows:
                    break
                continue
            context = int(row["ContextTokens"])
            generated = int(row["GeneratedTokens"])
            if context < 1 or context > max_context:
                filtered["context"] += 1
                continue
            if generated < 1 or generated > max_generated:
                filtered["generated"] += 1
                continue
            if rows and timestamp < rows[-1]["timestamp"]:
                raise ValueError("timestamps are not monotonic inside selected window")
            rows.append(dict(timestamp=timestamp, context_tokens=context,
                             generated_tokens=generated, source_line=source_line))
            if len(rows) >= limit:
                break
    if not rows:
        raise ValueError("selected window has no usable requests")
    origin = rows[0]["timestamp"]
    requests = []
    for index, row in enumerate(rows):
        arrival_ms = (row["timestamp"] - origin).total_seconds() * 1000.0 * time_scale
        requests.append(dict(
            name=f"{kind}-{index:04d}", arrival_ms=round(arrival_ms, 6),
            prompt_ids=synthetic_tokens(row["context_tokens"], index, seed, vocab_size),
            max_new_tokens=row["generated_tokens"], eos_token_id=None,
            context_tokens=row["context_tokens"], generated_tokens=row["generated_tokens"],
            source_line=row["source_line"], source_timestamp=row["timestamp"].isoformat(),
        ))
    workload = dict(schema_version=1, dataset="AzureLLMInferenceTrace2024",
                    dataset_kind=kind, source_url=SOURCE_URLS.get(kind),
                    source_file=source.name, source_sha256=source_hash,
                    sampling=dict(window_start=origin.isoformat(), window_seconds=window_seconds,
                                  limit=limit, returned=len(requests), filtered=filtered),
                    time_scale=time_scale, seed=seed, vocab_size=vocab_size,
                    input_text="synthetic_token_ids_from_trace_lengths",
                    input_text_note="Azure publishes lengths, not prompt text; token IDs are deterministic synthetic placeholders and must not be described as real-text inference.",
                    requests=requests)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(workload, ensure_ascii=False, indent=2) + "\n")
    if include_csv:
        csv_path = Path(include_csv); csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["name", "arrival_ms", "context_tokens", "generated_tokens", "source_line", "source_timestamp"]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in requests)
    content = json.dumps(workload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    workload["workload_content_sha256"] = hashlib.sha256(content).hexdigest()
    output.write_text(json.dumps(workload, ensure_ascii=False, indent=2) + "\n")
    return workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--kind", choices=tuple(SOURCE_URLS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--window-start")
    parser.add_argument("--window-seconds", type=float)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-context", type=int, default=192)
    parser.add_argument("--max-generated", type=int, default=32)
    args = parser.parse_args()
    report = convert(args.source, args.kind, args.output, window_start=args.window_start,
                     window_seconds=args.window_seconds, limit=args.limit,
                     time_scale=args.time_scale, seed=args.seed,
                     max_context=args.max_context, max_generated=args.max_generated,
                     include_csv=args.csv)
    print(json.dumps(dict(kind=args.kind, requests=len(report["requests"]),
                          source_sha256=report["source_sha256"],
                          workload_content_sha256=report["workload_content_sha256"])))


if __name__ == "__main__":
    main()
