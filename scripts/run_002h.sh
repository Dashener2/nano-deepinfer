#!/usr/bin/env bash
# Run inside the Ascend container at the root of the checked-out repository.
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
rev=${1:?pass the full host commit SHA}
model=${2:-/workspace/round10_models/Qwen3.5-0.8B}
device=${3:-npu:1}
out=docs/new_job/chunked_prefill/bench-002h
[[ "$rev" =~ ^[a-f0-9]{40}$ && "$device" =~ ^npu:[0-9]+$ ]]
test -r "$model/config.json"
test -f benchmarks/bench_002h.py
# Refuse to overwrite earlier evidence, including failed runs.
mkdir "$out"
exec > >(tee "$out/experiment.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit_code.txt"' EXIT
echo "revision=$rev model=$model device=$device"
python3 -B docs/GPT_suggestions/01_chunked_prefill/check_002g_drain.py
python3 -B -m benchmarks.bench_002h --revision "$rev" --model "$model" --device "$device"
python3 -B -m benchmarks.verify_002h --revision "$rev" --write
python3 -B -m benchmarks.verify_002h --revision "$rev"
