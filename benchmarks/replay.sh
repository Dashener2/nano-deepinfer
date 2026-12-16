#!/usr/bin/env bash
set -eu
: "${MODEL:?}" "${COMMIT:?}" "${OUT:?}" "${WORK:?}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
for stage in ${STAGES:-scan extend windows profile}; do
  python3 -uB -m benchmarks.scan "$stage" --model "$MODEL" --commit "$COMMIT" \
    --workloads "$WORK" --out "$OUT" --device "${DEVICE:-npu:0}" >>"$OUT/$stage.log" 2>&1 || {
      printf '%s failed\n' "$stage" >>"$OUT/status.log"
      exit 1
    }
  printf '%s complete\n' "$stage" >>"$OUT/status.log"
done
