#!/usr/bin/env bash
set -euo pipefail

# Physical device on the host; the process inside uses npu:0.
device=${NPU_ID:-10}
model=${MODEL_DIR:-/data_lib/dzy/models/Qwen3.5-0.8B}
image=${NPU_IMAGE:-flagrt/ascend-operator-runtime:2.0.0-flagtree3.5-routeA-cann9.0-py311-torch2.10-arm64}
repo=$(cd "$(dirname "$0")/.." && pwd)

terminal=()
if [[ ${1:-} == chat ]]; then
    shift
    terminal=(-i)
    if [[ -t 0 && -t 1 ]]; then terminal+=(-t); fi
    set -- -m minideepinfer.chat --model /model "$@"
elif (( $# == 0 )); then
    set -- -m minideepinfer.generate --model /model --device npu:0 --dtype float32 \
        --prompt 'What is 1 plus 1? Answer in one short sentence.' \
        --max-new-tokens 32 --cache-capacity 128 --max-batched-tokens 8 --chunked-prefill
fi

mkdir -p "${repo}/outputs"

exec docker run --rm "${terminal[@]}" --network none --runtime ascend \
    --device "/dev/davinci${device}" --device /dev/davinci_manager \
    --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 \
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
    --mount "type=bind,src=${repo},dst=/work,readonly" \
    --mount "type=bind,src=${repo}/outputs,dst=/outputs" \
    --mount "type=bind,src=${model},dst=/model,readonly" \
    -w /work --entrypoint python3 "$image" -B "$@"
