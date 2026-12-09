#!/usr/bin/env bash
set -euo pipefail

# Two physical devices become npu:0 (P) and npu:1 (D) inside the processes.
p_device=${NPU_ID_P:-0}
d_device=${NPU_ID_D:-1}
model=${MODEL_DIR:-/data_lib/dzy/models/Qwen3.5-0.8B}
image=${NPU_IMAGE:-flagrt/ascend-operator-runtime:2.0.0-flagtree3.5-routeA-cann9.0-py311-torch2.10-arm64}
repo=$(cd "$(dirname "$0")/.." && pwd)

if [[ -n ${PD_CONTAINER:-} ]]; then
    exec docker exec -e OMP_NUM_THREADS=1 -w "${PD_REPO:-/workspace/deepinfer/mini-deepinfer}" \
        "$PD_CONTAINER" python3 -B -m minideepinfer.verify_pd_multi \
        --model "${PD_MODEL:-/model}" --p-device npu:0 --d-device npu:1 "$@"
fi

mkdir -p "${repo}/outputs"
exec docker run --rm --network none --runtime ascend \
    --device "/dev/davinci${p_device}" --device "/dev/davinci${d_device}" \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=1 \
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
    --mount "type=bind,src=${repo},dst=/work,readonly" \
    --mount "type=bind,src=${repo}/outputs,dst=/outputs" \
    --mount "type=bind,src=${model},dst=/model,readonly" \
    -w /work --entrypoint python3 "$image" -B \
    -m minideepinfer.verify_pd_multi --model /model --p-device npu:0 --d-device npu:1 "$@"
