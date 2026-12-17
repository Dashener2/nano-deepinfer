#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
R=${KV_ROOT:-/home/daizijian/shener/deepinfer/experiment_outputs/nano-kv-quality}
C=$R/cann-9.0.0
export ASCEND_RT_VISIBLE_DEVICES=8 ASCEND_HOME_PATH=$C ASCEND_TOOLKIT_HOME=$C ASCEND_OPP_PATH=$C/opp ASCEND_AICPU_PATH=$C
export PYTHONHOME=$R/python PYTHONPATH=$PWD:$R/deps:$C/python/site-packages:$C/opp/built-in/op_impl/ai_core/tbe
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONNOUSERSITE=1 ASCEND_CACHE_PATH=$R/cache ASCEND_PROCESS_LOG_PATH=$R/log
exec "$R/aarch64-linux-gnu/ld-linux-aarch64.so.1" --library-path "$R/aarch64-linux-gnu:$R/python/lib:$C/lib64:$C/lib64/plugin/opskernel:$C/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common" "$R/python/bin/python3.11" -B "$@"
