#!/usr/bin/env bash
# Agent C only. Use the private image libraries with the host Ascend driver.
set -eu
cd "$(dirname "$0")/.."
R=${PROF_ROOT:-/home/daizijian/experiment_outputs/nano-prof-baseline}
C=$R/cann-9.0.0
export ASCEND_RT_VISIBLE_DEVICES=6 ASCEND_HOME_PATH=$C ASCEND_TOOLKIT_HOME=$C
export ASCEND_OPP_PATH=$C/opp ASCEND_AICPU_PATH=$C OMP_NUM_THREADS=1
export PYTHONHOME=$R/python PYTHONPATH=$PWD:$C/python/site-packages:$C/opp/built-in/op_impl/ai_core/tbe
export PYTHONNOUSERSITE=1 ASCEND_CACHE_PATH=$R/cache ASCEND_PROCESS_LOG_PATH=$R/log
export PROF_DRIVER=$(npu-smi info | grep -m1 'Version:')
exec "$R/aarch64-linux-gnu/ld-linux-aarch64.so.1" --library-path "$R/aarch64-linux-gnu:$R/python/lib:$C/lib64:$C/lib64/plugin/opskernel:$C/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common" "$R/python/bin/python3.11" -B "$@"
