#!/usr/bin/env bash
set -eu
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e OMP_NUM_THREADS=1 \
  -e PD_REV="$(git rev-parse HEAD)" -e PYTHONPATH=/work -w /tmp nano-pd-link python3 -Bu "$@"
