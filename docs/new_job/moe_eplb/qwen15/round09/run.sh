#!/bin/bash
exec docker exec -w /workspace/deepinfer/nano-final-integration -e OMP_NUM_THREADS=4 -e GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration -e GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration flagos-op-ascend-daizijian /tmp/tf5121-venv/bin/python -B "$@"
