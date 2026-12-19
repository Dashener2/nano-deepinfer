#!/bin/bash
set -eu
commit=$(git -C "$(dirname "$0")" rev-parse HEAD)
exec docker exec -w /workspace/deepinfer/nano-final-integration -e OMP_NUM_THREADS=4 \
  -e EP_COMMIT="$commit" \
  -e GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
  -e GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
  flagos-op-ascend-daizijian /tmp/tf5121-venv/bin/python -B "$@"
