#!/usr/bin/env bash
# Run on the host, from the original repository. No changes in check mode.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
source_container=flagos-op-ascend-daizijian
model=${MODEL_DIR:-/data_lib/dzy/models/Qwen3.5-0.8B}
base=b7b2d6dff020d4c370d660ca05d170ccd19f67cf
root=$(git rev-parse --show-toplevel)
cd "$root"
parent=$(dirname "$root")
image=$(docker inspect -f '{{.Image}}' "$source_container")
if [[ ${1:-check} == check ]]; then
    echo "repo=$root image=$image model=$model"
    git worktree list
    docker inspect -f 'shm={{.HostConfig.ShmSize}} mounts={{range .Mounts}}{{.Destination}} {{end}}' "$source_container"
    docker exec "$source_container" readlink -f /model || echo 'Check /model inside A'
    [[ -r "$model/config.json" ]] || echo 'Set MODEL_DIR to the host model directory'
    ls -l /dev/davinci*
    npu-smi info -m || echo 'Check mapping with the host administrator'
    npu-smi info
    df -h "$parent"
    exit 0
fi
[[ $# == 3 && $1 == create ]] || die 'Usage: setup.sh check | setup.sh create B|C|D DEVICE_NODE_NUMBER'
case "$2" in
    B) name=nano-prof-infra; branch=feat/prof-001 ;;
    C) name=nano-prof-baseline; branch=feat/prof-002 ;;
    D) name=nano-kv-quality; branch=feat/bench-004 ;;
    *) die 'Choose B, C or D' ;;
esac
id=$3
[[ $id =~ ^([2-9]|[1-9][0-9]+)$ ]] || die 'Invalid node or reserved for A'
node=/dev/davinci$id
tree=$parent/$name
out=$parent/experiment_outputs/$name
[[ -c $node && -r "$model/config.json" && $model == /* ]] || die 'Check device and absolute host MODEL_DIR'
git cat-file -e "$base^{commit}"
docker image inspect "$image" >/dev/null
names=$(docker ps -a --format '{{.Names}}')
if grep -Fxq "$name" <<<"$names"; then die 'Container already exists. Inspect it first.'; fi
for other in nano-prof-infra nano-prof-baseline nano-kv-quality; do
    if grep -Fxq "$other" <<<"$names"; then
        nodes=$(docker inspect -f '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$other")
        if grep -Fxq "$node" <<<"$nodes"; then die "$node assigned to $other"; fi
    fi
done
if [[ -e $tree ]]; then
    [[ -f "$tree/.git" && $(git -C "$tree" branch --show-current) == "$branch" &&
       $(git -C "$tree" rev-parse HEAD) == "$base" && -z $(git -C "$tree" status --porcelain) ]] ||
       die 'Existing worktree differs. Inspect it first.'
else
    git worktree add -b "$branch" "$tree" "$base"
fi
mkdir -p "$out"
docker run -d --name "$name" --runtime ascend --network none --shm-size 1g \
    --device "$node" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
    --mount "type=bind,src=$model,dst=/model,readonly" \
    --mount "type=bind,src=$tree,dst=/work,readonly" \
    --mount "type=bind,src=$out,dst=/outputs" \
    -w /work --entrypoint sleep "$image" infinity
docker exec "$name" python3 -B -c '
import glob, torch, torch_npu, minideepinfer
print(minideepinfer.__file__, glob.glob("/dev/davinci[0-9]*"), torch.npu.device_count())
assert minideepinfer.__file__.startswith("/work/")
assert glob.glob("/dev/davinci[0-9]*") == ["'"$node"'"]
assert torch.npu.device_count() == 1
assert torch.ones(1, device="npu:0").item() == 1
'
echo "Verify the host PID and NPU during the following generation before starting another agent."
docker exec "$name" python3 -B -m minideepinfer.generate --model /model --device npu:0 --dtype float32 \
    --prompt 'What is 1 plus 1?' --max-new-tokens 4 --cache-capacity 128 --max-batched-tokens 8 --chunked-prefill
