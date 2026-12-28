#!/usr/bin/env bash
# Use a private, disposable working copy of the package.
set -euo pipefail
: "${IMAGE:?supply a local vLLM image}" "${WEIGHTS:?supply a local model directory}" "${GPU:?select one idle device}"
cd "$(dirname "$0")/.."
dest=$1
shift
arm=${dest%%-*}
[[ $arm == native || $arm == candidate ]]
[[ $dest =~ ^[a-z0-9-]+$ && $GPU =~ ^[0-9]+$ ]]
[[ -d $WEIGHTS && -f $WEIGHTS/config.json ]]
site=/usr/local/lib/python3.14/dist-packages
extra=()
if [[ $arm == candidate ]]; then
    for f in layers/fused_moe/router/gate_linear.py kernels/linear/cute_dsl/ll_bf16.py warmup/kernel_warmup.py; do
        file=vllm/model_executor/$f
        test -f "overlay/$file"
        extra+=(-v "$PWD/overlay/$file:$site/$file:ro")
    done
fi
if [[ $dest == *-trace-* ]]; then
    : "${NSYS_DIR:?supply the Nsight Systems installation root}"
    extra+=(-v "$NSYS_DIR:/opt/nsys:ro" -e NSYS=/opt/nsys/target-linux-x64/nsys)
fi
audit=${AUDIT:-off}
path=/study/scripts
if [[ $audit != off ]]; then
    plugin=plugins/observe-1.0.dist-info
    mkdir -p "$plugin"
    printf 'Metadata-Version: 2.1\nName: observe\nVersion: 1.0\n' >"$plugin/METADATA"
    printf '[vllm.general_plugins]\nobserve = observe:register\n' >"$plugin/entry_points.txt"
    path=/study/plugins:$path
fi
uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
pids=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)
[[ -z $pids ]] || { echo 'Device busy' >&2; exit 1; }
mkdir "$dest"
cache=/study/cache-$arm-$audit
docker run --rm --pull=never --network none --gpus "device=$uuid" --user "$(id -u):$(id -g)" \
 --cap-drop=ALL --shm-size=512m -v "$PWD:/study" -w /study -v "$WEIGHTS:/model:ro" \
 -e USER=bench -e HOME=/study -e MODEL=/model -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 -e CUDA_VISIBLE_DEVICES=0 \
 -e PYTHONPATH="$path" -e AUDIT="$audit" -e OUT="$dest" -e VLLM_BATCH_INVARIANT=0 \
 -e VLLM_CACHE_ROOT="$cache" -e TORCHINDUCTOR_CACHE_DIR="$cache/inductor" "${extra[@]}" \
 --entrypoint python3 "$IMAGE" -u "$@" >"$dest/log" 2>&1
