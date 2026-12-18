#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
out=$(realpath -m "$2")
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
envs=${ENVS:-/usr/local/miniconda3/envs}
cache=${AGENT4D_DATA:-/root/agent4d_data}
export HF_HOME="$cache/cache/huggingface"
export SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$cache/checkpoints/sam2/sam2.1_hiera_large.pt}"
export PYTHONPATH="$(realpath ../../..)"
"$envs/agent4d/bin/python" prepare.py "$src" "$out"
TORCH_HOME="$cache/cache/torch" "$envs/sam3d-objects/bin/python" depth.py "$out" >"$out/depth.log" 2>&1 &
pid=$!
"$envs/sam2/bin/python" flow.py "$out" >"$out/flow.log" 2>&1
"$envs/sam2/bin/python" select_masks.py "$out" >"$out/discovery.log" 2>&1
"$envs/sam2/bin/python" track.py "$out/seed.json" >"$out/track.log" 2>&1
wait "$pid"
"$envs/agent4d/bin/python" fuse.py "$out" >"$out/fuse.log" 2>&1
touch "$out/features.ready"
# Discard only intermediate logits created by this run after successful fusion.
if [[ ${DROP_LOGITS:-0} == 1 ]]; then
  find "$out" -maxdepth 1 -type f -name 'group[0-9]*_[0-9]*.npy' -delete
fi
