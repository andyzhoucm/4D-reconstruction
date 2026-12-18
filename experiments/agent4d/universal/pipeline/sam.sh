#!/bin/bash
set -e
exec 8>../../sam.lock
flock 8
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 13400 ]; do sleep 6; done
if [[ -n "${AGENT4D_ENV:-}" ]]; then source "$AGENT4D_ENV"; fi
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
U=code/experiments/agent4d/universal/volume
echo running >INFERENCE
trap 'echo failed > INFERENCE' ERR
"$SAM3D_PYTHON" -u "$PWD/$U/generate.py" "$PWD/inference.json"
echo complete >INFERENCE
export PYTHONPATH="$PWD/code"
"$SAM3D_PYTHON" "$U/reduce.py"
