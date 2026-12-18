#!/bin/bash
set -e
if [[ -n "${AGENT4D_ENV:-}" ]]; then source "$AGENT4D_ENV"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EXTRA_RENDERER=1
P="$AGENT4D_PYTHON"
U=code/experiments/agent4d/universal/volume
export PYTHONPATH="$PWD/code:$PWD/$U:$PWD/$U/.."
