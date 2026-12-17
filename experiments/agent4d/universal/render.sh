#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -f "$d/features.ready"
base="$d/runtime"
mkdir "$base"
cp ../common01/*.{py,inc,cpp} "$base/"
g++ -O3 -shared -fPIC -std=c++17 "$base/r.cpp" -o "$base/r.so"
export PYTHONPATH="$base:$(realpath ../../..)"
py=${ENVS:-/usr/local/miniconda3/envs}/agent4d/bin/python
"$py" activity.py "$d" >"$d/activity.log"
mkdir "$d/baseline"
cp "$d"/{tracks.json,focus.json,decisions.jsonl} "$d/baseline/"
ln -s "$d/depth" "$d/baseline/depth"
"$py" "$base/workflow.py" "$d/baseline" >"$d/baseline.log" 2>&1 &
pid=$!
"$py" reconstruct.py "$d"
wait "$pid"
"$py" compare.py "$d"
