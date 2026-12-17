#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
bash "$here/features.sh" "$1" "$2"
bash "$here/render.sh" "$2"
