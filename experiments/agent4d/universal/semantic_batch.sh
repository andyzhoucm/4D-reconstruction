#!/usr/bin/env bash
set -eu
root=$(realpath "$1");shift
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${ENVS:-/usr/local/miniconda3/envs}/agent4d/bin/python
B=${BLENDER_BIN:-/root/agent4d_data/blender/blender-4.5.18-linux-x64/blender}
process(){
 old=$(realpath "$1");p="$root/$(basename "$old")";mkdir "$p"
 d="$p/trial";mkdir "$d"
 trap 'echo rejected >"$d/STATUS"; echo failed' ERR
 echo diagnostic >"$d/STATUS"
 cp "$old"/source.json "$p/"
 cp -al "$old/rgb" "$old/reference" "$p/"
 cp "$old"/trial/{tracks.json,decisions.jsonl,focus.json,fusion.json,input_hashes.json,features.ready} "$d/"
 for f in flow depth frames runtime baseline;do ln -s "$old/trial/$f" "$d/$f";done
 if test -s "$root/intent/$(basename "$old").json";then cp "$root/intent/$(basename "$old").json" "$d/targets.json";elif test -s "$root/intent/$(basename "$old").txt";then cp "$root/intent/$(basename "$old").txt" "$d/intent.txt";elif test -s "$old/trial/subject.json";then cp "$old/trial/subject.json" "$d/";fi
 export PYTHONPATH="$d/runtime:$(realpath ../../..)"
 "$py" subject.py "$d"
 "$py" reconstruct.py "$d"
 "$py" compare.py "$d"
 "$py" evaluate.py "$d" "$p/reference"
 "$py" collision_screen.py "$d"
 ids=()
 for j in 0 1 2 3; do "$B" -b -t 1 --python-exit-code 1 -P mesh_audit.py -- "$d" "$j" 4 >"$d/bvh$j.log" 2>&1 & ids+=($!);done
 for pid in "${ids[@]}";do wait "$pid";done
 "$py" - "$d" <<'END'
import json,sys
from pathlib import Path
d=Path(sys.argv[1]);load=lambda s:json.loads((d/(s+'.json')).read_text())
b=sum([load('bvh'+str(i)) for i in range(4)],[])
m=load('memory_eval')['summary']
assert sorted(r['frame'] for r in b)==list(range(m['frames']))
if m['empty'] or m['holes'] or any(r['hits'] for r in b) or load('screen')['summary']['penetrating_frames']:(d/'STATUS').write_text('rejected')
END
 echo complete
}
echo running >"$root/STATE"
for old in "$@";do
 k=$(basename "$old")
 (set -eE;process "$old") >"$root/$k.log" 2>&1 &
 wait $! || echo "$k failed" >>"$root/errors"
 (cd "$root/$k";find . -type f ! -name SHA256SUMS -print0|sort -z|xargs -0 sha256sum >SHA256SUMS;sha256sum -c --quiet SHA256SUMS) || echo "$k checksum failed" >>"$root/errors"
done
if test -f "$root/errors";then echo incomplete;else echo complete;fi >"$root/STATE"
