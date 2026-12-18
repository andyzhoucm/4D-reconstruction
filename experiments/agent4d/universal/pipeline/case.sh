#!/bin/bash
set -eu
source ../../common.sh
export VIEW_WORKERS=${VIEW_WORKERS:-4}
name=$(basename "$PWD")
o=work/$name
run(){ echo $(date -u) "$@"; "$P" -u "$U/$1.py" "${@:2}"; }
case "$1" in
 generate)
 run route_tracks "$name" || "$P" -u "$U/expanded.py" "$name"
 run anchors
 run collect
 run turn
 bash ../../sam.sh >logs/sam 2>&1
 ;;
 fit)
 run pick_many || echo 'use original SAM mesh bank'
 run fit_bank
 run sequence_scene
 run atlas "$name.mp4"
 ;;
 render)
 run audit_all
 test -s "$o/blender.json"
 run stability || echo 'see physics report'
 run studio "$name.mp4"
 test -s "videos/$name.mp4"
 ;;
 review)
 run visual_gate videos current
 ;;
esac
