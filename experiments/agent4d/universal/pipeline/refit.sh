#!/bin/bash
set -eu
source ../../common.sh
"$P" -u "$U/audit_route.py"
if grep -q '"identity"' work/*/audit_route.json;then
 for step in component_track color_bind anchors collect turn;do "$P" -u "$U/$step.py";done
 timeout 7200 bash ../../sam.sh >logs/sam 2>&1
 "$P" -u "$U/pick_many.py" || echo 'native mesh fallback'
 touch candidates
fi
bash ../../redo.sh
