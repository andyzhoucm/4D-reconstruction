set -euo pipefail
source ../../common.sh
name=$(basename "$PWD")
o=work/$name
export VIEW_WORKERS=${VIEW_WORKERS:-3}
run(){ echo $(date -u) "$@"; "$P" -u "$U/$1.py" "${@:2}"; }
tool=$("$P" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tool"])' "$o/audit_route.json")
if [ "$tool" = identity ];then
 test -e candidates
 run joint_scene
 run dwell
 run surface_contact
 run curve_fit
 run atlas "$name.mp4"
else
 run reconcile
fi
run audit_all
test -s "$o/blender.json"
if [ "$tool" != transfer ];then run stability || echo review;fi
run studio "$name.mp4"
test -s "videos/$name.mp4"
run visual_gate videos post
touch reviewed
