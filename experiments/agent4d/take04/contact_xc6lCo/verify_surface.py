from pathlib import Path
import json,sys,numpy as np,cv2
for folder in sys.argv[1:]:
 d=Path(folder);cards=d.name=='shuffle03';n=217 if cards else 151
 def read(k):return json.loads((d/(k+'.json')).read_text())
 seq=read('metrics');a=read('topology');b=read('intervals');c=read('layer_check')
 v=read('verification');assert v['ids_equal'] and v['movie']==v['compare']==n==len(a)==len(b)+1==len(c)
 assert len(seq)==n and all(x['frame']==i and x['uncovered']==0 and x['back_visible']>0 for i,x in enumerate(seq))
 assert all(x['frame']==i and x['triangles']>0 for i,x in enumerate(a))
 assert all(x['frame']==i and not x['unsupported'] and x['thickness']>0 for i,x in enumerate(b))
 bvh=sorted(sum([read('bvh%d'%i) for i in range(4)],[]),key=lambda x:x['frame'])
 assert len(bvh)==n and all(x['frame']==i and not (x['opposite_hits'] or x['gripper_hits']) for i,x in enumerate(bvh))
 summary=dict(scope='closed visible surface layers, not separate hidden objects',frames=n,intervals=n-1,bvh_hits=0,uncovered=0,reverse_depth_checks=n,median_warp_iou=float(np.median([x['iou'] for x in c[1:]])),min_iou=min(x['iou'] for x in c[1:]))
 if cards:
  assert min(x['grip_gap'] for x in b)>0
  summary['grip_separation']=min(x['grip_gap'] for x in b)
  summary['A_voids_not_adjacent_to_gripper']={str(i):[v for v,grip in a[i]['A'] if not grip] for i in [22,51,71,133]}
  assert not any(summary['A_voids_not_adjacent_to_gripper'].values())
 else:
  checks={}
  for i,x,y in [(73,383,351),(73,360,375),(73,268,460),(79,445,432)]:
   z=np.load(d/'maps'/f'{i:04}.npz');visible=bool(z['retained'][y,x]);checks[f'{i}/{x}/{y}']=visible
   assert visible==(i!=79)
  summary['bag_probes']=checks
 (d/'validation.json').write_text(json.dumps(summary,indent=2))
 print(folder,summary)
