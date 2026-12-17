from mathutils.bvhtree import BVHTree
from pathlib import Path
import numpy as np,json,itertools
d=Path('0080')
def read(key):return json.loads((d/(key+'.json')).read_text())
p=read('input_pose');motion=read('pose');stats=read('metrics')
def pose(i):
 global mesh
 data=np.load(d/'geometry'/f'{i:04}.npz')
 keys=([3] if i<54 else [4,5] if i<208 else [6,7,5])+[8]
 mesh={k:dict(f=data['f%d'%j]) for j,k in enumerate(keys)}
 return {k:data['v%d'%j] for j,k in enumerate(keys)}
hits=[];tests=0;possible=[]
for i in range(313):
 s=pose(i);trees={}
 def tree(k):
  if k not in trees:trees[k]=BVHTree.FromPolygons(s[k].tolist(),mesh[k]['f'].tolist(),all_triangles=True)
  return trees[k]
 for j,k in itertools.combinations(sorted(s),2):
  a,b=s[j],s[k]
  if i and j in prev and k in prev:
   x,y=np.vstack([a,prev[j]]),np.vstack([b,prev[k]])
   if np.maximum(x.min(0)-y.max(0),y.min(0)-x.max(0)).max()<=0:possible.append([i,j,k])
  if np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)).max()>0:continue
  tests+=1;h=tree(j).overlap(tree(k))
  if h:hits.append([i,j,k,len(h)])
 prev=s
r=dict(tests=tests,hits=hits,swept_bounds_unresolved=possible)
(d/'collision.json').write_text(json.dumps(r))
print(tests,len(hits),len(possible))
