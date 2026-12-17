from mathutils.bvhtree import BVHTree
import json,numpy as np
from functools import lru_cache
from pathlib import Path
from itertools import combinations
R=Path(__file__).parent
d=json.load(open(R/'solved.json'));X=np.array([p['xyz'] for p in d['frames']])
def load(j):
 z=np.load(R/f'mesh{j}.npz');return z['v'],z['f']
meshes=[load(j) for j in range(X.shape[1])]
lo=np.array([v.min(0) for v,f in meshes]);hi=np.array([v.max(0) for v,f in meshes])
@lru_cache(maxsize=6)
def bvh(i,pos):
 v,f=meshes[i]
 return BVHTree.FromPolygons((v+pos).tolist(),f.tolist(),all_triangles=True,epsilon=0.)
checked={};dist=[];swept=[]
for t,P in enumerate(X):
 for i,j in combinations(range(len(P)),2):
  delta=P[j]-P[i];gap=max(np.max(delta+lo[j]-hi[i]),np.max(-delta+lo[i]-hi[j]))
  dist.append(float(gap))
  if gap<.041:
   key=str((i,j,tuple(delta.tolist())))
   if key not in checked:
    checked[key]=[t,len(bvh(i,(0,0,0)).overlap(bvh(j,tuple(delta))))]
    print(key,checked[key],flush=True)
  if t:
   before=X[t-1,j]-X[t-1,i];dx=delta-before
   lower=lo[i]-hi[j];upper=hi[i]-lo[j]
   a,b=0.,1.
   for l in range(3):
    if abs(dx[l])<1e-8:
     if not lower[l]<before[l]<upper[l]:b=-1.
    else:
     t0,t1=sorted([(v-before[l])/dx[l] for v in [lower[l],upper[l]]]);a=max(a,t0);b=min(b,t1)
   if a<b:swept.append([t-1,t,i,j])
out=dict(pairs=len(dist),min_separation=min(dist),near=len([g for g in dist if g<.041]),BVH=checked,swept=swept)
json.dump(out,open(R/'audit.json','w'),indent=2);print('done',len(checked),swept,flush=True)