"""Run with Blender -b -t 1 -P mesh_audit.py -- TRIAL SHARD COUNT."""
from mathutils.bvhtree import BVHTree
from pathlib import Path
from itertools import combinations
import numpy as np,json,sys
root=Path(sys.argv[-3]);shard,count=map(int,sys.argv[-2:])
def tree(v,f):
 return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
def mesh(m,z):
 y,x=np.where(m);w=m.shape[1]+1
 cells=(y*w+x)[:,None]+[0,w,w+1,1]
 ix,inv=np.unique(cells,return_inverse=True);q=inv.reshape(-1,4)
 a=np.pad(m,1);n=len(ix)
 v=np.c_[np.tile(ix%w-.5,2),np.tile(ix//w-.5,2),z]
 f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
 edges=np.vstack([q[~t[m]][:,[j,(j+1)%4]] for j,t in enumerate([a[1:-1,:-2],a[2:,1:-1],a[1:-1,2:],a[:-2,1:-1]])])
 u,b=edges.T
 faces=np.vstack([f,f[:,::-1]+n,np.c_[b,u,u+n],np.c_[b,u+n,b+n]])
 assert np.isfinite(v).all() and (z[n:]>z[:n]).all()
 return tree(v,faces),len(tree(v[:n],f).overlap(tree(v[n:],f)))
def check(i):
 t={};inside=0
 with np.load(root/'maps'/f'{i:04}.npz') as a,np.load(root/'mesh'/f'{i:04}.npz') as pos:
  for j,m in enumerate(a['retained']):
   if not m.any():continue
   t[j],hits=mesh(m,pos[f'z{j}']);inside+=hits
 pairs=[(a,b,len(t[a].overlap(t[b]))) for a,b in combinations(t,2)]
 return dict(frame=i,opposite=inside,pairs=pairs,hits=inside+sum(x[2] for x in pairs),objects=len(t))
n=json.loads((root/'verification.json').read_text())['movie']
out=[check(i) for i in range(shard,n,count)]
(root/f'bvh{shard}.json').write_text(json.dumps(out))
print('complete',len(out),sum(x['hits'] for x in out))
