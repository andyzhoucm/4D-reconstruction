from mathutils.bvhtree import BVHTree
import numpy as np,sys,json
from pathlib import Path
k=sys.argv[-2];part=int(sys.argv[-1]);d=Path(k)
cards=k=='shuffle03';th=1.6 if cards else 5.
if cards:
 tool=np.load(d/'tool.npz');rows=json.load(open(d/'local.json'))['rows']
def tree(v,f):return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
def check(i):
 with np.load(d/'maps'/f'{i:04}.npz') as a:m=a['retained'];z=a['surface_z']
 y,x=np.where(m);w=m.shape[1]+1
 ix,inv=np.unique((y*w+x)[:,None]+[0,w,w+1,1],return_inverse=True);q=inv.reshape(-1,4)
 def corner(t):
  p=np.pad(t,1)
  return (p[:-1,:-1]+p[:-1,1:]+p[1:,:-1]+p[1:,1:]).ravel()[ix]
 v=np.c_[ix%w-.5,ix//w-.5,corner(z*m)/corner(m.astype('f'))]
 f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
 front=tree(v,f);back=tree(v+[0,0,th],f[:,::-1])
 h=len(front.overlap(back));touch=0;gap=None
 if cards:
  a,b,r=rows[i]['pose'];c,s=np.cos(r/100),np.sin(r/100)
  u=tool['v']@np.array([[c,s,0],[-s,c,0],[0,0,1]])+[a,b,-21.1-tool['v'][:,2].max()]
  grip=tree(u,tool['f']);touch=len(front.overlap(grip))+len(back.overlap(grip))
  gap=float(v[:,2].min()-u[:,2].max())
 return dict(frame=i,opposite_hits=h,gripper_hits=touch,separation=gap)
out=[check(i) for i in range(part,217 if cards else 151,4)]
(d/f'bvh{part}.json').write_text(json.dumps(out))
print(k,part,len(out),sum(x['opposite_hits']+x['gripper_hits'] for x in out))
