import numpy as np,json,cv2,itertools
from pathlib import Path
from multiprocessing import Pool
from scipy.spatial import cKDTree
d=Path('0080')
def frame(i):
 z=np.load(d/'geometry'/f'{i:04}.npz')
 keys=[3] if i<54 else [4,5] if i<208 else [6,7,5]
 return {k:(z[f'v{j}'],z[f'f{j}']) for j,k in enumerate(keys+[8])}
def check(i):
 old=frame(i-1);new=frame(i)
 if i in [54,208]:
  parent=3 if i==54 else 4
  tree=cKDTree(np.load(d/f'part{parent}.npz')['v'])
  for k in ([4,5] if i==54 else [6,7]):
   dist,j=tree.query(np.load(d/f'part{k}.npz')['v']);assert dist.max()<1e-6
   old[k]=(old[parent][0][j],new[k][1])
 out=[]
 for j,k in itertools.combinations(new,2):
  a,b=old[j][0],new[j][0];x,y=old[k][0],new[k][0]
  if k==8:
   # Reject triangles whose swept projection is outside any edge of the tool hull.
   lower=min(x[:,2].min(),y[:,2].min())
   faces=new[j][1];sel=faces[np.maximum(a[:,2],b[:,2])[faces].max(1)>=lower]
   if not len(sel):continue
   hull=cv2.convexHull(np.vstack([x,y])[:,:2].astype('f'))[:,0].astype(float)
   for h,t in zip(hull,np.roll(hull,-1,axis=0)):
    u=t-h;normal=np.array([-u[1],u[0]])
    val=np.maximum(a[:,:2]@normal,b[:,:2]@normal)-h@normal
    sel=sel[val[sel].max(1)>=-.001]
    if not len(sel):break
   if len(sel):out.append([i,j,k,len(sel)])
  else:
   # Convex separating axis test with matching endpoint times, allowing initial seam contact.
   ok=False
   for v in (a,b,x,y):
    h=cv2.convexHull(v[:,:2].astype('f'))[:,0].astype(float)
    e=np.roll(h,-1,axis=0)-h
    for nx,ny in e:
     axis=np.array([-ny,nx,0]);axis/=np.linalg.norm(axis)
     for sign in [1,-1]:
      L=axis*sign
      if (x@L).min()-(a@L).max()>=(-1e-5 if i in [54,208] else 1e-8) and (y@L).min()-(b@L).max()>1e-8:ok=True;break
     if ok:break
    if ok:break
   if not ok:out.append([i,j,k,-1])
 return out
with Pool(7) as pool:q=sum(pool.map(check,range(1,313)),[])
(d/'bounds.json').write_text(json.dumps(q));print(len(q),q[:10])
