from pathlib import Path
import numpy as np,cv2,ctypes as ct,sys,subprocess
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from agent.data import read,write,mask
from agent.geometry import fit,move
from assets import read_cache
from copy import deepcopy
R=Path(__file__).parent;W=R.parent
cv2.setNumThreads(1);fn=ct.CDLL(str(R/'r.so')).render
F=320/np.tan(np.deg2rad(49.1/2))
def proj(v):return v[:,:2]/v[:,2:]*F+np.array(size)/2
exec((R/'draw.inc').read_text())
def colors(v,g):
 _,idx=cKDTree(g[:,:3]).query(v)
 return np.clip(g[idx,11:14][:,::-1]*255,0,255)
def frame_mask(row,n):
 return cv2.resize(cv2.imread(row['masks'][n],0),size,interpolation=cv2.INTER_NEAREST)>127
def bbox(m):
 x,y,w,h=cv2.boundingRect(m.astype('uint8'));return np.array([x+w/2,y+h/2,w,h])
def project(v):return v[:,:2]/v[:,2:]*F+np.array(size)/2
def sample(v):return v[::max(1,len(v)//6500)]
def bounds(v):
 p=project(v);lo,hi=p.min(0),p.max(0)
 return np.r_[.5*(hi+lo),hi-lo]
def points(m):
 c=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
 p=np.concatenate(c).reshape(-1,2);return p[::max(1,len(p)//240)]
def solve(verts,ms,prior,plane=None):
 center=verts[-1].mean(0);vs=[sample(v)-center for v in verts]
 targets=[bbox(m) for m in ms]
 def matrix(x):
  A=Rotation.from_rotvec(x[:3]).as_matrix()
  return A,center+x[3:]-A@center
 def moved(x):
  A,t=matrix(x);return [v@A.T+center+x[3:] for v in vs]
 def err(x):
  ps=moved(x);e=[(bounds(v)-t) for v,t in zip(ps,targets)]
  if plane is not None:
   n,d=plane;e.append([max(0,max((v@n).max() for v in ps)-d+.01)*500])
  return np.hstack(e+[(x-prior)*[15,16,24,6,6,22],x[:3]*7])
 x=least_squares(err,prior,max_nfev=32).x
 for it in range(6):
  assoc=[]
  for m,v,t in zip(ms,vs,moved(x)):
   p=project(t);h=cv2.convexHull(p.astype('f'),returnPoints=False).ravel()
   boundary=points(m);idx=cKDTree(p).query(boundary)[1];assoc.append((v[idx],boundary))
  def align(z):
   A,t=matrix(z)
   return np.hstack([err(z)*3]+[(project(a@A.T+center+z[3:])-b).ravel() for a,b in assoc])
  x=least_squares(align,x,max_nfev=7,loss='soft_l1',f_scale=4).x
 A,t=matrix(x)
 if plane is not None:
  n,d=plane;gap=max((v@(A.T@n)).max() for v in verts)+t@n-d+.002
  if gap>0:t-=n*gap;x[3:]-=n*gap
 return x,A,t
def config(src):
 global size
 if src.is_file():
  rows=read(read(src)['tracks']);cache=read(src)['cache'];k=int(read(src)['anchor']);rows=[r for r in rows if str(r['id']) in cache]
  rec=cache[str(k)];ref=next(r for r in rows if r['id']==k);g=read_cache(rec,ref);mesh=np.load(Path(rec['folder'])/'optimized_meshes.npz')
  parts={};off=0
  for n in read(Path(rec['folder'])/'poses.json'):
   v=mesh[n+'_vertices'];count=len(np.load(rec['assets'][n])['g']);parts[n]=(v.astype(float),mesh[n+'_faces'],colors(v,g[off:off+count]));off+=count
  contacts=read(Path(rec['folder'])/'manifest.json')['contacts']
 else:
  rows=read(src/'tracks.json');k=read(src/'definition.json')['frame'];ref=next(r for r in rows if r['id']==k);parts={};contacts=[]
  for j,n in enumerate(ref['masks']):
   z=np.load(src/f'raw{j}.npz');g=z['g'];v=z['v'];c=colors(v,g);v=move(v,fit(g[:,:3],z['camera']))
   parts[n]=(v,z['f'],c)
 size=(640,round(640*cv2.imread(ref['rgb']).shape[0]/cv2.imread(ref['rgb']).shape[1]))
 return rows,k,parts,contacts
def run(src,out):
 out.mkdir();rows,k,parts,contacts=config(src);names=list(parts);ref=next(r for r in rows if r['id']==k)
 groups=[[c['a'],c['b']] for c in contacts];free=[n for n in names if not any(n in s for s in groups)]
 plane=None
 if groups:
  v=parts[free[0]][0];n=np.linalg.eigh(np.cov(v.T))[1][:,0];n=n*np.sign(n[1]);plane=n,float(min(v@n))
 else:
  for n,(v,f,c) in parts.items():
   u=bbox(frame_mask(ref,n));ctr=v.mean(0);v=v-ctr
   scale=3/F*np.mean(u[2:]/np.ptp(v,axis=0)[:2]);v*=scale
   v+=np.r_[(u[:2]-np.array(size)/2)/F,1]*3
   parts[n]=(v,f,c)
  groups=[[n] for n in names]
 for n,(v,f,c) in parts.items():np.savez(out/(n+'.npz'),v=v,f=f,c=c)
 write(out/'meta.json',dict(rows=rows,k=k,names=names,contacts=contacts,size=size))
 for direction in [1,-1]:
  priors=[np.zeros(6) for _ in groups]
  for row in rows[rows.index(ref)::direction]:
   i=row['id']
   if i==k and direction==-1:continue
   if set(row['masks'])!=set(names):continue
   transforms={n:(np.eye(3),np.zeros(3)) for n in names}
   for j,group in enumerate(groups):
    if i==k and contacts:continue
    if not contacts:
     n=group[0];u=bbox(frame_mask(row,n));v=parts[n][0]
     # Fixed shape under short translations; no per-frame scale changes.
     t=np.r_[(u[:2]-bounds(v)[:2])*3/F,0.]
     A=np.eye(3)
    else:
     priors[j],A,t=solve([parts[n][0] for n in group],[frame_mask(row,n) for n in group],priors[j],plane)
    for n in group:transforms[n]=A,t
   write(out/f'{i}.json',{n:dict(rotation_column=A.tolist(),uniform_scale=1.,translation=t.tolist()) for n,(A,t) in transforms.items()})
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))