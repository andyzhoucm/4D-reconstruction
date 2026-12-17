from workflow import *
import workflow as wf
from scipy.spatial import cKDTree
D=Path('cups06')
def shell(part):
 v,f,c=part;tree=cKDTree(v);N=192;A=np.arange(N)*2*np.pi/N
 # closed base and lip, open mouth. Preserve the old cup's measured texture.
 layers=[(-.236,.0001),(-.236,.142)]+[(y,.142+.052*(y+.236)/.472) for y in np.linspace(-.234,.236,108)]+[(.236,.189),(-.229,.137),(-.229,.0001)]
 V=np.concatenate([np.c_[r*np.cos(A),np.full(N,y),r*np.sin(A)] for y,r in layers])
 C=c[tree.query(V)[1]];C[-N*3:]=[188,191,192]
 tris=[]
 for j in range(len(layers)-1):
  for i in range(N):
   a=j*N+i;b=j*N+(i+1)%N
   tris.extend([[a,b,a+N],[b,b+N,a+N]])
 for i in range(1,N-1):
  k=len(V)-N;tris.extend([[0,i+1,i],[k,k+i,k+i+1]])
 return V.astype('f'),np.array(tris,'i'),C
def solve(rows,parts,rel,wh,F):
 X=np.array([r['positions'] for r in rows]);orig=X.copy()
 parts[0]=shell(parts[0])
 v,f,c=parts[2];v=v/np.ptp(v,0)*[.247,.214,.102];parts[2]=(v.astype('f'),f,c)
 # Second camera-ray scale preserves every projection and resolves the crossing.
 v,f,c=parts[1];parts[1]=(v*1.28,f,c);X[:,1]*=1.28
 B=np.array([bbox(cv2.resize(cv2.imread(r['target_mask'],0),tuple(wh),interpolation=cv2.INTER_NEAREST)>127) for r in rows])
 def point(b,z):return np.r_[(b[:2]-np.array(wh)/2)*z/F,z]
 a=point(np.median(B[:25],0),3.108);b=point(np.median(B[170:],0),3.389)
 start=next(i for i in range(32,80) if B[i,3]<.18*np.median(B[:26,3]))
 end=next(i for i in range(145,180) if np.all(B[i:i+4,3]>.39*np.median(B[170:,3])))
 X[:start,2]=a;X[end:,2]=b
 for i in range(start,end):
  t=min(1,(i-start)/6);u=min(1,(end-i)/6)
  q=X[i,0].copy();q[1]=q[1]+.121
  X[i,2]=q*t*u+a*(1-t)+b*(1-u)
 # Enforce clearance on approach, descent and lift without moving the observed cube.
 for i in range(len(X)):
  p,c=X[i,0],X[i,2];dist=np.linalg.norm((p-c)[[0,2]])
  if dist>.35:continue
  if i<26 or i>166:
   if p[1]+.236>=c[1]-.116:
    p[0]=min(p[0],c[0]-.339)
   elif i<17 or i>172:
    p[0]=min(p[0],c[0]-.339+max(0,c[1]-.352-p[1]))
   if 21<=i<26:
    p[[0,2]]+=(c-p)[[0,2]]*(i-20)/6
   if 166<i<=170:
    p[[0,2]]+=(c-p)[[0,2]]*(171-i)/5
  else:
   delta=(p-c)[[0,2]]
   p[[0,2]]=c[[0,2]]+delta*min(1,.009/max(1e-9,dist))
   if 37<=i<=156:p[1]=max(p[1],c[1]-.121)
 X[166:177,0,0]=np.linspace(X[166,0,0],X[176,0,0],11)
 # Conservative interval certificate: vertical gap, outside wall, or wholly inside the cavity.
 # The cube lies inside a vertical cylinder enclosing all four corners.
 R=np.hypot(.12351,.05101);gaps=[]
 for i in range(len(X)-1):
  for t in np.arange(20)/20:
   y=X[i]*(1-t)+X[i+1]*t;d=y[2]-y[0];D2=np.linalg.norm(d[[0,2]])
   dy=d[1]-.10701
   inside=min(dy+.229,.136+.052*np.clip((dy+.229)/.465,0,1)-D2-R)
   gap=max(dy-.236,D2-.194-R,inside)
   speed=np.linalg.norm(np.diff(X[i:i+2,2]-X[i:i+2,0],axis=0))/20
   gaps.append([i,float(gap-1.2*speed)])
 _,_,_=parts[1]
 rad=np.linalg.norm(np.max(np.abs(parts[1][0]),axis=0)[[0,2]])
 back=np.min(X[:,1,2]-rad-np.maximum(X[:,0,2]+.194,X[:,2,2]+.059))
 write(D/'clearance.json',dict(minimum=min(x[1] for x in gaps),other_cup=float(back),unresolved=sorted(set(x[0] for x in gaps if x[1]<=0))))
 write(D/'lock.json',dict(start=start,end=end,first=a.tolist(),last=b.tolist(),height=B[:,3].tolist()))
 for k,(v,f,c) in enumerate(parts):np.savez(D/f'geometry{k}.npz',v=v,f=f,c=c)
 assert back>0 and min(x[1] for x in gaps)>0
 return X
wf.vis_pose=solve
wf.run(D)
