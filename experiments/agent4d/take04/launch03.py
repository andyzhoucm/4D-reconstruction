import workflow as w
import numpy as np,cv2,json,sys
from pathlib import Path
def solve(rows,parts,rel,wh,F):
 X=np.asarray([r['positions'] for r in rows]);j=rel['target'];k=rel['cover'];C=np.array(wh)/2
 v=parts[j][0][::20]
 B=np.array([w.bbox(cv2.resize(cv2.imread(r['target_mask'],0),tuple(wh),interpolation=cv2.INTER_NEAREST)>127) for r in rows])
 def anchor(b):
  p=np.array([0.,0.,3.])
  for _ in range(12):
   q=v+p;u=q[:,:2]/q[:,2:]*F+C
   p[:2]+=(b[:2]-(u.min(0)+u.max(0))/2)*p[2]/F
   p[2]*=np.ptp(u[:,1])/b[3]
  return p
 a=anchor(np.median(B[:26],0));b=anchor(np.median(B[170:],0))
 # First substantial loss of visibility, then sustained reappearance. Keep both resting poses constant.
 start=next(i for i in range(32,80) if B[i,3]<.18*np.median(B[:26,3]))
 end=next(i for i in range(145,180) if np.all(B[i:i+4,3]>.39*np.median(B[170:,3])))
 u=X[:,k,0]/X[:,k,2]
 t=np.clip((u-u[start])/(np.median(u[85:100])-u[start]),0,1)
 t[:start]=0;t[start:end]=np.maximum.accumulate(t[start:end]);t[end:]=1
 # Conservative depth ordering: separate the persistent mesh from both closed cup meshes.
 rot=np.array([r['rotations'] for r in rows])
 bounds=np.array([np.max(abs(q[0]),axis=0) for q in parts])
 radius=np.einsum('tnij,nj->tni',abs(rot),bounds)
 # Calibrate one fixed size from the two freely visible endpoint intervals.
 ref=(a[2]+b[2])/2
 depth=float(((X[:,0,2]+radius[:,0,2]).max()+.01)/(1-bounds[j,2]/ref))
 factor=depth/ref
 back=float((depth+bounds[j,2]*factor+.01)/(X[:,1,2]-radius[:,1,2]).min())
 for n,scale in [(j,factor),(1,back)]:
  v0,f,c=parts[n];parts[n]=(v0*scale,f,c);radius[:,n]*=scale;bounds[n]*=scale
 X[:,1]*=back
 w.write(w.d/'calibration.json',dict(block_scale=factor,second_cup_scale=back,depth=depth))
 
 a*=depth/a[2];b*=depth/b[2]
 X[:,j]=a+(b-a)*t[:,None]
 # During cover, the center must stay inside the projected cup silhouette.
 for i in range(start,end):
  alpha=min(1.,(i-start)/6,(end-i)/5)
  mid=X[i,k,:2]/X[i,k,2]*depth
  mid[1]+=.096*depth/X[i,k,2]
  X[i,j,:2]+=alpha*(mid-X[i,j,:2])
 gaps=np.abs(X[:,0]-X[:,1])-radius[:,0]-radius[:,1]
 w.write(w.d/'separation.json',dict(block_cup_min=float((abs(depth-X[:,:2,2])-bounds[j,2]-radius[:,:2,2]).min()),cup_cup_unresolved=np.where(gaps.max(1)<=0)[0].tolist()))
 assert np.ptp(X[:32,j],axis=0).max()==0 and np.all(np.array([r['rotations'][j] for r in rows])==np.eye(3))
 w.write(w.d/'lock.json',dict(start=start,end_exclusive=end,first=a.tolist(),last=b.tolist(),weight=t.tolist(),height=B[:,3].tolist()))
 return X
w.vis_pose=solve
if sys.argv[1]=='blocks':
 audit=w.read(Path('blocks/audit.json'))
 assert audit['pairs']==1674 and audit['min_separation']>0 and not audit['swept'] and all(n==0 for _,n in audit['BVH'].values())
 X=np.array([e['xyz'] for e in w.read(Path('blocks/solved.json'))['frames']])
 assert X[-1,2,2]<X[-1,3,2]<X[-1,0,2]
 data=w.read(Path('blocks/input.json'))
 for e,p in zip(data['rows'],X):e['positions']=p.tolist()
 w.write(Path('blocks/candidate.json'),data)
w.run(sys.argv[1])
