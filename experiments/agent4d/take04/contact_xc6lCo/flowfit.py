from layers import *
from scipy.ndimage import gaussian_filter1d
d=Path('0080');p=read(d/'input_pose.json');rows=read(d/'tracks.json')
def visible(i):
 im=cv2.imread(rows[i]['rgb'])[160:384,192:384]
 b,g,r=im.astype(float).transpose(2,0,1)
 y,x=np.indices(b.shape);fruit=(r>75)&(g>.67*r)&(r>1.14*b)&(x>21)&(x<165)&(y>64)&(y<198)
 tool=mask(rows[i]['masks']['0'])[160:384,192:384]
 return fruit&~cv2.dilate(tool.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
def fit(i):
 a,b=np.load(d/'flow'/f'{i:04}.npy').astype('f')
 m=visible(i);n=visible(i+1);y,x=np.where(m)
 q=np.c_[x,y].astype('f');t=q+a[y,x];u,v=t.round().astype(int).T
 u=u.clip(0,191);v=v.clip(0,223)
 fb=cv2.remap(b,t[:,None],None,1)[:,0]+a[y,x]
 ok=(np.linalg.norm(fb,axis=1)<1)&n[v,u]
 if ok.sum()<40:return [0]*4
 A,inliers=cv2.estimateAffinePartial2D(q[ok],t[ok],ransacReprojThreshold=1.1)
 if A is None:return [0]*4
 return [*(A@np.array([97,126,1])-[97,126]),np.degrees(np.arctan2(A[1,0],A[0,0])),int(inliers.sum())]
with Pool(7) as pool:m=np.array(pool.map(fit,range(312)))
lk=np.array(read(d/'flow.json')['flow'])
w=np.clip(m[:,3]/500,.1,.83)[:,None];vel=w*m[:,:3]+(1-w)*lk[:,:3]
path=np.vstack([np.zeros(3),np.cumsum(np.clip(vel,-6,6),0)])
a=path-gaussian_filter1d(path,7,axis=0,mode='nearest')
delta=np.clip(a,-5,5)
write(d/'pose.json',dict(raft=m.tolist(),residual=delta.tolist(),events=[54,208],method='FB RAFT, mask boundary exclusion, LK residual fusion'))
print((m[:,3]>40).sum(),np.percentile(abs(delta),95,axis=0))
