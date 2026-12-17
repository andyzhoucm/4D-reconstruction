from layers import *
d,rows=start('0080');p=read(d/'input_pose.json')
def part(j):
 z=np.load(d/f'part{j}.npz');return tuple(z[x] for x in ['v','f','c'])
whole,rear,tip,stem,mid,blade=map(part,range(3,9))
def move_about(g,a,x,t):
 A=yaw(a);return trans(g,A,x-A@x+np.r_[t,0])
def base(i):
 if i<54:return [whole]
 back=[rear] if i<208 else [stem,trans(mid,p=[*p['middle'][i],0])]
 return [move_about(g,p['spin'][i],np.array([243,255,0]),p['rear'][i]) for g in back]+[trans(tip,p=[*p['tip'][i],0])]
pivot=np.array([289.,286.,0])
def frame(i):
 im=cv2.imread(rows[i]['rgb'])
 vis=(raster(base(i))[1]>0)&~cv2.dilate(mask(rows[i]['masks']['0']).astype('uint8'),np.ones((5,5),'uint8')).astype(bool)
 return cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),vis
def flow(i):
 a,m=frame(i);b,n=frame(i+1)
 pts=cv2.goodFeaturesToTrack(a,150,.002,3,mask=m.astype('uint8'))
 if pts is None:return [0]*4
 def lk(a,b,x):return cv2.calcOpticalFlowPyrLK(a,b,x,None,winSize=(11,11),maxLevel=2)
 q,s,_=lk(a,b,pts);r,t,_=lk(b,a,q)
 x,y=q[:,0].round().astype(int).T
 ok=(s*t).ravel().astype(bool)&(np.linalg.norm((r-pts)[:,0],axis=1)<.8)&n[y.clip(0,479),x.clip(0,639)]
 if ok.sum()<5:return [0]*4
 A,inl=cv2.estimateAffinePartial2D(pts[ok],q[ok],ransacReprojThreshold=1.4)
 if A is None or inl.sum()<5:return [0]*4
 return [*(A@np.r_[pivot[:2],1]-pivot[:2]),np.degrees(np.arctan2(A[1,0],A[0,0])),int(inl.sum())]
with Pool(7) as pool:vel=np.array(pool.map(flow,range(312)))
path=np.vstack([np.zeros(3),np.cumsum(np.clip(vel[:,:3],-5,5),0)])
delta=path-gaussian_filter1d(path,6,axis=0,mode='nearest')
delta=np.clip(delta,[-4,-4,-4],[4,4,4])
write(d/'pose.json',dict(flow=vel.tolist(),residual=delta.tolist(),events=[54,208],method='FB LK high frequency residual over cached poses'))
def render(i,smoke=False):
 dx,dy,a=delta[i];fruit=[move_about(g,a,pivot,[dx,dy]) for g in base(i)]
 x,y,angle=p['knife'][i]
 knife=trans(blade,yaw(angle+4.899674),[x,y,0])
 # Estimate insertion from the lower edge within the fruit silhouette.
 _,_,zb=raster(fruit);_,_,zk=raster([knife])
 m=np.isfinite(zb);k=np.isfinite(zk);over=m&k
 penetration=np.max(cv2.distanceTransform(m.astype('uint8'),2,5)*k)
 dz=18*np.clip(penetration/10,0,1)
 knife=trans(knife,p=[0,0,dz]);zk+=dz
 g=fruit+[knife];im,ids,z=raster(g)
 hidden=over&(zk>zb);holes=(m|k)&(ids==0)
 assert not holes.any() and not ((ids==len(g))&hidden).any() and np.allclose(z,np.minimum(zb,zk),atol=1e-4)
 out=d/('smoke' if smoke else 'maps')/f'{i:04}'
 np.savez_compressed(str(out),depth=z,banana=m,knife=k,banana_z=zb,knife_z=zk,hidden=hidden,holes=holes,ids=ids)
 diag=im.copy();diag[hidden]=[80,200,60];diag[holes]=[0,0,255]
 cv2.imwrite(str(out)+'.png',diag)
 if not smoke:
  views=[draw(g,(u,12),(640,480),center=[377,258,0],scale=1.34,aa=2)[0] for u in [28,-28]]
  wf.panel(i,[cv2.imread(rows[i]['rgb']),im,*views],['RGB','Depth composite','Oblique A','Oblique B'],'0080 / diagnostic')
 return dict(frame=i,overlap=int(over.sum()),hidden=int(hidden.sum()),knife_visible=int((ids==len(g)).sum()),holes=int(holes.sum()),insertion=float(dz),pieces=len(fruit))
(d/'smoke').mkdir(exist_ok=True)
test=[render(i,True) for i in [0,25,53,54,65,75,207,208,224,232]]
write(d/'smoke.json',test);print(test,flush=True)
assert test[3]['hidden']>0 and test[7]['hidden']>0
if __name__=='__main__' and 'full' in sys.argv:run(d,render,313)
