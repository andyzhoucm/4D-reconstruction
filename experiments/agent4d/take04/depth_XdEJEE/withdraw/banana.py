from layers import *
d,rows=start('0080');p=read(d/'input_pose.json')
def part(j):
 z=np.load(d/f'part{j}.npz');return tuple(z[x] for x in ['v','f','c'])
whole,rear,tip,stem,mid,blade=map(part,range(3,9))
def move_about(g,a,x,t):
 A=yaw(a);return trans(g,A,x-A@x+np.r_[t,0])
def base(i):
 if i<54:return [whole]
 back=[rear] if i<208 else [stem,trans(mid,p=np.r_[p['middle'][i],0]+[.18,0,0])]
 return [move_about(g,p['spin'][i],np.array([243,255,0]),p['rear'][i]) for g in back]+[trans(tip,p=np.r_[p['tip'][i],0]+[0,.18,0])]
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

import trimesh,manifold3d as ma
from scipy.spatial import cKDTree
def repair(g):
 v,f,c=g
 m=trimesh.Trimesh(v,f,process=False);m.fix_normals()
 assert m.is_volume
 return v,np.asarray(m.faces),c
whole,rear,tip,stem,mid,blade=map(repair,[whole,rear,tip,stem,mid,blade])
def slot(g,cutter):
 v,f,c=g
 obj=ma.Manifold(ma.Mesh(np.ascontiguousarray(v,'f'),np.ascontiguousarray(f,'uint32')))
 cut=obj-cutter
 assert not cut.is_empty() and cut.status()==ma.Error.NoError
 out=cut.to_mesh64();u=np.asarray(out.vert_properties)[:,:3]
 dist,idx=cKDTree(v).query(u)
 color=c[idx].copy();color[dist>2]=[127,203,227]
 return u,np.asarray(out.tri_verts),color
def depth_at(i):
 # Retract through the far side after each push. Re-enter above the next cut.
 def ease(a,b):
  x=np.clip((i-a)/(b-a),0,1);return x*x*(3-2*x)
 return 18+16*(ease(54,71)-ease(176,199)+ease(298,310))
def blade_at(i):
 x,y,a=p['knife'][i]
 return trans(blade,yaw(a+4.899674),[x,y,depth_at(i)])
(d/'geometry').mkdir(exist_ok=True)
def render(i,smoke=False):
 dx,dy,a=delta[i];fruit=[move_about(g,a,pivot,[dx,dy]) for g in base(i)]
 knife=blade_at(i)
 _,_,zk=raster([knife]);k=np.isfinite(zk)
 contour=cv2.convexHull(knife[0][:,:2].astype('f'),clockwise=False)[:,0]
 field=ma.CrossSection([contour]).offset(.45).extrude(5.2).translate((0,0,depth_at(i)-2.6))
 fruit=[slot(q,field) for q in fruit]
 _,_,zb=raster(fruit)
 m=np.isfinite(zb);over=m&k;dz=float(depth_at(i))
 if not smoke:
  np.savez(d/'geometry'/f'{i:04}.npz',**{f'{name}{j}':val for j,q in enumerate(fruit+[knife]) for name,val in zip('vfc',q)})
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
if 'full' in sys.argv:run(d,render,313)
