from pathlib import Path
import os,sys,json
root=Path.cwd()
os.chdir('recover' if sys.argv[1]=='shuffle03' else 'bag')
sys.path.insert(0,os.getcwd())
from shells import *
from scipy.ndimage import label
def audit(i):
 data=np.load(d/'maps'/f'{i:04}.npz')
 m=data['retained'];z=data['surface_z']
 if cards:
  row=rows[i];y,x=np.indices(m.shape)
  z0=np.load(row['mask_depth']);ok=np.isfinite(z0)
  blur=lambda t:cv2.GaussianBlur(t.astype('f'),(23,23),5)
  weight=blur(ok);local=blur(np.where(ok,z0.clip(-21,32),0))/np.maximum(weight,.001)
  z=np.where(weight>.015,.66*local+.34*((377-y)*.32).clip(-18,26),((377-y)*.32).clip(-18,26)).clip(-21,32)
  assert np.array_equal(z.astype(np.float32),data["surface_z"])
 th=1.6 if cards else 5.
 parts=shell(m,z,data['front_texture'],data['back_texture'],th)
 v=parts[2][0];n=len(v)//2
 assert np.isfinite(v).all()
 assert np.allclose(v[n:]-v[:n],[0,0,th])
 faces=np.vstack([parts[0][1],parts[1][1]+n,parts[2][1]])
 # For each oriented edge exactly one opposing edge must occur.
 edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]).astype(np.int64)
 fwd=edges[:,0]*(2*n)+edges[:,1];rev=edges[:,1]*(2*n)+edges[:,0]
 forward=np.sort(fwd);backward=np.sort(rev)
 assert np.all(forward==backward) and np.all(np.diff(forward)>0)
 area=np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])
 assert (np.linalg.norm(area,axis=1)>0).all()
 nf=len(parts[0][1]);assert (area[:nf,2]<0).all() and (area[nf:2*nf,2]>0).all()
 result=dict(frame=i,triangles=len(faces),front_min=float(v[:,2].min()),components=int(cv2.connectedComponents(m.astype('uint8'))[0])-1)
 if cards:
  a,b,r=rows[i]['pose']
  u,f,c=tool;grip=(u@Rotation.from_rotvec([0,0,r/100]).as_matrix().T+[a,b,-21.1-u[:,2].max()],f,c)
  result['gap']=float(v[:,2].min()-grip[0][:,2].max())
 for side,angle in [('front',(0,0)),('A',(26,9)),('B',(-28,12)),('reverse',(180,0))]:
  ids=data[side+'_ids']
  _,surface,depth=raster(parts,angle)
  if cards:
   _,gid,gd=raster([grip],angle)
   surface[gd<depth]=4;depth=np.minimum(depth,gd)
  assert np.array_equal(surface,ids) and np.allclose(depth,data[side+'_depth'],atol=.0001)
  if side in ['A','B']:
   # Large enclosed negative regions are often between the two gripper jaws.
   nb,l,st,_=cv2.connectedComponentsWithStats((ids==0).astype('uint8'),connectivity=4)
   holes=[]
   for j in range(1,nb):
    x,y,w,h,ar=st[j]
    if x*y==0 or x+w>=640 or y+h>=480 or ar<5:continue
    border=cv2.dilate((l==j).astype('uint8'),np.ones((3,3),'uint8'))>0
    holes.append([int(ar),int(((ids==4)&border).sum())])
   result[side]=holes
 return result
if __name__=='__main__':
 report=read(d/'verification.json');assert report['movie']==report['compare']==len(rows) and report['ids_equal']
 bvh=sorted(sum([read(d/f'bvh{j}.json') for j in range(4)],[]),key=lambda a:a['frame'])
 assert all(q['frame']==i and q['opposite_hits']==0 and q['gripper_hits']==0 for i,q in enumerate(bvh)) and len(bvh)==len(rows)
 with Pool(6) as pool:metrics=pool.map(audit,range(len(rows)))
 if cards:assert min(x['gap'] for x in metrics)>0
 write(d/'topology.json',metrics)
 print(key,len(metrics),sorted([(v,x['frame']) for x in metrics for side in ['A','B'] for v,g in x[side] if g==0],reverse=True)[:8])
