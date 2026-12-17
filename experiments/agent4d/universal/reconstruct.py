from completion import complete
"""One class-independent, bidirectional reconstruction pass for all sequences."""
from layers import *
from constraints import profile,separate,filtered_centers

def orientable(m):
 # Resolve ambiguous diagonal-only connections without filling real apertures.
 m=m.copy()
 for _ in range(32):
  a,b,c,e=m[:-1,:-1],m[:-1,1:],m[1:,:-1],m[1:,1:]
  y,x=np.where((a==e)&(b==c)&(a!=b))
  if not len(y):return m
  m[y,x+m[y,x].astype(int)]=True
 raise ValueError('ambiguous pixel lattice')

def observed(i):
 return np.stack([mask(p) for p in rows[i]['masks'].values()])
def remap(a,u,interp=1):return cv2.remap(a,u,None,interp,borderMode=cv2.BORDER_CONSTANT)
def estimate(i,src,z):
 raw=observed(i);votes=np.zeros_like(raw,'f')
 accum=np.zeros_like(src,'f');count=np.zeros(z.shape,'f')
 agree=[]
 for j in [i-1,i+1]:
  if j<0 or j>=len(rows):continue
  a,b=np.load(d/'flow'/f'{min(i,j):04}.npy').astype('f')
  if j<i:a,b=b,a
  u=grid+a
  error=np.linalg.norm(a+remap(b,u),axis=2)
  prev=observed(j)
  warped=np.stack([remap(p.astype('uint8'),u,0)>0 for p in prev])
  tex=remap(cv2.imread(rows[j]['rgb']),u)
  residual=np.abs(tex.astype('f')-src).mean(2)
  valid=(error<1.5+.02*np.linalg.norm(a,axis=2))&(residual<36)
  votes+=warped&valid
  good=warped.any(0)&valid
  accum+=tex*good[:,:,None];count+=good
  agree.append(float((raw&warped).sum()/max(1,(raw|warped).sum())))
 # A new pixel needs two reliable adjacent observations, or one adjacent
 # observation plus an enclosed contour and local depth support.
 candidates=[]
 for r,v in zip(raw,votes):
  close=cv2.morphologyEx(r.astype('uint8'),cv2.MORPH_CLOSE,ellipse)>0
  near=cv2.dilate(r.astype('uint8'),ellipse)>0
  smooth=cv2.blur((z*r).astype('f'),(13,13))/np.maximum(.001,cv2.blur(r.astype('f'),(13,13)))
  support=np.abs(z-smooth)<.035*np.maximum(.001,z)
  if not active[len(candidates)]:
   candidates.append(np.zeros_like(r));continue
  candidate=r|((v>=2)&near)|((v>=1)&close&support)
  _,lab,stat,_=cv2.connectedComponentsWithStats(candidate.astype('uint8'))
  accepted=stat[:,4]>=max(4,int(.0004*r.sum()));accepted[0]=False
  candidates.append(orientable(accepted[lab]))
 owned=np.stack(candidates)
 tex=src.copy();ok=count>0;tex[ok]=accum[ok]/count[ok,None]
 return raw,owned,tex,votes,min(agree)

def render(i):
 src=cv2.imread(rows[i]['rgb']);z=np.load(d/'depth'/(Path(rows[i]['rgb']).stem+'.npy'))
 assert np.isfinite(z).all()
 raw,masks,back,votes,agree=estimate(i,src,z)
 inferred=complete(i,rows,raw,masks,src,z,back,roles,orientable)
 kept=masks.any(0);parts=[];owners=[];objects=[];mesh={}
 for j,m in enumerate(masks):
  if not m.any():continue
  depth,th=profile(m,z,centers[i,j],reference)
  group=shell(m,depth,src,back,th)
  objects.append((centers[i,j],j,group))
 shifts,gap=separate(objects,z.shape)
 for _,j,group in objects:
  parts.extend(group);owners.extend([j+1]*3)
  mesh[f'z{j}']=group[2][0][:,2].astype('f')
 np.savez_compressed(d/'mesh'/f'{i:04}.npz',**mesh)
 data=dict(inferred=inferred,raw=raw,retained=masks,confidence=votes.astype('uint8'),owners=np.array([0]+owners,'uint8'))
 imgs=[cv2.imread(rows[i]["rgb"])];views={}
 for name,angle in [('front',(0,0)),('A',(26,9)),('B',(-28,12)),('reverse',(180,0))]:
  im,ids,dep=raster(parts,angle);im[ids==0]=[81,73,65]
  assert np.array_equal(np.isfinite(dep),ids>0)
  if name!='reverse':imgs.append(im)
  data[name+'_ids']=ids;data[name+'_depth']=dep
  views[name]=int((ids>0).sum())
 holes=kept&(data['front_ids']==0)
 data['holes']=holes
 data['occlusion']=masks.sum(0)>1
 np.savez_compressed(d/'maps'/f'{i:04}.npz',**data)
 panels=[a.copy() for a in imgs];y,x=meta[i]["pad"];w,h=meta[i]["size"];s=meta[i]["scale"];endx=x+round(w*s);endy=y+round(h*s)
 for a in panels[:1]:
  a[:y]=0;a[endy:]=0;a[:,:x]=0;a[:,endx:]=0
 assert cv2.imwrite(str(d/"render"/f"{i:04}.jpg"),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]),[1,96])
 return dict(frame=i,inferred=int(inferred.sum()),correction=shifts,corner_gap=gap,visible=views,missing=int(holes.sum()),raw=int(raw.any(0).sum()),retained=int(kept.sum()),temporal_iou=agree,objects=[int(m.sum()) for m in masks])
if __name__=='__main__':
 d,rows=start(sys.argv[1]);grid=np.indices((480,640))[::-1].transpose(1,2,0).astype('f')
 ellipse=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
 # A common sequence reference preserves relative object depth.
 depth_files=sorted((d/'depth').glob('*.npy'))
 assert len(depth_files)==len(rows)
 reference=float(np.median([np.median(np.load(f,mmap_mode='r')[::12,::12]) for f in depth_files]))
 meta=read(d/"input_hashes.json")
 active=read(d/"activity.json")["keep"]
 roles=list(map(read(d/"subject.json")["roles"].get,map(str,range(len(active)))))
 centers=filtered_centers(read(d/'fusion.json')['centers'])
 (d/'mesh').mkdir()
 write(d/'camera.json',dict(reference=reference,centers=centers.tolist(),working_resolution=[640,480],thickness='silhouette distance'))
 run(d,render,len(rows))
