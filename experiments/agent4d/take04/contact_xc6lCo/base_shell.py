from layers import *
key=sys.argv[1];cards=key=='shuffle03'
if cards:
 d=wf.d=Path(key);rows=wf.rows=read(d/'local.json')['rows'];tool=wf.load(d/'tool.npz')
 for s in ['render','maps']:(d/s).mkdir(exist_ok=True)
else:d,rows=start(key)
def prior(i):return mask(d/(f'card{i:03}.png' if cards else f'mattes/{i:04}.png'))
def shell(m,z,im,back,th):
 # One quadrilateral per supported pixel. Adjacent pixels share corner vertices.
 y,x=np.where(m);w=m.shape[1]+1
 cells=(y*w+x)[:,None]+[0,w,w+1,1]
 ix,inv=np.unique(cells,return_inverse=True);q=inv.reshape(-1,4)
 def corners(a):
  t=np.pad(a*m,((1,1),(1,1)))
  return (t[1:,1:]+t[:-1,1:]+t[1:,:-1]+t[:-1,:-1]).ravel()[ix]
 count=corners(np.ones_like(z,'f'))
 v=np.c_[ix%w-.5,ix//w-.5,corners(z)/count]
 def color(a):return np.stack([corners(b.astype('f'))/count for b in a.transpose(2,0,1)],1)
 f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
 a=np.pad(m,1)
 edges=np.vstack([q[~t[m]][:,[j,(j+1)%4]] for j,t in enumerate([a[1:-1,:-2],a[2:,1:-1],a[1:-1,2:],a[:-2,1:-1]])])
 u,b=edges.T;n=len(v);vb=v+[0,0,th];c=color(im);cb=color(back)*.84
 walls=np.vstack([np.c_[b,u,u+n],np.c_[b,u+n,b+n]])
 return [(v,f,c),(vb,f[:,::-1],cb),(np.vstack([v,vb]),walls,np.vstack([c,cb]))]
def render(i):
 row=rows[i];src=cv2.imread(row['rgb']);h,w=src.shape[:2];y,x=np.indices((h,w));m=prior(i)
 raw=np.isfinite(np.load(row['mask_depth'])) if cards else np.logical_or.reduce([mask(p) for p in row['masks'].values()])
 exc=mask(row['exclude']) if cards else np.zeros_like(m)
 gray=cv2.cvtColor(src,6);votes=np.zeros_like(x);acc=np.zeros_like(src,'f')
 for j in [i-1,i+1]:
  if not 0<=j<len(rows):continue
  other=cv2.imread(rows[j]['rgb']);flow=cv2.calcOpticalFlowFarneback(gray,cv2.cvtColor(other,6),None,.5,3,19,3,5,1.2,0)
  grid=np.dstack([x,y]).astype('f')+flow
  pm=prior(j)
  if cards:pm &= ~mask(rows[j]['exclude'])
  good=cv2.remap(pm.astype('uint8'),grid,None,0)>0
  votes+=good;acc+=cv2.remap(other,grid,None,1)*good[:,:,None]
 tex=src.copy();neighbor=acc/np.maximum(1,votes[:,:,None])
 b,g,r=src.astype('f').transpose(2,0,1)
 near=cv2.dilate(m.astype('uint8'),np.ones((19,19),'uint8'))>0
 if cards:
  support=(y>280)&~((g>r+6)&(g>b+1)&(r<160))
  z0=np.load(row['mask_depth']);ok=np.isfinite(z0)
  blur=lambda t:cv2.GaussianBlur(t.astype('f'),(23,23),5)
  weight=blur(ok);local=blur(np.where(ok,z0.clip(-21,32),0))/np.maximum(weight,.001)
  z=np.where(weight>.015,.66*local+.34*((377-y)*.32).clip(-18,26),((377-y)*.32).clip(-18,26)).clip(-21,32)
 else:
  strap=(r>1.28*g)&(r>1.23*b)&(r>37)
  support=strap|((r>.86*g)&(b>.64*g)&(g>58))
  z=np.load(d/'depth'/(Path(row['rgb']).stem+'.npy'))
  z=((z/np.median(z[m])-1)*640).clip(-68,68)
  blur=lambda t:cv2.GaussianBlur(t.astype('f'),(17,17),3)
  z=blur(z*m)/np.maximum(.001,blur(m))
 add=near&((support&((votes==2)|(raw&(votes>0))))|(exc&(votes==2)))
 if not cards:add|=near&strap&(votes>0)
 if cards:
  rim=cv2.dilate(m.astype("uint8"),np.ones((7,7),"uint8"))>0
  add|=raw&support&rim&~exc&(votes>0)
 keep=m|add
 if not cards:
  # Green backing seen through the loop. Keep red stitching and neutral printed areas.
  green=(g>r*1.32)&(g>b*1.08)&(g>26)
  strong=cv2.erode(green.astype('uint8'),np.ones((3,3),'uint8'))>0
  keep &= ~(green & (cv2.dilate(strong.astype('uint8'),np.ones((5,5),'uint8'))>0))
 patch=keep&exc&(votes>0);tex[patch]=neighbor[patch]
 if cards:
  unknown=keep&exc&~patch
  _,idx=cv2.distanceTransformWithLabels((~(keep&~exc)).astype('uint8'),2,5,labelType=cv2.DIST_LABEL_PIXEL)
  tex[unknown]=src[keep&~exc][idx[unknown]-1]
 back=tex.copy();back[votes>0]=neighbor[votes>0]
 parts=shell(keep,z,tex,back,1.6 if cards else 5.)
 if cards:
  v,f,c=tool;t=row['pose'];parts.append((v@Rotation.from_rotvec([0,0,t[2]/100]).as_matrix().T+[t[0],t[1],-21.1-v[:,2].max()],f,c))
 maps=dict(raw=raw,filtered=m,retained=keep,added=keep&~m,temporal=votes.astype('uint8'),excluded=exc)
 metrics=dict(frame=i,raw_removed=int((raw&~m).sum()),added=int((keep&~m).sum()),texture=int(patch.sum()),boundary_edges=len(parts[2][1])//2)
 views=[]
 for name,angle in zip(['front','A','B'],[(0,0),(26,9),(-28,12)]):
  im,ids,depth=raster(parts,angle);views.append(im)
  maps[name+'_depth']=depth;maps[name+'_ids']=ids
  metrics[name]=np.bincount(ids.ravel(),minlength=5).tolist()
  if name=='front':
   metrics['uncovered']=int((keep&(ids==0)).sum());assert metrics['uncovered']==0
   metrics['bright']=int(((ids==1)&(im.min(2)>224)).sum())
 _,backid,backdepth=raster(parts,(180,0))
 maps['reverse_ids']=backid;maps['reverse_depth']=backdepth
 metrics['back_visible']=int((backid==2).sum())
 metrics['green_removed']=int((m&~keep).sum())
 assert metrics['back_visible']>0
 np.savez_compressed(d/'maps'/f'{i:04}.npz',**maps)
 wf.panel(i,[src,*views],['RGB','Front','Oblique A','Oblique B'],key+' / diagnostic')
 return metrics
run(d,render,len(rows))
