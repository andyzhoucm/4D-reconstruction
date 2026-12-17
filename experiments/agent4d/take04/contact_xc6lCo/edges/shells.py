from layers import *
key=sys.argv[1];cards=key=='shuffle03'
if cards:
 d=wf.d=Path(key);rows=wf.rows=read(d/'local.json')['rows'];tool=wf.load(d/'tool.npz')
 for s in ['render','maps']:(d/s).mkdir(exist_ok=True)
else:d,rows=start(key)
box=read(d/'flow/box.json')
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
  other=cv2.imread(rows[j]['rgb'])
  x0,y0,x1,y1=box
  a,bflow=np.load(d/'flow'/f'{min(i,j):04}.npy').astype('f')
  if j<i:a,bflow=bflow,a
  grid=np.dstack([x,y]).astype('f')
  sub=grid[y0:y1,x0:x1];sub+=a
  rev=cv2.remap(bflow,sub-np.array([x0,y0],'f'),None,1,borderMode=cv2.BORDER_CONSTANT,borderValue=(200,200))
  reliable=np.zeros_like(m);reliable[y0:y1,x0:x1]=np.linalg.norm(a+rev,axis=2)<1.25
  pm=prior(j)
  if cards:pm &= ~mask(rows[j]['exclude'])
  good=(cv2.remap(pm.astype("uint8"),grid,None,0)>0)&reliable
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
 # Recover contour support without bridging the two handles.
 if cards:
  strong=(r>g*.96)&(g>b*1.08)&(r>94)&(y>273)&(y<415)
  keep|=near&strong&~exc&((votes>0)|raw)
  keep|=near&exc&(votes==2)&(y>290)
 else:
  keep|=near&((strap&(votes>0))|((votes==2)&support&~green))
  interior=(y>210)&(y<450)&(x>146)&(x<550)&(votes>0)&near
  keep|=interior&(r>90)&(r>1.15*g)&(r>1.18*b)
 # Grow along actual source appearance beyond the previous mask's dilation radius.
 def connected(seed,support):
  count,lab,stats,_=cv2.connectedComponentsWithStats(support.astype('uint8'))
  overlap=np.bincount(lab[seed],minlength=count)
  return (lab!=0)&(overlap[lab]>=12)
 def close(mask,n):
  return cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))>0
 if cards:
  stock=(r>g*.965)&(g>b*1.17)&(r>83)&(y>198)&(y<414)&(x>86)&(x<609)
  sheet=connected(keep,close(stock,9))
  # Only close narrow suit and print notches within independently observed cardstock.
  paper=close(sheet,19)&~((g>1.16*r)&(g>1.06*b))&~((b>r*1.3)&(b>g*1.1))
  keep|=paper
  # Remove backing and projected gripper texels even inside a protected contour.
  table=(g>r*1.13)&(g>b*1.03)&(r<160)
  jaw=(b>1.24*r)&(b>g*1.04)
  # Remove chroma only connected to a larger background region. Card suit marks also appear green.
  _,labels,stats,_=cv2.connectedComponentsWithStats(table.astype("uint8"))
  table=table&(stats[labels,4]>420)
  invalid=table|jaw
  valid=keep&~invalid
  nb,ng,nr=neighbor.transpose(2,0,1)
  adjacent=(votes>0)&(nr>=ng*.97)&(nr>nb*1.13)
  bridge=close(valid,23)
  # Preserve the true negative space between stacks and under a raised card.
  obscured=jaw|(exc&~table)
  keep=valid|(keep&obscured&(bridge|adjacent))
  fringe=(cv2.erode(keep.astype("uint8"),np.ones((9,9),"uint8"))==0)
  keep&=~(fringe&(r<g)&(g-b<26)&(r<150)&(x>489)&(y>350)&~exc)
  exc=(exc|jaw)&~stock
  votes[exc&~adjacent]=0
  # Trim thin isolated specular spurs only when they have no temporal support.
  core=cv2.morphologyEx(keep.astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),'uint8'))>0
  keep&=core|stock|(votes>0)|bridge&obscured
  keep|=close(keep,5)&~invalid&((r>g*.93)|(votes==2))
 else:
  body=(y>184)&(x>114)&(x<584)
  white=(g>62)&(b>g*.59)&(b<g*1.27)&(r>g*.82)&(r<g*1.33)
  tan=(r>g*.92)&(b<g*.85)&(g>49)&(r>64)&(y>230)
  label=(b>g*.93)&(b>r*1.06)&(b>55)&(r>g*.56)&(x>205)&(x<481)&(y>232)
  band=(r>1.16*g)&(r>1.12*b)&(r-g>7)&(r>24)&(y>130)&(x>138)&(x<570)
  cloth=connected(keep,close(((white|tan|label)&body)|band,5))
  keep|=cloth
  # Avoid retaining dark table and backing at the aperture.
  table=(g>1.42*r)&(g>b*1.035)&(r<65)&~label
  keep&=~table
  keep|=connected(keep,close(band,9))&band
  keep=close(keep,3)
  # Extend depth into newly recovered fabric by normalized diffusion.
  z0=np.load(d/'depth'/(Path(row['rgb']).stem+'.npy'))
  unfiltered=((z0/np.median(z0[m])-1)*640).clip(-68,68)
  z=blur(unfiltered*keep)/np.maximum(.001,blur(keep))
 if cards:
  # Source-traced near corners and reflective edge, visible on either side of the jaw.
  controls={
   105:[[371,317],[477,300],[462,325],[358,343]],
   106:[[390,345],[467,337],[495,361],[410,357]],
   126:[[355,351],[405,347],[421,390],[381,379]],
   127:[[352,354],[407,347],[421,391],[378,378]],
   128:[[352,354],[408,347],[421,391],[378,378]],
   129:[[354,354],[405,348],[422,391],[379,379]],
   205:[[242,368],[267,387],[276,409],[241,399]],
   206:[[244,367],[272,389],[278,411],[243,400]],
   207:[[244,367],[272,389],[279,411],[243,400]],
   208:[[247,364],[284,381],[287,396],[242,398]]}
  if i in controls:
   q=cv2.fillConvexPoly(np.zeros_like(m,'uint8'),np.array(controls[i],'i'),1)>0
   # Extend known card plane behind the gripper, never bake blue jaw pixels into its texture.
   keep|=q&(~table|jaw)
   exc|=keep&jaw
   keep&=~(jaw&~q&~stock&~bridge)
   votes[jaw&~adjacent]=0
 # Resolve diagonal-only contacts that otherwise create four faces on one edge.
 def diagonal(a):
  return (a[:-1,:-1]==a[1:,1:])&(a[1:,:-1]==a[:-1,1:])&(a[:-1,:-1]!=a[1:,:-1])
 count=int(diagonal(keep).sum())
 for _ in range(32):
  yy,xx=np.where(diagonal(keep))
  if not len(xx):break
  idx=np.where(keep[yy,xx],1,0)
  keep[yy,xx+idx]=True
 assert not diagonal(keep).any()
 # Discard isolated specks. Keep the two card piles separate.
 _,cc,stat,_=cv2.connectedComponentsWithStats(keep.astype('uint8'))
 areas=stat[:,4].copy();areas[0]=0
 stable=areas>=96 if cards else np.arange(len(areas))==areas.argmax()
 specks=keep&~stable[cc];keep=keep&stable[cc]
 assert not diagonal(keep).any()
 patch=keep&exc&(votes>0);tex[patch]=neighbor[patch]
 if cards:
  unknown=keep&exc&~patch
  _,idx=cv2.distanceTransformWithLabels((~(keep&~exc)).astype('uint8'),2,5,labelType=cv2.DIST_LABEL_PIXEL)
  tex[unknown]=src[keep&~exc][idx[unknown]-1]
 back=tex.copy();back[votes>0]=neighbor[votes>0]
 parts=shell(keep,z,tex,back,1.6 if cards else 5.)
 if cards:
  v,f,c=tool;t=row['pose'];parts.append((v@Rotation.from_rotvec([0,0,t[2]/100]).as_matrix().T+[t[0],t[1],-21.1-v[:,2].max()],f,c))
 maps=dict(removed_specks=specks,surface_z=z.astype('f'),back_texture=back,front_texture=tex,raw=raw,filtered=m,retained=keep,added=keep&~m,temporal=votes.astype('uint8'),excluded=exc)
 metrics=dict(frame=i,isolated=int(specks.sum()),islands=int(stable.sum()),diagonal_contacts=count,recovered=int((keep&~m).sum()),raw_removed=int((raw&~m).sum()),added=int((keep&~m).sum()),texture=int(patch.sum()),boundary_edges=len(parts[2][1])//2)
 views=[]
 for name,angle in zip(['front','A','B'],[(0,0),(26,9),(-28,12)]):
  im,ids,depth=raster(parts,angle)
  im[ids==0]=[81,73,65]
  views.append(im)
  maps[name+'_depth']=depth;maps[name+'_ids']=ids
  metrics[name]=np.bincount(ids.ravel(),minlength=5).tolist()
  if name=='front':
   metrics['uncovered']=int((keep&(ids==0)).sum());assert metrics['uncovered']==0
   metrics['bright']=int(((ids==1)&(im.min(2)>224)).sum())
 _,backid,backdepth=raster(parts,(180,0))
 # Check the two-sided surface from the opposite direction.
 assert int((backid==2).sum())==int(keep.sum()),(i,int((backid==2).sum()),int(keep.sum()))
 maps['reverse_ids']=backid;maps['reverse_depth']=backdepth
 metrics['back_visible']=int((backid==2).sum())
 metrics['green_removed']=int((m&~keep).sum())
 assert metrics['back_visible']>0
 np.savez_compressed(d/'maps'/f'{i:04}.npz',**maps)
 wf.panel(i,[src,*views],['RGB','Front','Oblique A','Oblique B'],key+' / bidirectional flow and surface layers')
 return metrics
if __name__=='__main__':run(d,render,len(rows))
