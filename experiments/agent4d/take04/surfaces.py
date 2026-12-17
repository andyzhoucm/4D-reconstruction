from consensus import temporal_filter,dominant_region
from occlusion import feedback
from memorymovie import *
from scipy.ndimage import gaussian_filter1d
def morph(m,r,op):
 return cv2.morphologyEx(m.astype('uint8'),op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r*2+1,)*2))>0
def clean(m,fill=0):
 m=morph(m,2,cv2.MORPH_OPEN);m=morph(m,3,cv2.MORPH_CLOSE)
 _,lab,s,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
 m=m&(s[lab,4]>max(65,m.sum()*.011))
 if fill:
  ctr=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
  solid=cv2.drawContours(np.zeros_like(lab,'uint8'),ctr,-1,1,-1)>0
  m|=solid&morph(m,fill,cv2.MORPH_CLOSE)
 return m
def tracked(r):return np.logical_or.reduce([mask(m) for m in r['masks'].values()])
def register(v,rows,ref,key):
 # Minimize silhouette support-function residuals with rotation and depth regularization.
 a=np.arange(32)*2*np.pi/32;dirs=np.array([np.cos(a),np.sin(a)])
 sub=v[::max(1,len(v)//1500)]
 ext=np.ptp(sub,0).max();sub=sub/ext
 s=np.zeros((len(rows),6));prev=None
 for indices in [range(ref,len(rows)),range(ref-1,-1,-1)]:
  for i in indices:
   m=mask(rows[i]['masks'][key]);y,x=np.where(m)
   if not len(x):s[i]=prev;continue
   xy=cv2.convexHull(np.column_stack([x,y]).astype('f'))[:,0]
   obs=(xy@dirs).max(0);b=bbox(m)
   if i==ref:prev=np.r_[0.,0.,0.,b[:2],max(b[2:])]
   start=prev.copy();start[3:5]=b[:2]
   def obj(p):
    q=(sub@Rotation.from_rotvec(p[:3]).as_matrix().T)[:,:2]*p[5]+p[3:5]
    return np.r_[(q@dirs).max(0)-obs,(p[:3]-prev[:3])*max(12,prev[5]*.18),(p[5]-prev[5])*.8]
   prev=least_squares(obj,start,bounds=([-np.inf]*5+[1],[np.inf]*6),loss='soft_l1',f_scale=3,max_nfev=16).x;s[i]=prev
  prev=s[ref]
 return gaussian_filter1d(s,.78,axis=0),ext
def setup(d,rows,parts,tool):
 ctx=dict(d=d,rows=rows,parts=parts);n=len(rows)
 if parts:
  obs=[];sources=[]
  for i,r in enumerate(rows):
   core=np.isfinite(np.load(r['mask_depth']))
   if tool['tool']=='TRACK_CONSENSUS':
    x=mask(d/f'{i}_0.png');y=mask(d/f'{i}_1.png');m=(x&y)|(core&(x|y))
   else:m=core
   obs.append(m)
   if i%5==0:sources.append(cv2.cvtColor(cv2.imread(r['rgb']),cv2.COLOR_BGR2LAB)[m][::10])
  samples=np.vstack(sources).astype(float);typ=np.median(samples,0);dist=np.linalg.norm(samples[:,1:]-typ[1:],axis=1)
  ctx.update(obs=temporal_filter(rows,obs),typ=typ,cut=max(17,np.percentile(dist,83)*1.65))
 elif tool['motion']=='RIGID':
  ps=[]
  for key in rows[0]['masks']:
   raw=np.load(d/f'raw{key}.npz');v=raw['v'];g=raw['g'];c=colors(v,g)
   q=move(v,fit(g[:,:3],raw['camera']));q-=(q.max(0)+q.min(0))/2
   p,ext=register(q,rows,tool['frame'],key);ps.append((q/ext,raw["f"],c,feedback(d,ctx,rows,key,p,tool["frame"])))
  ctx['solids']=ps;write(d/'pose.json',[p.tolist() for v,f,c,p in ps])
 return ctx
def mesh(m,z,src):
 y,x=np.where(m);idx=np.full(m.shape,-1,'i');idx[y,x]=np.arange(len(y))
 a,b,c,e=idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]
 f=np.vstack([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,e],-1).reshape(-1,3)])
 f=f[f.min(1)>=0]
 return np.column_stack([x,y,z[y,x]]),f,src[y,x]
def render_other(i,src,ctx,panel):
 d=ctx['d'];rows=ctx['rows'];row=rows[i];h,w=src.shape[:2];geom=[];removed=0
 if 'solids' in ctx:
  for v,f,c,poses in ctx['solids']:
   p=poses[i];q=v@Rotation.from_rotvec(p[:3]).as_matrix().T*p[5]+[*p[3:5],0]
   geom.append((q,f,c))
  m=tracked(row);status='SAM3D   /   rigid mask fit'
 elif ctx['parts']:
  status='Diagnostic   /   protected cards + rigid gripper';m=ctx['obs'][i];exc=mask(row['exclude'])
  lab=cv2.cvtColor(src,cv2.COLOR_BGR2LAB).astype('f')
  dist=np.linalg.norm(lab[:,:,1:]-ctx['typ'][1:],axis=2)
  votes=np.sum(ctx['obs'][max(0,i-2):i+3],axis=0)
  inside=morph(m,5,cv2.MORPH_ERODE)
  keep=(dist<ctx['cut']) | (inside&(votes>=2)) | ((votes>=4)&(dist<ctx['cut']*1.27))
  if np.linalg.norm(ctx["typ"][1:]-128)>ctx["cut"]:
   near_color=morph(m&(dist<.67*ctx["cut"]),7,cv2.MORPH_DILATE)
   keep &= near_color | (inside&(dist<ctx["cut"]))
   keep |= inside & (votes>=4)
   keep |= near_color & (votes>=4)
  orig=m.copy();m=clean(morph(m&keep&~exc,4,cv2.MORPH_OPEN),11);removed=int((orig&~m).sum())
  if np.linalg.norm(ctx["typ"][1:]-128)>ctx["cut"]:
   count,labels,stats,_=cv2.connectedComponentsWithStats(m.astype("uint8"))
   for j in range(1,count):
    q=labels==j
    if stats[j,4]<.14*m.sum() and np.median(dist[q])>.68*ctx["cut"]:m[q]=False
  # Recover saturated local notches only where a contour bridges both sides and short-term evidence exists.
  rad=max(3,min(26,int(np.sqrt(m.sum())*.15)))
  glare=(lab[:,:,0]>max(195,ctx["typ"][0]+36))
  bridge=morph(m,rad,cv2.MORPH_CLOSE)
  restore=glare&bridge&morph(votes>=2,rad//2,cv2.MORPH_DILATE)
  m |= restore; keep |= restore;orig |= restore
  m&=~exc;src=src.copy()
  # Only replace edge pixels newly introduced by contour repair with nearest confirmed texture.
  edge=m&(~keep|~orig)
  if edge.any() and (m&~edge).any():
   q=m&~edge;_,idx=cv2.distanceTransformWithLabels((~q).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
   src[edge]=src[q][idx[edge]-1]
  if d.name=='shuffle03':from cards03 import recover
  else:from cards04 import recover
  m,stats=recover(i,m,exc,src)
  cv2.imwrite(str(d/f"card{i:03}.png"),m.astype("uint8")*255)
  depths=np.stack([np.load(r['mask_depth']) for r in rows[max(i-2,0):i+3]])
  z=np.ma.median(np.ma.masked_invalid(depths),axis=0).filled(0);valid=np.isfinite(depths).any(0).astype('f')
  for k in [9,27,59]:
   a=cv2.blur(valid,(k,k));q=m&(valid==0)&(a>.005)
   z[q]=(cv2.blur(z*valid,(k,k))/np.maximum(.001,a))[q];valid[q]=1
  geom.append(mesh(m,np.clip(z,-21,32),src))
  v,f,c=ctx['parts'][0];t=row['pose'];geom.append((v@Rotation.from_rotvec([0,0,t[2]/100]).as_matrix().T+[t[0],t[1],-21.1-float(v[:,2].max())],f,c))
 else:
  status='SAM2 + MoGe   /   visible surface';m=clean(dominant_region(src,tracked(row)))
  depth=np.load(d/'depth'/(Path(row['rgb']).stem+'.npy'))
  z=np.clip(cv2.GaussianBlur(depth,(7,7),2)/np.median(depth[m])-1,-.08,.08)*w
  geom.append(mesh(m,z,src))
 if "blocker" in ctx:
  occ,tex=ctx["blocker"];front=min(q[:,2].min() for q,f,c in geom)
  geom.append(mesh(occ,np.full(occ.shape,front-1.),tex))
 center=[w/2,h/2,0];im,ids=draw(geom,(0,0),(w,h),center=center,scale=1)
 views=[draw(geom,ang,(w,h),center=center,scale=1)[0] for ang in [(26,9),(-28,12)]]
 panel(i,[cv2.imread(row['rgb']),im,*views],['RGB','Front  /  diagnostic','Oblique A','Oblique B'],status)
 if "blocker" in ctx:
  stats=[int(((ids!=2)&occ).sum()),int((ids==2).sum())];assert not ((ids!=2)&occ).any()
 return [i,int(m.sum()),float(((ids==1)&m).sum()/max(1,((ids==1)|m).sum())),removed]+stats