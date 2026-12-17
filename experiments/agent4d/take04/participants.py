from memorymovie import *
from surfaces import register,mesh,clean,dominant_region
from workflow import panel
import workflow
from multiprocessing import Pool
def project_colors(v,f,c,pose,r,key):
 im=cv2.imread(r['rgb']);h,w=im.shape[:2]
 q=v@Rotation.from_rotvec(pose[:3]).as_matrix().T*pose[5]+[*pose[3:5],0]
 ids=np.zeros((h,w),'uint8');buf=np.full((h,w),1e8,'f');pic=np.zeros_like(im)
 u=np.ascontiguousarray(np.c_[q,c],'f');fc=np.ascontiguousarray(f,'i')
 fn(w,h,len(f),*[ct.c_void_p(a.ctypes.data) for a in [u,fc,buf,pic,ids]],1)
 x,y=np.rint(q[:,:2]).astype(int).T;x=x.clip(0,w-1);y=y.clip(0,h-1)
 visible=(q[:,2]<buf[y,x]+6)&mask(r['masks'][key])[y,x]&(ids[y,x]>0)
 c=c.astype('f');c[visible]=im[y[visible],x[visible]]
 return c
def oriented(d):
 z=np.load(d/'local.npz');p=read(d/'ranking.json');q=z['q'].copy();basis=z['basis'];f=z['f'];c=z['c']
 a=read(d/'retry.json') if (d/'retry.json').exists() else p['agent']
 sign=np.array([(1,1,1),(-1,-1,1),(1,-1,-1),(-1,1,-1)])[a['choice']]
 q*=sign
 if a.get('tool')=='TAPER_RIGHT':
  # Use measured band of bright, low-chroma material to estimate local edge thickness.
  r=rows[ref];im=cv2.imread(r['rgb']);m=mask(r['masks']['0'])
  lum=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);white=m&(lum>np.percentile(lum[m],72))&(np.ptp(im,2)<45)
  x0,y0,w,h=cv2.boundingRect(m.astype('uint8'));heights=white[:,x0:x0+w].sum(0)
  l,h=np.median(heights[int(w*.08):int(w*.25)]),np.median(heights[int(w*.73):int(w*.91)])
  ratio=np.clip((h+1)/(l+1),1.22,1.65)
  zaxis=np.argmin(np.ptp(q,0));px=(q@basis.T)[:,0];s=(px-px.min())/np.ptp(px)
  half=np.ptp(q[:,zaxis])*.5;scale=(1+(ratio-1)*s)*2/(1+ratio)
  # Preserve the bottom plane; only vary separation between cover and bottom.
  q[:,zaxis]=(q[:,zaxis]-half)*scale+half
  # Lift the top sheets around the binding, retaining a wedge at the free edge.
  top=q[:,zaxis].min();t=np.clip((half-q[:,zaxis])/(half-top),0,1)
  lift=.21*half*s**1.4*np.clip((t-.68)/.22,0,1)
  q[:,zaxis]-=lift
  write(d/'opening.json',dict(max_lift=float(max(lift)),hinge='left',model='continuous page fan'))
  write(d/'taper.json',dict(left_band=float(l),right_band=float(h),imposed_ratio=float(ratio)))
 return q@basis.T,f,c
def setup(d):
 objs=read(d/'roles.json')['objects'] if (d/'roles.json').exists() else [dict(type='solid')]
 result=[];poses={}
 for j,obj in enumerate(objs):
  key=str(j)
  if obj['type']!='solid':
   result.append((key,obj['type'],None));continue
  if (d/'local.npz').exists():v,f,c=oriented(d)
  else:
   z=np.load(d/f'raw{key}.npz');g=z['g'];c=colors(z['v'],g);f=z['f'];v=move(z['v'],fit(g[:,:3],z['camera']));v-=(v.min(0)+v.max(0))/2
  if (d/"ranking.json").exists():
   from global_fit import fit_view
   v=fit_view(v,mask(rows[ref]["masks"][key]))
  pose,ext=register(v,rows,ref,key);v/=ext
  if len(objs)>1:
   bb=np.array([bbox(mask(r['masks'][key])) for r in rows]);med=np.median(bb,axis=0)
   if np.median(np.linalg.norm(bb[:,:2]-med[:2],axis=1))<.09*max(med[2:]):pose[:]=pose[ref]
  c=project_colors(v,f,c,pose[ref],rows[ref],key)
  result.append((key,'solid',(v.astype('f'),f,c,pose)));poses[key]=pose.tolist()
 write(d/'pose_traces.json',poses);return result
def render(i):
 r=rows[i];src=cv2.imread(r['rgb']);h,w=src.shape[:2];geom=[];stat=[];union=np.zeros((h,w),bool)
 for key,kind,part in objs:
  m=mask(r['masks'][key])
  if kind=='solid':
   v,f,c,ps=part;p=ps[i];q=v@Rotation.from_rotvec(p[:3]).as_matrix().T*p[5]+[*p[3:5],0]
   geom.append((q,f,c))
  else:
   if kind=='sheet':
    m=clean(dominant_region(src,m));dep=np.load(depth/(Path(r['rgb']).stem+'.npy'))
    z=np.clip(cv2.GaussianBlur(dep,(7,7),2)/np.median(dep[m])-1,-.07,.07)*w
    z-=.106*w
   else:
    # Keep the measured thin tool silhouette. No primitive substitution.
    m=clean(m);z=np.zeros((h,w),'f')+4
   geom.append(mesh(m,z,src))
  union |=m;stat.append(int(m.sum()))
 gap=None
 if len(geom)==2:
  # Thin blade behind exposed clay. Fabric sits ahead of stationary bottle.
  a=geom[0][0];b=geom[1][0]
  if objs[0][1]=='thin':
   a[:,2]+=b[:,2].max()+.25-a[:,2].min()
   gap=float(a[:,2].min()-b[:,2].max())
  else:
   a[:,2]+=b[:,2].min()-.25-a[:,2].max()
   gap=float(b[:,2].min()-a[:,2].max())
  assert gap>0
 def view(ang):return draw(geom,ang,size=(w,h),center=[w/2,h/2,0],scale=1,aa=1)
 front,labels=view((0,0));a=view((24,9))[0];b=view((-26,12))[0]
 panel(i,[src,front,a,b],['RGB','Front  /  estimated pose','Oblique A','Oblique B'],'Participants + visibility   /   diagnostic' if len(geom)>1 else 'Diagnostic  /  oriented lid' if d.name=='holdout' else 'Diagnostic  /  spine + raised page edge')
 return dict(frame=i,min_gap=gap,areas=stat,drawn=[int((labels==k+1).sum()) for k in range(len(geom))],fit=float(((labels>0)&union).sum()/max(1,((labels>0)|union).sum())))
if __name__=='__main__':
 for arg in sys.argv[1:]:
  d=Path(arg).resolve();workflow.d=d;rows=workflow.rows=read(d/'tracks.json');ref=read(d/'focus.json')['frame'];objs=setup(d)
  if (d/'source.json').exists():depth=Path(read(d/'source.json'))/'depth'
  (d/'render').mkdir(exist_ok=True)
  with Pool(6) as pool:measures=pool.map(render,range(len(rows)))
  write(d/'metrics.json',measures);print(d.name,np.mean([q['fit'] for q in measures]),np.min([q['drawn'] for q in measures],0),flush=True)
  movie(str(d/'movie'),(cv2.imread(str(d/'render'/f'{i:04}.jpg')) for i in range(len(rows))))