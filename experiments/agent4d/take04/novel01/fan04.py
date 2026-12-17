from memorymovie import *
import workflow as wf
from surfaces import mesh
from scipy.ndimage import median_filter
from multiprocessing import Pool
def read_masks(i):
 r=rows[i];masks=[mask(p) for p in r['masks'].values()]

 if key=='0083':
  # Stationary box: use a clean reference, translated by the measured base displacement.
  m0=mask(rows[-1]['masks']['1']);x,y,w,h=cv2.boundingRect(masks[1].astype('uint8'));b0=bbox(m0)
  dx=int(np.clip(round(x+w/2-b0[0]),-4,4));dy=int(np.clip(round(y+h-b0[1]-b0[3]/2),-3,3))
  masks[1]=np.roll(m0,(dy,dx),axis=(0,1))
 if key=='0103':
  im=cv2.imread(r['rgb']);b,g,red=im.astype('f').transpose(2,0,1)
  chroma=(red>b+12)&(g>b+8)
  masks[0]&=cv2.dilate(chroma.astype('uint8'),np.ones((5,5),'uint8'))>0
 if key=='0074':
  b,g,red=cv2.imread(r['rgb']).astype('f').transpose(2,0,1)
  yy,xx=np.indices(b.shape);m=masks[0];box=bbox(m)
  orange=(red>g*1.42)&(red>b*1.6)&(red>86)
  orange&=cv2.dilate(m.astype('uint8'),np.ones((7,7),'uint8'))>0
  orange=cv2.morphologyEx(orange.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))>0
  # The backdrop has green fabric and horizontal dark slats lacking the warm tint of the carton.
  beyond=(xx>box[0]+.12*box[2])
  dark=(red<80)&(red<b*1.14+3)&(g<92)
  bg=(g>red*1.12)|(b>red*1.06)|dark
  m&=~(beyond&bg)
  m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))>0
  masks=[orange,m]
 used=np.zeros_like(masks[0]);result=[]
 for m in masks:
  m=m&~used;used|=m
  n,lab,stat,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
  result.append(m&(stat[lab,4]>=16))
 return result
def prepare(i):
 row=rows[i];dep=np.load(old/'depth'/(Path(row['rgb']).stem+'.npy'))
 m=np.logical_or.reduce(read_masks(i))
 if not m.any():return [320,240,1,1,1,1]
 v=dep[m];return [*bbox(m),np.median(v),np.percentile(v,97)]
def render(i):
 r=rows[i];src=cv2.imread(r['rgb']);h,w=src.shape[:2];ms=read_masks(i)
 dep=np.load(old/'depth'/(Path(r['rgb']).stem+'.npy'));dep=cv2.medianBlur(dep.astype('f'),5)
 front=[];solid=[];counts=[];rejected=0;span=[]
 for j,m in enumerate(ms):
  tex=src
  if key=='0083' and j==1:
   refmask=mask(rows[-1]['masks']['1']);actual=mask(r['masks']['1'])
   x,y,ww,hh=cv2.boundingRect(actual.astype('uint8'));b0=bbox(refmask)
   dx=int(np.clip(round(x+ww/2-b0[0]),-4,4));dy=int(np.clip(round(y+hh-b0[1]-b0[3]/2),-3,3))
   tex=np.roll(cv2.imread(rows[-1]['rgb']),(dy,dx),axis=(0,1))
   dep=np.roll(np.load(old/'depth'/(Path(rows[-1]['rgb']).stem+'.npy')),(dy,dx),axis=(0,1))
 
  if m.sum()<20:counts.append(0);continue
  # Prevent depth interpolation across the opening and disconnected participants.
  valid=m&np.isfinite(dep)&(dep>0)
  if valid.sum()<16:counts.append(0);continue
  # Extrapolate depth at silhouettes only from their own connected object interior.
  core=cv2.erode(valid.astype('uint8'),np.ones((7,7),'uint8'))>0
  if core.sum()<max(32,.15*valid.sum()):core=valid.copy()
  lower,upper=np.percentile(dep[core],[3,96]);pad=max((upper-lower)*.4,.025*ref[i])
  trusted=core&(dep>=lower-pad)&(dep<=upper+pad)
  if not trusted.any():counts.append(0);continue
  _,idx=cv2.distanceTransformWithLabels((~trusted).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
  zz=dep[trusted][idx-1]
  if key=='0078' or (key=='0080' and not counts):
   # Robust plane through the rigid lid, base or blade. No blending between object masks.
   y,x=np.where(trusted);A=np.c_[x,y,np.ones(len(x))];b=dep[trusted];weights=np.ones(len(x))
   for _ in range(4):
    coef=np.linalg.lstsq(A*weights[:,None],b*weights,rcond=None)[0];weights=np.minimum(1,.014/np.maximum(1e-7,abs(A@coef-b)))
   yy,xx=np.indices(m.shape);zz=np.clip(coef[0]*xx+coef[1]*yy+coef[2],lower-pad,upper+pad)
  else:zz=cv2.bilateralFilter(zz.astype('f'),7,.035,3)
 
  if key=='0083' and j==1:
   yy,xx=np.indices(m.shape);zz=ref[i]*(1+(.31*(yy-245)-.21*(xx-275))/F)
   lower,upper,pad=0,5,1
  if key=='0074':
   # Clamp physically implausible distances at thin orange parts to nearby box depth.
   b,g,red=src.astype('f').transpose(2,0,1);thin=(red>g*1.55)&(red>95)
   zz[thin]=np.clip(zz[thin],ref[i]*.94,ref[i]*1.08)
   zz=np.clip(zz,ref[i]*.80,ref[i]*1.26)
  if key=='0078':
   zz=ref[i]+.67*(zz-ref[i])
  if key=='0074':
   yy,xx=np.indices(m.shape)
   if j==0:
    # Fan shaft is a narrow rigid part. Bound its estimated depth at the near carton face.
    zz=ref[i]*(1+(.075*(yy-220)-20)/F)
    lower,upper,pad=0,6,1
   else:
    zz=cv2.medianBlur(zz.astype('f'),5)
    zz=np.minimum(zz,ref[i]*(1.13 if 13<=i<=33 else 1.22))
    lower,upper,pad=0,6,1
  good=valid&(zz>=lower-pad-.001)&(zz<=upper+pad+.001)&(zz<1.55*ref[i])
  rejected+=int(m.sum()-good.sum())
  z=F*(zz/ref[i]-1);v,f,c=mesh(good,z,tex)
  f=f[np.ptp(v[f,2],axis=1)<9]
  counts.append(len(v))
  if not len(f):continue
  front.append((v,f,c));q=v.copy();q[:,:2]=(v[:,:2]-[w/2,h/2])*(1+v[:,2:]/F)+[w/2,h/2]
  solid.append((q,f,c));span.extend(q[:,2].tolist())
 def view(ang):
  return draw(solid,ang,(w,h),center=center,scale=scale)[0] if solid else np.full_like(src,247)
 im,ids=draw(front,(0,0),(w,h),center=[w/2,h/2,0],scale=1) if front else (np.full_like(src,247),np.zeros((h,w)))
 wf.panel(i,[src,im,view((28,12)),view((-28,12))],['RGB  /  source','Visible mesh  /  camera','Oblique +28  /  visible surfaces','Oblique -28  /  visible surfaces'],'take04  /  '+key+'  /  diagnostic')
 union=np.logical_or.reduce(ms);visible=(ids>0)
 return dict(frame=r['id'],areas=counts,rejected_depth=rejected,projected=int(visible.sum()),mask_coverage=float((visible&union).sum()/max(1,union.sum())),depth_span_p95=float(np.ptp(np.percentile(span,[2,97]))) if span else 0)
for key in sys.argv[1:]:
 old=R/key;d=R/('fan'+key);wf.d=d;rows=wf.rows=read(d/'tracks.json');base=read(old/'tracks.json')
 assert len(rows)==48 and [r['id'] for r in rows]==[r['id'] for r in base]
 (d/'render').mkdir(exist_ok=True);(d/'STATUS').write_text('diagnostic')
 raw=np.array([prepare(i) for i in range(48)])
 ref=median_filter(raw[:,4],size=5,mode='nearest')
 center=[*np.median(raw[:,:2],axis=0),0];span=np.ptp(raw[:,:2],axis=0)+raw[:,2:4].max(0)
 scale=min(2.4,.58*min([640,480]/span))
 with Pool(4) as pool:res=pool.map(render,range(48))
 write(d/'metrics.json',res)
 print(key,np.mean([x['mask_coverage'] for x in res]),np.min([x['projected'] for x in res]),flush=True)
