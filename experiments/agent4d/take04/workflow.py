"""Run: python workflow.py <scene-directory> ... . Branch by available observations and agent action only."""
from memorymovie import *
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d
import json
def load(path):
 z=np.load(path);return tuple(z[k] for k in ('v','f','c'))
def disk(r):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r*2+1,)*2)
def morph(m,r,op=cv2.MORPH_DILATE):return cv2.morphologyEx(m.astype('uint8'),op,disk(r))>0
def vis_pose(rows,assets,relation,wh,focal):
 # Recover amodal image center and apparent size from reliable masks on both sides of occlusion.
 j=relation['target'];k=relation['cover'];W,H=wh;C=np.array(wh)*.5
 X=np.array([r['positions'] for r in rows]);v=assets[j][0];n=len(rows);ix=np.arange(n)
 boxes=np.array([bbox(cv2.resize(cv2.imread(r['target_mask'],0),tuple(wh),interpolation=cv2.INTER_NEAREST)>127) for r in rows])
 b=boxes[:,2:];area=b.prod(1);large=b[area>=np.percentile(area,88)];typ=np.median(large,axis=0);good=(b>typ*.81).all(1)&(b<typ*1.24).all(1)
 if good.sum()<2:raise ValueError('No reliable endpoint masks')
 def fill(y):return np.interp(ix,ix[good],y[good])
 dims=np.stack([gaussian_filter1d(fill(median_filter(l,5)),3) for l in b.T],1)
 centers=np.stack([fill(l) for l in boxes[:,:2].T],1)
 occ=X[:,k,:2]/X[:,k,2:]*focal+C
 # Use cover motion horizontally during occlusion. Vertical lift must not pull the hidden object along.
 dx=occ[:,0]-fill(occ[:,0]);w=gaussian_filter1d((~good).astype(float),2.5)
 centers[:,0]+=w*dx
 centers[:,1]=fill(boxes[:,1]+b[:,1]/2)-dims[:,1]/2
 centers=gaussian_filter1d(centers,1.25,axis=0)
 # Fit a continuous depth trajectory; single pose for all rendered cameras.
 u=v[::max(1,len(v)//8000)];dep=focal*np.ptp(u[:,1])/np.maximum(1,dims[:,1]);cen=centers.copy()
 for _ in range(4):
  for i in range(n):
   q=u+np.r_[(cen[i]-C)*dep[i]/focal,dep[i]]
   uv=q[:,:2]/q[:,2:]*focal+C
   dep[i]*=np.ptp(uv[:,1])/dims[i,1];cen[i]+=centers[i]-(uv.min(0)+uv.max(0))/2
 # Estimate position within the cover using a continuous confidence weight.
 near=gaussian_filter1d((np.linalg.norm(centers-occ,axis=1)<dims[:,0]*1.35).astype(float),4)
 dep=gaussian_filter1d(dep*(1-near)+near*X[:,k,2],3)
 overlap=np.clip(2.55-np.abs(centers[:,1]-occ[:,1])/dims[:,1],0,1)*np.clip(2.-np.abs(centers[:,0]-occ[:,0])/dims[:,0],0,1)
 dep=np.maximum(dep,X[:,k,2]+.04-(1.-overlap)*.65)
 # Keep the lower surface at the support plane during full cover.
 under=gaussian_filter1d((~good).astype(float),3);cen[:,1]-=.043*dims[:,1]*under
 X[:,j]=np.c_[(cen-C)*dep[:,None]/focal,dep]
 return X
def albedo(v,c):
 # Robust diffuse estimate from front patch. Preserve microtexture and mild directional illumination.
 p=(v-v.min(0))/np.maximum(1e-6,np.ptp(v,0))-.5
 front=(p[:,2]<-.43)&(np.abs(p[:,:2])<.40).all(1)
 src=c[front] if front.sum()>100 else c
 base=np.median(src,0)
 fine=np.clip((c-base).mean(1),-15,15)
 axis=np.argmax(abs(p),axis=1);gain=np.where(axis==1,np.where(p[:,1]<0,1.055,.90),np.where(axis==0,.94,1.))
 corrected=np.clip(base*gain[:,None]+.34*fine[:,None],0,255)
 top=p[:,1]<-.46
 def diff(a):return float(np.linalg.norm(np.median(a[top],0)-np.median(a[front],0)))
 return corrected,dict(before=diff(c),after=diff(corrected),color=base.tolist())
def panel(i,ims,titles,status):
 h,w=ims[0].shape[:2];scale=560/w;h=int(round(h*scale/2))*2;w=560
 out=np.full((2*h+104,2*w+24,3),(38,27,17),'uint8')
 label(out,f'AGENT4D     /     F{rows[i]["id"]:03}     |     '+status,14,26,(151,235,187),.60)
 for k,(im,title) in enumerate(zip(ims,titles)):
  x=8+k%2*(w+8);y=62+k//2*(h+31);label(out,title,x+3,y-8,(237,225,212),.54)
  out[y:y+h,x:x+w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
 cv2.imwrite(str(d/'render'/f'{i:04}.jpg'),out,[1,95])
def render(i):
 row=rows[i];src=cv2.imread(row['rgb']);h,w=src.shape[:2]
 if mode=='rigid':
  imgs=[scene(m,X[i],sc,center,(w,h)) for m,sc in lut]
  panel(i,[src]+imgs,['RGB','Front  /  mesh','Oblique  /  contact','Overhead  /  support'],'Rigid assembly   |   locked geometry   |   diagnostic')
  return [i]
 if mode=='perspective':
  rot=np.array(row['rotations'],'f');g=[(v@rot[k].T+X[i,k].astype('f'),f,c) for k,(v,f,c) in enumerate(parts)]
  a,ids=draw(g,size=(960,540));b,_=draw(g,(36,16),size=(640,360),center=center,scale=scale)
  j=data['relation']['target'];t,lab=draw([g[j]],size=(960,540))
  gt=cv2.resize(cv2.imread(row['target_mask'],0),(960,540),interpolation=cv2.INTER_NEAREST)>127
  m=ids==j+1;frac=m.sum()/max(1,(lab>0).sum())
  panel(i,[src,a,b,t],['RGB','Perspective  /  depth test','Oblique  /  estimated geometry','Persistent object  /  occluders removed'],f'Visible in render {frac:.0%}    |   amodal pose    |   diagnostic')
  return [i,int(m.sum()),int(gt.sum()),float(frac),int((gt&m).sum()),int((gt|m).sum())]
 from surfaces import render_other
 return render_other(i,src,ctx,panel)
def run(folder):
 global d,mode,rows,parts,center,lut,X,data,scale,ctx
 d=Path(folder).resolve();(d/'render').mkdir(exist_ok=True)
 data=read(d/'candidate.json') if (d/'candidate.json').exists() else read(d/'input.json') if (d/'input.json').exists() else dict(rows=read(d/'tracks.json'),mode='tracked',assets=[])
 mode=data['mode'];rows=data['rows'];parts=list(map(load,data['assets']))
 tool=read(d/'route.json') if mode!='tracked' else read(d/'focus.json')
 if mode=='rigid':
  X=np.array([r['positions'] for r in rows]);h,w=cv2.imread(rows[0]['rgb']).shape[:2]
  center=np.median(X.reshape(-1,3),axis=0);center[1]=(X[:,:,1].min()+X[:,:,1].max())/2
  size=np.ptp(X.reshape(-1,3),0)+np.max([np.ptp(p[0],0) for p in parts],0);s=.88*min(w/max(size[0],size[2]),h/max(size[1],size[2]))
  audit={}
  if tool['tool']=='ROBUST_ALBEDO':
   for k in tool['uniform']:
    v,f,c=parts[k];c,audit[k]=albedo(v,c);parts[k]=(v,f,c)
  write(d/'material.json',audit)
  lut=[([material(v,f,c,np.zeros(3),s,ang) for v,f,c in parts],s) for ang in [(0,0),(-42,28),(0,86)]]
 elif mode=='perspective':
  fit_track.size=tuple(data['size'])
  X=vis_pose(rows,parts,data['relation'],data['size'],data['focal']) if tool['tool']=='DEPTH_ORDER' else np.array([r['positions'] for r in rows])
  center=np.median(X.reshape(-1,3),0);scale=.64*360/np.max(np.ptp(X.reshape(-1,3),0))
  write(d/'amodal.json',X.tolist())
 else:
  from surfaces import setup
  ctx=setup(d,rows,parts,tool)
 with Pool(7) as pool:report=pool.map(render,range(len(rows)),chunksize=1)
 write(d/'metrics.json',report)
 movie(str(d/'movie'),(cv2.imread(str(d/'render'/f'{i:04}.jpg')) for i in range(len(rows))))
 print('done',d.name,len(rows),flush=True)
if __name__=='__main__':
 for folder in sys.argv[1:]:run(folder)