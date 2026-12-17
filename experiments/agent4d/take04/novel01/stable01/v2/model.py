from memorymovie import *
from surfaces import mesh
from scipy.optimize import least_squares
import workflow as wf
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d,median_filter
import shutil
S=Path.cwd()
def texture(part,A,p):
 # Subdivide long facets and project the visible reference texture once, in object coordinates.
 v,f,c=part
 for it in range(6):
  sides=np.stack([np.linalg.norm(v[f[:,i]]-v[f[:,(i+1)%3]],axis=1) for i in range(3)],1)
  sel=sides.max(1)>3
  a=f[sel];ix=sides[sel].argmax(1);a=a[np.arange(len(a))[:,None],(ix[:,None]+np.arange(3))%3]
  j,k,l=a.T;idx=len(v)+np.arange(len(a));v=np.vstack([v,(v[j]+v[k])/2]);c=np.vstack([c,(c[j]+c[k])/2])
  f=np.vstack([f[~sel],np.c_[j,idx,l],np.c_[idx,k,l]])
 q=v@A.T+p;src=get(0);m=np.logical_or.reduce(masks(0));ids=np.zeros(m.shape,'uint8');z=np.full(m.shape,1e7,'f');im=np.zeros_like(src)
 u=np.ascontiguousarray(np.c_[q,c],'f');ff=np.ascontiguousarray(f,'i')
 fn(640,480,len(f),*[ct.c_void_p(a.ctypes.data) for a in (u,ff,z,im,ids)],1)
 x,y=np.rint(q[:,:2]).astype(int).T;good=m[y,x]&(abs(z[y,x]-q[:,2])<2.5)
 c[good]=.24*c[good]+.76*src[y[good],x[good]]
 return v,f,c

def stack(parts):
 v,f,c=[],[],[];n=0
 for x,y,z in parts:
  v.append(x);f.append(y+n);c.append(z);n+=len(x)
 return np.vstack(v),np.vstack(f),np.vstack(c)
def rings(coords,color):
 v=np.array(coords);N,M=v.shape[:2];i=np.arange((N-1)*M);j=i//M*M+(i+1)%M
 f=np.vstack([np.c_[i,j,i+M],np.c_[j,i+M,j+M]])
 return v.reshape(-1,3),f,np.broadcast_to(np.array(color),v.shape).reshape(-1,3)
def trans(part,A=np.eye(3),p=(0,0,0)):
 v,f,c=part;return v@A.T+p,f,c
def rot(ang):return Rotation.from_euler('y',ang,degrees=True).as_matrix()
def pitch(a):return Rotation.from_euler('x',a,degrees=True).as_matrix()
def yaw(a):return Rotation.from_euler('z',a,degrees=True).as_matrix()
def get(i):return cv2.imread(rows[i]['rgb'])
def masks(i):return [mask(p) for p in rows[i]['masks'].values()]
def relief(im,m,thick):
 m=m.astype('uint8');D=cv2.distanceTransform(m,cv2.DIST_L2,5)
 h=np.sqrt(np.maximum(0,1-(1-np.minimum(D/thick,1))**2))*thick
 v,f,c=mesh(m>0,-h,im);v2=v.copy();v2[:,2]*=-1;n=len(v)
 ed=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);u,count=np.unique(np.sort(ed,1),axis=0,return_counts=True);a,b=u[count==1].T
 return np.vstack([v,v2]),np.vstack([f,f[:,::-1]+n,np.c_[a,b,b+n],np.c_[a,b+n,a+n]]),np.vstack([c,c*.74])
def knife():
 # Fixed visible surfaces in assembly coordinates. Front fruit, blade and rear fruit occupy disjoint depth intervals.
 fruit=[]
 for i,k,t,z in [(30,1,12,18),(0,2,14,-18)]:
  m=masks(i)[k];q=relief(get(i),m,t);fruit.append(trans(q,p=[0,0,z]))
 blade=relief(get(0),masks(0)[0],2.2)
 def extract(i):
  m=masks(i)[0];x,y,w,h=cv2.boundingRect(m.astype('uint8'))
  u=np.arange(x+5,x+123);v=np.argmax(m[:,u],axis=0);a,b=np.polyfit(u-x,v,1)
  return [x+4,b+a*4,np.rad2deg(np.arctan(a))]
 pts=np.array([extract(i) for i in range(48)]);sm=gaussian_filter1d(pts,1.37,axis=0,mode='nearest')
 sm[:,0]=gaussian_filter1d(pts[:,0],1.75,mode='nearest')
 sm[:,2]=gaussian_filter1d(pts[:,2],1.7,mode='nearest')
 blade=trans(blade,p=[-pts[0,0],-pts[0,1],0])
 for j,q in enumerate([*fruit,blade]):save(j,q)
 write(d/'pose.json',dict(observed=pts.tolist(),smoothed=sm.tolist(),front_z=[-32,-4],blade_z=[-2.2,2.2],rear_z=[6,30],min_gap=1.8))
 return [fruit+[trans(blade,yaw(a-pts[0,2]),[x,y,0])] for x,y,a in sm]
def pump():
 # Surface of revolution, six measured bellows crests and a stepped crown.
 A=np.linspace(0,2*np.pi,224,endpoint=False);profile=[(-36,.01,1.14),(-36,17,1.12),(-35,24,1.08),(-33,29,1.02),(-30,30,.87),(-29,31,1.),(-28,40,1.06)]
 for k in range(6):
  y=-27+10.5*k
  profile.extend([(y,44,1.13),(y+1,45,1.09),(y+2.2,45,.89),(y+4,42,.7),(y+6,37,.53),(y+7,36,.57),(y+9,40,.97)])
 profile.extend([(36,40,.82),(37,37,.68),(37,.01,.5)])
 V=[];C=[]
 for h,r,g in profile:
  V.append(np.c_[r*np.cos(A),np.full(len(A),h),r*np.sin(A)])
  light=.92-.13*np.cos(A)-.055*np.sin(A)+.15*np.maximum(0,np.cos(A+2.15))**15
  C.append(np.clip(np.outer(light*g,[69,176,192]),0,255))
 part=rings(V,C);save(0,part)
 b=np.stack([bbox(masks(i)[0]) for i in range(48)])
 t=np.arange(48);xy=np.c_[np.polyval(np.polyfit(t,b[:,0],2),t),np.polyval(np.polyfit(t,b[:,1]-b[:,3]/2,1),t)+44.5]
 write(d/'pose.json',dict(xy=xy.tolist(),pitch_deg=25,profile=profile))
 return [[trans(part,pitch(25),[x,y,0])] for x,y in xy]
def save(j,q):
 v,f,c=q;np.savez_compressed(d/f'part{j}.npz',v=v,f=f,c=c)
def outline(L,W,r):
 out=[]
 for x,z,angle in [(1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)]:
  a=np.deg2rad(np.linspace(angle,angle+90,15))
  out.extend(np.c_[x*(L/2-r)+r*np.cos(a),z*(W/2-r)+r*np.sin(a)])
 return np.array(out)
def tray(L,W,H,lid=False):
 V=[];C=[]
 for pad,y,col in [(min(W/2-.1,13),H,[82,91,97]),(1,H,[85,95,104]),(0,H-1,[150,161,170]),(0,1,[158,171,184]),(.5,0,[238,240,240]),(1.6,0,[215,224,229]),(2,1,[93,106,112]),(2,H-1.6,[65,75,79]),(W/2-.06,H-1.6,[110,123,125] if lid else [27,32,35])]:
  q=outline(L-2*pad,W-2*pad,min(11,W*.46)-min(pad,min(11,W*.46)-.025))
  V.append(np.c_[q[:,0],np.full(len(q),y),q[:,1]])
  C.append(np.clip(np.outer(1-.12*q[:,0]/L-.16*q[:,1]/W,col),0,255))
 v,f,c=rings(V,C);return v,f,c
def case():
 # Fit one rigid assembly, one pitch and one angular velocity to 48 outline observations.
 dirs=np.c_[np.cos(np.arange(24)*np.pi/12),np.sin(np.arange(24)*np.pi/12)]
 def obs(m):
  y,x=np.where(m);return (np.c_[x,y]@dirs.T).max(0)
 target=np.array([[obs(m) for m in masks(i)] for i in range(48)])
 def shape(p):
  L,W,H,openangle=p[:4];q=outline(L,W,11)[::3]
  coord=lambda t:np.vstack([np.c_[q[:,0],np.full(len(q),h),q[:,1]] for h in (0,t)])
  return [coord(H),coord(5)@pitch(openangle).T+[0,-W/2-1,W/2+6]]
 def matrices(p):
  a,b,x,y,u,v=p[5:11];t=np.arange(48)
  A=pitch(p[4])@Rotation.from_euler('y',-(a+b*t),degrees=True).as_matrix()
  return A,np.c_[x+u*t,y+v*t,np.zeros(48)]
 def err(p):
  A,xyz=matrices(p);r=[]
  for j,q in enumerate(shape(p)):
   pts=q@A.transpose(0,2,1)+xyz[:,None,:]
   r.append((pts[:,:,:2]@dirs.T).max(1)-target[:,j])
  return np.array(r).ravel()
 p=least_squares(err,[133,31,12,76,28,43,1.2,263,135,0,0],bounds=([115,24,7,55,20,30,.9,240,118,-.35,-.25],[149,39,17,105,39,55,1.65,280,155,.35,.25]),loss='soft_l1',max_nfev=55).x
 L,W,H,oa=p[:4];A,xyz=matrices(p);print('case fit',p,flush=True)
 body=tray(L,W,H);lid=trans(tray(L,W,5,True),pitch(oa),[0,-W/2-1,W/2+6])
 # Blue insert sits in the tray.
 item=tray(23,16,8);item=trans(item,p=[15,-1,0]);item=(*item[:2],np.broadcast_to([206,132,48],item[2].shape))
 pen=tray(79,5,4);pen=trans(pen,p=[-4,3,-10]);pen=(*pen[:2],np.broadcast_to([180,182,182],pen[2].shape))
 # Join the lid to the tray with two hinge barrels.
 hinges=[]
 for x in (-41,41):
  t=np.linspace(0,2*np.pi,24,endpoint=False)
  h=rings([np.c_[np.full(len(t),x+u),-1.4+2.05*np.cos(t),W/2+1+2.05*np.sin(t)] for u in [-7,7]],np.outer(.85-.2*np.cos(t),[168,175,182]))
  hinges.append(h)
 part=texture(stack([body,lid,item,pen]+hinges),A[0],xyz[0]);save(0,part)
 write(d/'pose.json',dict(params=p.tolist(),rotation=A.tolist(),center=xyz.tolist()))
 return [[trans(part,a,x)] for a,x in zip(A,xyz)]
def frame(i):
 src=get(i);g=poses[i]
 def show(a,sc,ctr):
  return draw(g,a,(640,480),center=ctr,scale=sc,aa=3)
 img,ids=show((0,0),1,[320,240,0]);views=[show(a,scale,center)[0] for a in [(28,12),(-28,12)]]
 wf.panel(i,[src,img,*views],['RGB / source','Front / fitted geometry','Oblique +28 / fixed camera','Oblique -28 / fixed camera'],'take04   /   temporal fit    /   diagnostic')
 m=np.logical_or.reduce(masks(i));pr=ids[1::3,1::3]>0
 return dict(frame=rows[i]['id'],iou=float((m&pr).sum()/(m|pr).sum()),visible=int(pr.sum()))
for k,old,fnc in [('0080','view0080',knife),('0078','alt0078',case),('0103','alt0103',pump)]:
 if len(sys.argv)>1 and k not in sys.argv:continue
 d=wf.d=S/k;d.mkdir(exist_ok=True);(d/'render').mkdir(exist_ok=True);(d/'STATUS').write_text('diagnostic')
 for n in ('tracks.json','decisions.jsonl','select.json','override.json'):
  if (R/old/n).exists():shutil.copy(R/old/n,d/n)
 rows=wf.rows=read(d/'tracks.json');poses=fnc()
 scale,center={'0080':(1.63,[343,258,0]),'0078':(2.4,[262,125,0]),'0103':(2.4,[312,248,0])}[k]
 with Pool(5) as p:res=p.map(frame,range(48))
 write(d/'metrics.json',res);print(k,np.mean([m['iou'] for m in res]),flush=True)
