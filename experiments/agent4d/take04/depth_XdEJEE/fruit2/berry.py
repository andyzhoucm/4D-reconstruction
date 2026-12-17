from layers import *
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
d,rows=start('0094');n=len(rows);t=np.arange(n)
obs=np.load(d/'berry.npy')
def leaf(i):
 r=rows[i];im=cv2.imread(r['rgb']);m=mask(r['masks']['0'])
 x,y,w,h=cv2.boundingRect(m.astype('uint8'));cx=x+w/2;cy=y+h/2
 b,g,red=im.astype('f').transpose(2,0,1);Y,X=np.indices(m.shape)
 green=m&(g>red*1.12)&(g>b*1.2)&(g>46)&(np.hypot(X-cx,Y-cy)>12)
 if green.sum()<12:return [cx,cy,0,0]
 return [cx,cy,np.arctan2(X[green].mean()-cx,cy-Y[green].mean()),green.sum()]
measure=np.array([leaf(i) if not 53<=i<=80 else [0]*4 for i in t])
def surface():
 profiles=[];palette=[]
 for i in [4,18,28,46,48,98,154]:
  x,y,a,count=measure[i]
  if count<12:continue
  r=rows[i];im=cv2.imread(r['rgb']);m=mask(r['masks']['0']);Y,X=np.where(m)
  q=np.c_[X-x,Y-y]@yaw(np.rad2deg(a))[:2,:2]
  u=(q[:,1]-q[:,1].min())/np.ptp(q[:,1])
  profiles.append([np.ptp(q[abs(u-s)<.035,0])/2 for s in np.linspace(.04,.96,24)])
  palette.append(im[m&(im[:,:,2].astype(float)>im[:,:,1]*1.5)])
 assert profiles
 prof=gaussian_filter1d(np.median(profiles,0),1)
 np.save(d/'profiles.npy',profiles)
 color=np.median(np.vstack(palette),0)
 # Closed rings with poles and seed indentations in object space.
 def spindle(verts,cols):
  H,W=verts.shape[:2];j=np.arange((H-1)*W);k=j//W*W+(j+1)%W
  a=np.arange(W);b=(a+1)%W;l=(H-1)*W
  f=np.vstack([np.c_[j,k,j+W],np.c_[k,k+W,j+W],np.c_[b,a,a*0+H*W],np.c_[a+l,b+l,a*0+H*W+1]])
  def close(x):return np.vstack([x.reshape(-1,3),x[0].mean(0),x[-1].mean(0)])
  return close(verts),f,close(cols)
 u,theta=np.meshgrid(np.linspace(.003,.997,84),np.arange(128)*2*np.pi/128,indexing='ij')
 rad=np.interp(u,np.r_[0,np.linspace(.04,.96,24),1],np.r_[0,prof,0])
 rad=.55*rad+.45*24*np.sqrt(4*u*(1-u))*(1.32-.73*u)
 rad*=24/rad.max()
 seed=np.exp(-((np.sin(10*theta+1.4*np.round(u*12))/.43)**2+(np.sin(12*np.pi*u)/.52)**2))
 rad+=.55*np.sin(5*theta+3*u)*np.sin(np.pi*u)-.95*seed
 v=np.stack([rad*np.cos(theta)+2*u*u,54*u-27,.94*rad*np.sin(theta)],2)
 c=color*(.91+.15*np.cos(theta+1.9)+.07*np.cos(u*18))[:,:,None]+seed[:,:,None]*[22,78,48]
 parts=[spindle(v,c)]
 for j in range(7):
  s,a=np.meshgrid(np.linspace(.01,.99,18),np.arange(12)*np.pi/6,indexing='ij')
  z=np.sin(np.pi*s);L=14+3*np.cos(j*4)
  v=np.stack([L*s,-28+6*s*s+.85*z*np.sin(a)-1.7*np.sin(3*s),4*z*np.cos(a)],2)
  c=np.broadcast_to([32,105+18*np.cos(j),42],v.shape)*(1+.21*np.sin(a[:,:,None]))
  parts.append(trans(spindle(v,c),rot(j*360/7)))
 return stack(parts)
import trimesh
from scipy.spatial import cKDTree
v,f,c=surface()
body=trimesh.Trimesh(v,f,process=False);body.fix_normals(multibody=True)
unified=trimesh.boolean.union(body.split(),engine='manifold')
assert unified.is_volume and unified.body_count==1
c=c[cKDTree(v).query(unified.vertices)[1]]
v,f=np.asarray(unified.vertices),np.asarray(unified.faces)
np.savez_compressed(d/'strawberry.npz',v=v,f=f,c=c)
sel=(obs[:,2]>180)&(t>=81)
def residual(q):
 per,x0,amp,phase=q
 return x0+amp*np.cos(2*np.pi*(t[sel]-97)/per+phase)-obs[sel,0]
per,x0,amp,phi=least_squares(residual,[14.7,405,130,0],bounds=([13,370,90,-1],[16,430,155,1]),loss='soft_l1',f_scale=7).x
freq=2*np.pi/per;u=(t-97)*freq+phi
prior=np.c_[x0+amp*np.cos(u),94+35*np.cos(u)+15*np.cos(2*u)]
def board(i):
 occ=mask(d/'screen'/f'{i}_1.png')
 ctr=max(cv2.findContours(occ.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
 return occ,cv2.fillConvexPoly(np.zeros_like(occ,'uint8'),cv2.convexHull(ctr),1)>0
pos=measure[:,:2].copy();angles=[];angle=0;omega=0;states=[]
for i in range(n):
 hidden=53<=i<=80
 if i==53:
  vel=(pos[52]-pos[50])/2;phase=np.arctan2(-vel[0]/freq,pos[52,0]-356)
 if hidden:
  phase+=freq
  pred=np.array([356+78*np.cos(phase),155+16*np.cos(phase)-65*np.exp(-(i-52)/3)])
  # Condition the final hidden swing on the measured exit boundary, without using hidden RGB.
  blend=np.clip((i-74)/6,0,1)
  pred[0]+=blend*blend*(3-2*blend)*(measure[81,0]-45-pred[0])
  safe=cv2.distanceTransform(board(i)[1].astype('uint8'),2,5)>32
  y,x=np.where(safe);j=np.argmin((x-pred[0])**2+(y-pred[1])**2);pos[i]=[x[j],y[j]]
 elif i>=81:
  gain=min(1,obs[i,2]/920)
  forecast=prior[i]+(.38*(pos[i-1]-prior[i-1]) if i>81 else 0)
  pos[i]=forecast+gain*(measure[i,:2]-forecast)
 elif i and not pos[i].any():pos[i]=pos[i-1]
 angle+=omega
 if measure[i,3]>=12:
  residual_angle=np.angle(np.exp(1j*(measure[i,2]-angle)))
  angle+=np.clip(.69*residual_angle,-.35,.35);omega=np.clip(.82*omega+.16*residual_angle,-.45,.45)
 elif not hidden:omega*=.94
 angles.append(angle);states.append(dict(frame=i,center=pos[i].tolist(),velocity=(pos[i]-pos[max(0,i-1)]).tolist(),angle=float(angle),omega=float(omega),inferred=hidden,leaf_pixels=int(measure[i,3])))
# Fit through intermittent reacquisition. Leave all measured pre-occlusion poses intact.
D=np.diff(np.eye(n-81),2,axis=0)
weights=.18+np.clip(obs[81:,2]/650,0,1)
pos[81:]=np.linalg.solve(np.diag(weights)+.48*D.T@D,weights[:,None]*pos[81:])
for i in range(81,n):
 states[i].update(center=pos[i].tolist(),velocity=(pos[i]-pos[i-1]).tolist())
write(d/'pose.json',dict(period=per,frames=states))
def render(i):
 im=cv2.imread(rows[i]['rgb']);occ,plate=board(i);tex=im.copy()
 valid=occ&~mask(rows[i]['masks']['0'])
 _,idx=cv2.distanceTransformWithLabels((~valid).astype('uint8'),2,5,labelType=cv2.DIST_LABEL_PIXEL)
 tex[plate&~valid]=im[valid][idx[plate&~valid]-1]
 depth=47-94*np.clip((i-33)/3,0,1)
 panel=mesh(plate,np.full(occ.shape,depth),tex)
 body=trans((v,f,c),yaw(np.degrees(angles[i])),[*pos[i],0])
 g=[body,panel];front,ids,z=raster(g);q=ids==1
 np.savez_compressed(d/'maps'/f'{i:04}.npz',depth=z,ids=ids,board=plate,fruit=q)
 wf.panel(i,[im,front]+[raster(g,a)[0] for a in [(26,9),(-28,12)]],['RGB','Front','Oblique A','Oblique B'],'0094 / diagnostic'+(' / inferred' if 53<=i<=80 else ''))
 gap=max(depth-body[0][:,2].max(),body[0][:,2].min()-depth,np.where(plate)[0].min()-body[0][:,1].max())
 return dict(frame=i,board_depth=float(depth),board_top=int(np.where(plate)[0].min()),fruit_bottom=float(body[0][:,1].max()),visible=int(q.sum()),axis_gap=float(gap))
run(d,render,n)
