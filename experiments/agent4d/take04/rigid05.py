from workflow import *
from scipy.ndimage import median_filter
import workflow
d=Path('shuffle03');data=read(d/'input.json')
v=np.load(data['assets'][0])['v'];tips=[]
for side in [-1,1]:
 u=v[v[:,0]*side>0];u=u[u[:,1]>u[:,1].max()-14];tips.append([np.median(u[:,0]),u[:,1].max()])
tips=np.array(tips)
def rotate(th):return Rotation.from_rotvec([0,0,th]).as_matrix()[:2,:2]
params=[];obs=[];old=[]
for r in data['rows']:
 x0,y0,deg=r['pose'];th=deg/100;ref=tips@rotate(th).T+[x0,y0]
 m=mask(r['exclude']);y,x=np.where(m);pair=[]
 for side in [-1,1]:
  ok=(x-ref[:,0].mean())*side>18
  if ok.sum()<35:break
  y1=np.percentile(y[ok],99.7)
  use=ok&(y>y1-15)
  pair.append([np.median(x[use]),y1])
 if len(pair)!=2 or not 96<np.linalg.norm(np.subtract(*pair))<220:pair=ref
 pair=np.array(pair);obs.append(pair);old.append(ref)
 diff=pair[1]-pair[0];a=np.arctan2(diff[1],diff[0]);a=th+np.clip(a-th,-.105,.105)*.72
 delta=np.clip(pair.mean(0)-tips.mean(0)@rotate(a).T-[x0,y0],-28,28)
 params.append([*delta,a-th])
params=gaussian_filter1d(median_filter(np.array(params),size=(3,1)),.8,axis=0)
new=[]
for r,(dx,dy,da) in zip(data['rows'],params):
 x,y,t=r['pose'];r['pose']=[x+dx,y+dy,t+da*100];new.append(tips@rotate(t/100+da).T+[x+dx,y+dy])
err=lambda pts:np.linalg.norm(np.array(pts)-obs,axis=2)
adjust=[];evidence=[]
for i,r in enumerate(data['rows']):
 m=mask(Path('shuffle02')/f'card{i:03}.png');t=mask(r['exclude'])
 dist=cv2.distanceTransform((~m).astype('uint8'),cv2.DIST_L2,5)
 x,y,a=r['pose'];xyz=v[:,:2]@rotate(a/100).T+[x,y]
 shift=0.;contacts=[]
 for side in [-1,1]:
  oy,ox=np.where(t);use=((ox-np.mean(np.array(obs[i])[:,0]))*side>12)&(oy>obs[i][int(side>0)][1]-18)
  if not use.any() or dist[oy[use],ox[use]].min()>4:continue
  edge=xyz[(v[:,0]*side>0)&(v[:,1]>198)].round().astype(int)
  edge=edge[(edge[:,0]>=0)&(edge[:,0]<640)&(edge[:,1]>=0)&(edge[:,1]<466)]
  if not len(edge):continue
  gaps=[j for j in range(14) if m[edge[:,1]+j,edge[:,0]].any()]
  if gaps:shift=max(shift,gaps[0]+2 if gaps[0]>0 else 0);contacts.append([side,gaps[0]])
 adjust.append(shift);evidence.append(contacts)
for i,r in enumerate(data['rows']):
 step=max(adjust[i],.62*max(adjust[max(0,i-1):i+2]))
 r['pose'][1]+=step;new[i][:,1]+=step
write(d/'contacts.json',dict(adjust=adjust,evidence=evidence))
write(d/'rigid.json',dict(before=float(np.median(err(old))),after=float(np.median(err(new))),observed=np.array(obs).tolist(),rigid_tips=np.array(new).tolist(),depth_gap_min=.1))
write(d/'candidate.json',data);workflow.run(d)
