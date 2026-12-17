from look import *
from agent.data import rgb
from policy import Policy
import json
from scipy.ndimage import median_filter
from scipy.linalg import solveh_banded
def smooth(x,weight=None,strength=6):
 # Solve a robust weighted least squares trajectory with acceleration cost, per object.
 x=np.array(x,float);n=len(x);w=np.ones(n) if weight is None else np.array(weight,float)
 v=median_filter(x,(3,1),mode='nearest')
 D=np.diff(np.eye(n),2,axis=0)
 for _ in range(4):
  err=np.linalg.norm(v-x,axis=1)
  s=w/np.maximum(1,err/4)
  m=np.diag(s+1e-6)+strength*(D.T@D)
  v=np.linalg.solve(m,s[:,None]*x)
 return v
def accel(p):
 return round(float(np.mean(np.linalg.norm(np.diff(p,2,axis=0),axis=-1))),3)
def recall():
 out=R/'recall';rows=read(L/'all0032/tracks.json');n=len(rows)
 raw=np.array([r['raw'] for r in read(L/'table/track.json')])
 cups=np.stack([smooth(x,strength=4) for x in raw.transpose(1,0,2)],axis=1)
 dims=[]
 for i in range(n):
  m=mask(out/str(int(i>n//2))/f'{min(i,n-1-i)}_1.png')
  dims.append(bbox(m)/3.)
 d=np.array(dims);sz=np.median(d[:6,2:],0);visible=(d[:,3]>.7*sz[1])&(d[:,2]>.65*sz[0])&(d[:,2]<1.32*sz[0])
 a=next(i for i in range(n) if not visible[i]);b=next(i for i in reversed(range(n)) if not visible[i])+1
 first=np.median(d[:a,:2],0);last=np.median(d[b:,:2],0)
 paths=[np.tile(first,(n,1))]+[np.c_[p[:,0],p[:,1]+(first[1]-p[a,1])] for p in cups.transpose(1,0,2)]
 scores=[np.round([np.linalg.norm(p[a]-first),np.linalg.norm(p[b]-last),np.linalg.norm(p[b]-last)+np.linalg.norm(p[a]-first)],1).tolist() for p in paths]
 pol=Policy(out,5)
 q=pol.ask('relink','Earlier hypothesis '+str(read(out/'event.json'))+'. Measure disappearance/reappearance near '+str([a,b])+', blue numbers not needed. Block image coordinates before and after '+str([first.round(1).tolist(),last.round(1).tolist()])+'. Candidate models [entry residual,exit residual,sum] pixels '+str(dict(zip(['STILL','FOLLOW_A','FOLLOW_B'],scores)))+'. A/B are persistent SAM tracks, not left/right. Resolve contradiction by matching reappearance, select hypothesis or UNKNOWN if identity unreliable. JSON {"policy":"STILL or FOLLOW_A or FOLLOW_B or UNKNOWN","reason":"..."}',[rgb(R/'cupmap.jpg')],lambda x:x['policy'] in ['STILL','FOLLOW_A','FOLLOW_B','UNKNOWN'])
 print(a,b,scores,q,flush=True)
 write(out/'hypotheses.json',dict(scores=scores,decision=q,first=a,end=b));assert q['policy']!='UNKNOWN'
 sel=['STILL','FOLLOW_A','FOLLOW_B'].index(q['policy'])
 target=d[:,:2].copy()
 # Offline endpoint correction while covered; do not follow the lifting cup vertically.
 path=paths[sel];tt=np.linspace(0,1,b-a)[:,None]
 target[a:b]=path[a:b]+(first-path[a])*(1-tt)+(last-path[b])*tt
 target[a:b,1]=(first[1]*(1-tt)+last[1]*tt).ravel()
 target=smooth(target,strength=5)
 graph=[]
 for i in range(n):
  hidden=a<=i<b
  graph.append(dict(frame=i,nodes=[dict(id='cup_'+str(j),xy=x.tolist(),state='tracked') for j,x in enumerate(cups[i])]+[dict(id='block',xy=target[i].tolist(),state='inferred' if hidden else 'observed',raw_mask=bool(visible[i]))],edges=[dict(subject='block',relation='occluded_by',object='cup_'+str(sel-1),evidence='offline hypothesis')] if hidden and sel else []))
 write(R/'cups.json',graph)
 write(R/'stability.json',dict(cups=[dict(before=accel(raw[:,j]),after=accel(cups[:,j]),shift=float(np.linalg.norm(raw[:,j]-cups[:,j],axis=1).mean())) for j in range(2)]))
if __name__=='__main__':recall()