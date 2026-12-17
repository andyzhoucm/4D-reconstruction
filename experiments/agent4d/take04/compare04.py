import cv2,json,sys,numpy as np,hashlib,subprocess
from pathlib import Path
from memorymovie import movie
cv2.setNumThreads(1)
def load(p):return json.loads(p.read_text())
for name in sys.argv[1:]:
 s='cups' if name.startswith('cups') else 'shuffle' if name.startswith('shuffle') else name
 d=Path(name);r=Path('replay01')/s;base=Path('../take03/common01')/s
 assert (base/'metrics.json').read_bytes()==(r/'metrics.json').read_bytes()
 assert (base/'movie.mp4').read_bytes()==(r/'movie.mp4').read_bytes()
 x=np.array(load(d/'metrics.json'));y=np.array(load(base/'metrics.json'))
 n=len(y);assert np.array_equal(x[:,0],y[:,0]) and len(x)==n
 def frames():
  for i in range(n):
   ims=[cv2.imread(str(q/'render'/f'{i:04}.jpg')) for q in (r,d)]
   h,w=ims[0].shape[:2];im=np.zeros((h+48,w*2,3),'uint8')
   for k,(a,t) in enumerate(zip(ims,['take03  /  common01','take04  /  '+name+'  /  '+(d/'STATUS').read_text().split(':')[0].strip()])):
    im[48:,w*k:w*(k+1)]=a;cv2.putText(im,t,(w*k+15,34),0,1,(240,220,130),2,cv2.LINE_AA)
   if i in {'blocks':[0,175,212,264,278],'cups':[0,27,31,37,60,120,162,190],'shuffle':[0,48,80,108,150,180,216]}[s]:cv2.imwrite(str(d/f'compare{i}.jpg'),im)
   yield cv2.resize(im,(1600,round((h+48)*400/w)*2),interpolation=cv2.INTER_AREA)
 movie(str(d/'compare'),frames())
 report=dict(source_frames=n,status=(d/'STATUS').read_text().strip(),baseline=str(base),same_ids=True)
 for key in ['movie','compare']:
  file=d/(key+'.mp4')
  cap=cv2.VideoCapture(str(file));cnt=0
  while cap.grab():cnt+=1
  assert cnt==n
  report[key]=dict(decoded=cnt,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
 if s=='cups':
  for tag,p,m in [('base',base,y),('test',d,x)]:
   X=np.asarray(load(p/'amodal.json'))
   report[tag]=dict(range_0_31=np.ptp(X[:32,2],axis=0).tolist(),max_visible_44_154=m[44:155,3].max(),iou=m[:,4].sum()/m[:,5].sum())
 if s=='blocks':
  a=load(d/'audit.json');report.update(pairs=a['pairs'],minimum=a['min_separation'],swept=a['swept'],bvh_hits=sum(v[1] for v in a['BVH'].values()),unique_bvh=len(a['BVH']),near=a['near'],last=load(d/'solved.json')['frames'][-1])
 if s=='shuffle':
  report.update(protected_pixels_added=int(x[:,5].sum()),tool_fill_pixels=int(x[:,6].sum()),overrides='Retain independent bright cards per user. Reject REMOVE. Manual source polygons. Fixed tool mesh, z gap >=0.1 by construction; physical contact unverified.')
 (d/'report.json').write_text(json.dumps(report,indent=2))
 print(name,report.get('test','done'),flush=True)
