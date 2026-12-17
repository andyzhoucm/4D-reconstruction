from pathlib import Path
import cv2,numpy as np,subprocess,json,hashlib,sys
cv2.setNumThreads(1)
def verify(p,n,rate,measure=False):
 cap=cv2.VideoCapture(str(p));count=0;pts=[];assert abs(cap.get(5)-rate)<.01
 while True:
  ok,im=cap.read()
  if not ok:break
  if measure:
   row=[]
   for x in (8,576):
    pix=im[516:930:2,x+3:x+557:2]
    a=cv2.inRange(pix,(224,224,224),(255,255,255));m=cv2.moments(255-a,True)
    assert m['m00']>20
    row.append([m['m10']*2/m['m00'],m['m01']*2/m['m00']])
   pts.append(row)
  count+=1
 cap.release();assert count==n,(p,n,count)
 res=dict(frames=count,rate=rate,seconds=count/rate,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 if measure:
  jitter=np.linalg.norm(np.diff(pts,n=2,axis=0),axis=-1)
  res.update(median=float(np.median(jitter)),p95=float(np.percentile(jitter,95)),peak_frame=int(np.unravel_index(jitter.argmax(),jitter.shape)[0])+1)
 return res
for k in sys.argv[1:]:
 d=Path(k);r=json.load(open(d/'tracks.json'));n=len(r)
 assert [x['id'] for x in r]==[x['frame'] for x in json.load(open(d/'metrics.json'))]==[x['id'] for x in json.load(open(d/'baseline/tracks.json'))]==list(range(n))
 def encode():
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(d/'baseline/movie.mp4'),'-i',str(d/'movie.mp4'),'-filter_complex',"""[0:v]select='not(mod(n,2))',setpts=N/(12*TB),drawbox=x=0:y=0:w=iw:h=38:c=0x17232b:t=fill,drawtext=text='TAKE 03    /    FULL RERUN     |     F%{n}':fontcolor=white:fontsize=22:x=14:y=7[a];[1:v]drawbox=x=0:y=0:w=iw:h=38:c=0x152b25:t=fill,drawtext=text='TAKE 04    /    TEMPORAL FIT     |     F%{n}':fontcolor=0xa6f5d3:fontsize=22:x=14:y=7[b];[a][b]hstack=inputs=2:shortest=1,scale=1600:660""",'-r','12','-frames:v',str(n),'-c:v','libx264','-preset','veryfast','-crf','15','-threads','6','-movflags','+faststart',str(d/'compare.mp4')],check=True)
 encode()
 M=dict(status='diagnostic',source_frames=n,ids=[0,n-1],same_frame_ids=True)
 for name,rate in [('movie',12),('compare',12),('baseline/movie',24)]:
  M[name]=verify(d/(name+'.mp4'),n*(rate//12),rate,name=='movie')
 print(k,M['movie'],flush=True)
 (d/'report.json').write_text(json.dumps(M,indent=2))
