from memorymovie import *
import hashlib
for d in sorted(Path('extra').iterdir()):
 b=Path((d/'baseline').read_text());rows=read(d/'tracks.json')
 assert [r['id'] for r in rows]==[r['id'] for r in read(b/'tracks.json')]
 c=cv2.VideoCapture(str(b/'movie.mp4'));n=len(rows)
 assert c.get(7)==2*n
 def images():
  for i in range(n):
   ok,a=c.read();assert ok and c.grab()
   im=cv2.imread(str(d/'render'/f'{i:04}.jpg'))
   h,w=im.shape[:2];joint=np.zeros((h+48,w*2,3),'uint8')
   for k,(pic,t) in enumerate([(a,'take03 / common01'),(im,'take04 / '+d.name+' / diagnostic')]):
    joint[48:,k*w:(k+1)*w]=pic
    cv2.putText(joint,t,(k*w+16,34),0,1,(230,225,140),2,cv2.LINE_AA)
   if i in [0,n//2,n-1]:cv2.imwrite(str(d/f'compare{i}.jpg'),joint)
   yield cv2.resize(joint,(1600,round((h+48)*400/w)*2),interpolation=cv2.INTER_AREA)
 movie(str(d/'compare'),images());c.release()
 report=dict(source_frames=n,source_first=rows[0]['id'],source_last=rows[-1]['id'],status='diagnostic',same_ids=True)
 for key in ['movie','compare']:
  f=d/(key+'.mp4');cap=cv2.VideoCapture(str(f));count=0
  while cap.grab():count+=1
  assert count==n;report[key]=dict(decoded=count,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
 write(d/'report.json',report);print(d,n,flush=True)
