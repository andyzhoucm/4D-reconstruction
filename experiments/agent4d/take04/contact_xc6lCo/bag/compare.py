from layers import *
k=sys.argv[1];d=Path(k);sh=k=='shuffle03'
b=Path('../../../take03/common01/shuffle') if sh else Path('../../motion_uhRx1d')/k/'baseline'
rows=lambda p:read(p/('input.json' if sh else 'tracks.json'))
ids=lambda p:[r['id'] for r in (rows(p)['rows'] if sh else rows(p))]
n={'0080':313,'0057':151,'0094':178,'shuffle03':217}[k]
assert ids(d)==ids(b)==list(range(n))
assert [r['frame'] for r in read(d/'metrics.json')]==ids(d)
a=cv2.VideoCapture(str(b/'movie.mp4'));step=round(a.get(5)/12);assert step in (1,2) and a.get(7)==n*step
h=round(a.get(4)*480/a.get(3))*2
cmd=['ffmpeg','-v','error','-i',str(b/'movie.mp4'),'-i',str(d/'movie.mp4'),'-filter_complex',f"[0:v]select='not(mod(n,{step}))',setpts=N/(12*TB),scale=960:{h},drawbox=0:0:iw:33:0x182237:t=fill,drawtext=text='TAKE 03   /   F%{{n}}':x=10:y=5:fontsize=20:fontcolor=white[a];[1:v]scale=960:{h},drawbox=0:0:iw:33:0x15392e:t=fill,drawtext=text='TAKE 04   /   RECONSTRUCTION   /   F%{{n}}':x=10:y=5:fontsize=20:fontcolor=white[b];[a][b]hstack",'-r','12','-threads','8','-preset','veryfast','-crf','16',str(d/'compare.mp4')]
subprocess.run(cmd,check=True)
report=dict(baseline=str(b),stride=step,ids_equal=True)
for key in ['movie','compare']:
 cap=cv2.VideoCapture(str(d/(key+'.mp4')));assert cap.get(5)==12
 count=0
 while cap.read()[0]:count+=1
 assert count==n,count
 report[key]=count
write(d/'verification.json',report)
