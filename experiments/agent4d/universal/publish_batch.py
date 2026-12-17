"""Batch entry point. Only full decoded source + multiview movies are published."""
import os,json,sys,time,subprocess,hashlib,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
root=Path(sys.argv[1]).resolve()
code=Path(__file__).resolve().parent
targets=json.loads((root/'targets.json').read_text())
names={x[:4]:x for x in (root/'sequences.txt').read_text().split()}
assert set(names)==set(targets)
py=sys.executable
out=root/'videos';out.mkdir(exist_ok=True)
def stage(p,state):
 (p/'progress.tmp').write_text(state+'\n');(p/'progress.tmp').replace(p/'progress')
def call(p,*args):
 with open(p/'pipeline.log','a') as log:
  subprocess.run(args,cwd=code,check=True,stdout=log,stderr=log)
def render(p):
 d=p/'trial';name=names[p.name]
 try:
  stage(p,'rendering')
  if not (d/'verification.json').exists():call(p,'bash','render.sh',str(d))
  read=lambda key:json.loads((d/(key+'.json')).read_text())
  verify=read('verification');n=len(json.loads((p/'source.json').read_text())['files'])
  assert verify['movie']==verify['compare']==n and verify['ids_equal']
  assert len(read('metrics'))==n and len(list((d/'maps').glob('*.npz')))==n
  video=d/'movie.mp4'
  cap=cv2.VideoCapture(str(video));assert cap.isOpened() and cap.get(5)==12
  for i in range(n):
   ok,img=cap.read();assert ok and img.shape[:2]==(960,1280)
  assert not cap.read()[0];cap.release()
  dest=out/(name+'.mp4')
  if not dest.exists():os.link(video,dest)
  elif not dest.samefile(video):raise FileExistsError(dest)
  stage(p,'auditing')
  call(p,py,'collision_screen.py',str(d))
  with ThreadPoolExecutor(4) as processes:
   list(processes.map(lambda i:call(p,os.environ['BLENDER_BIN'],'-b','-t','1','--python-exit-code','1','-P',str(code/'mesh_audit.py'),'--',str(d),str(i),'4'),range(4)))
  bvh=sum([read('bvh'+str(j)) for j in range(4)],[])
  assert sorted(x['frame'] for x in bvh)==list(range(n))
  if (any(x['hits'] for x in bvh) or read('screen')['summary']['penetrating_frames'] or
      any(not g for g in read('subject')['groups']) or any(x['missing'] or not x['retained'] for x in read('metrics'))):
   (d/'STATUS').write_text('rejected')
  with open(p/'SHA256SUMS','w') as f:
   for x in sorted(p.rglob('*')):
    if x.is_file() and x.name not in ('progress','SHA256SUMS','pipeline.log'):
     with x.open('rb') as src:
      h=hashlib.sha256()
      for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk)
     print(h.hexdigest(),str(x.relative_to(p)),sep='  ',file=f)
  stage(p,'complete')
  return True
 except Exception:return failed(p)
def failed(p):
 (p/'error.txt').write_text(traceback.format_exc())
 (p/('trial/STATUS' if (p/'trial').exists() else 'STATUS')).write_text('rejected')
 stage(p,'failed')
 return False
def main():
 (root/'STATE').write_text('running\n')
 pending=list(names);jobs=[];status=[]
 with ThreadPoolExecutor(1) as cpu:
  while pending:
   for k in pending[:]:
    p=root/k
    if not (p/'READY').exists() and not (root/'download.done').exists() and not (p/'FAILED').exists():continue
    pending.remove(k)
    try:
     assert (p/'READY').exists(),'download incomplete'
     stage(p,'tracking')
     call(p,'bash','features.sh',str(p/'rgb'),str(p/'trial'))
     (p/'trial/targets.json').write_text(json.dumps(targets[k]))
     stage(p,'queued')
     jobs.append(cpu.submit(render,p))
    except Exception:status.append(failed(p))
   if pending:time.sleep(4)
  status.extend(j.result() for j in jobs)
 (root/'STATE').write_text('complete\n' if all(status) and len(status)==len(names) else 'incomplete\n')
if __name__=='__main__':main()
