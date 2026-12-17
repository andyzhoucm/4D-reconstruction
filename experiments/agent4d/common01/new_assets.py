from memorymovie import *
from agent.tools import Live
cfg=read('runs/server.json')
items=[]
for p in sys.argv[1:]:
 d=Path(p).resolve();focus=read(d/'focus.json');r=read(d/'tracks.json')[focus['frame']]
 if focus['motion']=='RIGID':
  for k,m in r['masks'].items():
   out=d/f'raw{k}.npz'
   if not out.exists():items.append(dict(rgb=r['rgb'],mask=m,seed=0,path=str(out)))
if items:
 task=R/('batch'+str(len(list(R.glob('batch*')))));task.mkdir()
 write(task/'job.json',dict(repo=cfg['sam_repo'],pipeline=cfg['pipeline'],items=items))
 Live(cfg).invoke(task,'sam',[Path.cwd()/'agent/sam_worker.py',task/'job.json'])