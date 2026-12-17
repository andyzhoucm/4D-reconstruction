from pathlib import Path
import json,time,shutil,subprocess
def read(p):return json.load(open(p))
def save(p,x):p.write_text(json.dumps(x,indent=2))
for k in ['0080','0078','0103']:
 d=Path(k).resolve();p=d.parent.parent;src=p/'stable01/v2'/k
 for f in ['select.json','decisions.jsonl','override.json']:
  if (src/f).exists():shutil.copy(src/f,d/f)
 n=len(read(d/'source.json')['files'])
 for _ in range(900):
  if len(list((d/'rgb').glob('*.png')))==n:break
  time.sleep(2)
 else:continue
 fs=sorted((d/'rgb').glob('*.png'));r=[dict(id=int(t.stem),rgb=str(t)) for t in fs]
 assert [x['id'] for x in r]==list(range(n))
 job=read(p/('new0103' if k=='0103' else k)/'seed.json')
 if k=='0080':job['boxes']=[read(p/'new0080/seed.json')['boxes'][0]]+job['boxes']
 job.update(seed=job['frames'][job['seed']]['id'],out=str(d),frames=r)
 save(d/'seed.json',job)
 print(k,n,job['seed'],flush=True)
 if not (d/'tracks.json').exists():
  with open(d/'sam.log','w') as log:subprocess.run(job['command']+[str(p/'tracker.py'),str(d/'seed.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
  for i,x in enumerate(r):x['masks']={str(j):str(d/f'{i}_{j+1}.png') for j in range(len(job['boxes']))}
  save(d/'tracks.json',r)
 print('done',k,flush=True)
