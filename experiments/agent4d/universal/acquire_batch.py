from pathlib import Path
import requests,threading,hashlib,json,time,concurrent.futures as cf
state=threading.local()
revision='4cae844c58c61d8ace9a761c4bb4e60f0415b583'
repo='Lijiaxin0111/MVOIK-4D'
def get(path,listing=False,item=None):
 if not hasattr(state,'s'):state.s=requests.Session()
 for j in range(10):
  host=['https://hf-mirror.com','https://huggingface.co'][j%2]
  url=host+('/api' if listing else '')+'/datasets/'+repo+('/tree/' if listing else '/resolve/')+revision+'/'+path
  try:
   r=state.s.get(url+('?download=true' if j%4>=2 and not listing else ''),timeout=30);r.raise_for_status()
   if listing:return r.json()
   b=r.content;assert len(b)==item['size']
   if 'lfs' in item:assert hashlib.sha256(b).hexdigest()==item['lfs']['oid']
   else:assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==item['oid']
   return b
  except Exception:
   if j==9:raise
   time.sleep(min(j,4))
def fetch(pair):
 d,x=pair;p=d/'rgb'/Path(x['path']).name
 if not p.exists():
  b=get(x['path'],item=x);tmp=p.with_suffix('.tmp');tmp.write_bytes(b);tmp.replace(p)
def listing(name):
 d=Path(name[:4]);(d/'rgb').mkdir(exist_ok=True,parents=True)
 files=sorted([x for x in get('with_gt_memory/input/'+name,True) if x['path'].endswith('.png')],key=lambda x:x['path'])
 assert [int(Path(x['path']).stem) for x in files]==list(range(len(files))) and 3<=len(files)<1000
 (d/'source.json').write_text(json.dumps(dict(dataset=repo,revision=revision,files=files)))
 print(name,len(files),flush=True)
 return [(d,x) for x in files]
names=Path('sequences.txt').read_text().split()
with cf.ThreadPoolExecutor(18) as pool:
 tasks={name:pool.submit(listing,name) for name in names}
 groups={}
 for name,f in tasks.items():
  try:groups[name]=f.result()
  except Exception as e:Path(name[:4]+'/FAILED').write_text(str(type(e)))
 pilots=[group[i] for group in groups.values() for i in [0,len(group)//2,len(group)-1]]
 jobs={pair[1]['path']:pool.submit(fetch,pair) for pair in pilots}
 for name,group in groups.items():
  futures=[jobs.get(x['path']) or pool.submit(fetch,(d,x)) for d,x in group]
  try:
   for job in futures:job.result()
   Path(name[:4]+'/READY').touch()
  except Exception as e:Path(name[:4]+'/FAILED').write_text(str(type(e)))
Path('download.done').touch()
