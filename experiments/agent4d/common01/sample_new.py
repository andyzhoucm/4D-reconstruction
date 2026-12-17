import requests,sys,hashlib,time,json,concurrent.futures as cf
from pathlib import Path
base=Path('/root/agent4d_data');root=base/'datasets'/'extra_samples';sha=json.load(open(base/'data.json'))['sha']
hosts=['https://hf-mirror.com','https://huggingface.co']
def download(path,listing=False):
 for j in range(4):
  url=hosts[j%2]+('/api' if listing else '')+'/datasets/Lijiaxin0111/MVOIK-4D/'+('tree' if listing else 'resolve')+'/'+sha+'/'+path
  try:
   r=requests.get(url,timeout=16);r.raise_for_status();return r.json() if listing else r.content
  except Exception as e:
   if j==3:raise RuntimeError((path,type(e).__name__))
def run(name):
 raw='with_gt_memory/input/'+name; m='with_gt_memory_mask/input/'+name
 files=sorted(download(raw,True),key=lambda x:x['path']);sub=download(m,True)
 sets=[[x for x in files if x['path'].endswith('.png')]]
 for d in sub:
  if d['type']=='directory':sets.append(download(d['path'],True))
 common=sorted(set.intersection(*[{Path(x['path']).name for x in group} for group in sets]))
 n=len(common);assert n>0 and len(sets)>1
 chosen=set(common[max(0,n//2-24):n//2+24])
 tasks=[x for group in sets for x in group if Path(x['path']).name in chosen]
 print(name,n,len(tasks),sum(x['size'] for x in tasks)//1000000,flush=True)
 def fetch(x):
  p=root/x['path'];p.parent.mkdir(exist_ok=True,parents=True)
  data=p.read_bytes() if p.is_file() else download(x['path'])
  assert len(data)==x['size']
  if 'lfs' in x:assert hashlib.sha256(data).hexdigest()==x['lfs']['oid']
  else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==x['oid']
  if not p.exists():p.write_bytes(data)
 with cf.ThreadPoolExecutor(10) as pool:list(pool.map(fetch,tasks))
 (root/raw/'source.json').write_text(json.dumps(dict(dataset='Lijiaxin0111/MVOIK-4D',revision=sha,files=tasks)))
 print('ready',name,flush=True)
for name in sys.argv[1:]:
 try:run(name)
 except Exception as e:print(name,str(e)[:130],flush=True)