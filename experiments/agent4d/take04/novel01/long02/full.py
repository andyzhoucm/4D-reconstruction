from sample_new import *
import threading,shutil,cv2,numpy as np
local=threading.local()
def fetch(x):
 f=Path(x['path']);d=Path(f.parent.name[:4])/'rgb';dest=d/f.name
 if not hasattr(local,'s'):local.s=requests.Session()
 for i in range(8):
  try:
   if dest.exists():data=dest.read_bytes()
   elif (root/f).exists():data=(root/f).read_bytes()
   else:
    r=local.s.get(hosts[i%2]+'/datasets/Lijiaxin0111/MVOIK-4D/resolve/'+sha+'/'+str(f),timeout=20);r.raise_for_status();data=r.content
   assert len(data)==x['size']
   if 'lfs' in x:assert hashlib.sha256(data).hexdigest()==x['lfs']['oid']
   else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==x['oid']
   if not dest.exists():dest.write_bytes(data)
   return
  except Exception as e:
   if i==7:print('failed',dest,type(e).__name__,flush=True)
def main():
 allfiles=[];sample=[]
 for name in ['0080_cut_banana_1','0078_pencilbox_open_1','0103_pump_blow_tissue_1']:
  d=Path(name[:4]);(d/'rgb').mkdir(parents=True,exist_ok=True)
  files=sorted([x for x in download('with_gt_memory/input/'+name,True) if x['path'].endswith('.png')],key=lambda x:x['path'])
  print(name,len(files),flush=True)
  (d/'source.json').write_text(json.dumps(dict(dataset='Lijiaxin0111/MVOIK-4D',revision=sha,files=files)))
  allfiles+=files;sample+=[files[i] for i in np.linspace(0,len(files)-1,12,dtype=int)]
 with cf.ThreadPoolExecutor(24) as pool:
  list(pool.map(fetch,sample))
  print('samples done',flush=True)
  for j,f in enumerate(pool.map(fetch,allfiles)):
   if j%100==0:print(j,flush=True)
 print('finished',flush=True)
if __name__=='__main__':main()
