"""Resume from cached features and responses. Do not overwrite failed trials."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil,os,sys,json
import publish_batch as batch
import subject
root=batch.root
recovery=root/'recovery'
def setup(k):
 old=root/k/'trial';p=recovery/k;d=p/'trial'
 d.mkdir(parents=True)
 shutil.copy2(old.parent/'source.json',p/'source.json')
 for f in ['tracks.json','fusion.json','input_hashes.json','features.ready','targets.json','decisions.jsonl','focus.json']:
  shutil.copy2(old/f,d/f)
 for f in ['flow','depth','frames']:
  (d/f).symlink_to(old/f,target_is_directory=True)
 if (old/'verification.json').is_file():
  for f in ['movie.mp4','compare.mp4','verification.json','metrics.json','activity.json','subject.json','camera.json']:
   os.link(old/f,d/f)
  for f in ['mesh','maps','baseline']:
   (d/f).symlink_to(old/f,target_is_directory=True)
 else:
  assert subject.cached(d,batch.targets[k]) is not None
  subject.run(d)
 (d/'STATUS').write_text('diagnostic')
 return p

def resume(k):
 try:
  p=setup(k)
  batch.stage(root/k,'recovering')
  result=batch.render(p)
  batch.stage(root/k,'complete' if result else 'failed')
  print(k,result,flush=True)
  return result
 except Exception:
  batch.failed(recovery/k)
  batch.stage(root/k,'failed')
  return False

if __name__=='__main__':
 recovery.mkdir()
 (root/'STATE').write_text('running\n')
 keys=sorted(batch.names,key=lambda k:len(json.loads((root/k/'source.json').read_text())['files']))
 with ThreadPoolExecutor(2) as pool:
  results=list(pool.map(resume,keys))
 (root/'STATE').write_text('complete\n' if all(results) else 'incomplete\n')
