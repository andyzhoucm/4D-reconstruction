from verify import *
read=lambda f:json.loads(Path(f).read_text())
out={}
def add(k,path,r):
 d=Path(path)
 src='tracks.json' if (d/'tracks.json').exists() else 'input.json'
 rows=read(d/src)
 if isinstance(rows,dict):rows=rows['rows']
 files=[src,'metrics.json','decisions.jsonl','movie.mp4','compare.mp4','STATUS']
 if 'baseline/movie' in r:files+=['baseline/movie.mp4','baseline/tracks.json']
 files += [f for f in ['audit.json','pose.json','decision04.json','report.json','review.json','lock.json','clearance.json','contacts.json','rigid.json','original_input.json','common_decisions.jsonl'] if (d/f).exists()]
 v=out[k]=dict(path=path,status=r['status'],frames=len(rows),first=rows[0]['id'],last=rows[-1]['id'],input=src,sha256={f:digest(d/f) for f in files})
 for f in ['movie','compare','baseline/movie']:
  if f in r:assert r[f]['sha256']==v['sha256'][f+'.mp4'],(k,f)
 print(k,v['frames'],(d/'STATUS').read_text().strip(),len(read(d/'metrics.json')),flush=True)
 for key in ['baseline','pairs','minimum','swept','bvh_hits','unique_bvh','near','mean_mask_coverage','same_ids','same_frame_ids']:
  if key in r:v[key]=r[key]
 if 'baseline/movie' in r:
  v['temporal']={x:y for x,y in r['movie'].items() if x!='sha256'}
  v['mean_iou']=sum(m['iou'] for m in read(d/'metrics.json'))/len(rows)
for k,r in read('review_manifest.json').items():add(k,r['path'],r)
for k,r in read('novel01/manifest.json').items():
 if k in ('0074','0083'):add(k,'novel01/'+r['folder'],r)
for k in ['0080','0078','0103']:
 p='novel01/long02/'+k
 add(k,p,read(p+'/report.json'))
Path('LATEST/manifest.json').write_text(json.dumps(out,indent=2)+'\n')
check(Path.cwd(),out)
