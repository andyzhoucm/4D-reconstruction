import json,hashlib
from pathlib import Path
def read(p):return json.loads(p.read_text())
results={}
for name in '0080 0057 0094 shuffle03 slot/0080 solid/0080 release/0080 release/0094 withdraw/0080 elastic/0080 fruit2/0094 bag2/0057 cards2/shuffle03'.split():
 d=Path(name);key=d.name
 n={'0080':313,'0057':151,'shuffle03':217,'0094':178}[key]
 v=read(d/'verification.json');m=read(d/'metrics.json')
 assert v['movie']==v['compare']==len(m)==n and v['ids_equal']
 assert (d/'decisions.jsonl').stat().st_size>0
 r=dict(state=(d/'STATUS').read_text().strip(),frames=n,seconds=round(n/12,3),fps=12,comparison=v)
 if key=='0080':
  r.update(occluded_frames=sum(x['hidden']>0 for x in m),holes=sum(x['holes'] for x in m),bvh_hit_pairs=len(read(d/'collision.json')['hits']),cuts=[m[54],m[208]])
  if (d/'surface_topology.json').exists():
   vols=[sum(p[3] for p in a[:-1]) for a in read(d/'surface_topology.json')]
   r.update(min_volume_ratio=min(vols)/vols[0],unresolved_after_refinement=len(read(d/'refined.json')))
 elif key=='0094':
  r.update(visible_53_80=sum(x['visible'] for x in m[53:81]),visible_81=m[81]['visible'])
  if (d/'collision.json').exists():
   c=read(d/'collision.json');r.update(bvh_hits=sum(x['bvh_hits'] for x in c),min_swept_gap=min(x['swept_bound'] for x in c))
  if (d/'checks.json').exists():
   c=read(d/'checks.json');r.update(depth_errors=sum(x[1] for x in c),missing_board=sum(x[2] for x in c))
 else:
  r.update(uncovered=sum(x['uncovered'] for x in m),min_back=min(x.get('back_visible',0) for x in m),focus=[m[j] for j in ([79] if key=='0057' else [22,51,71,133])])
 for media in ['movie','compare']:
  r[media+'_sha256']=hashlib.sha256((d/(media+'.mp4')).read_bytes()).hexdigest()
 results[name]=r
 print(name,r['state'],r.get('min_back',''),r.get('min_volume_ratio',''))
Path('summary.json').write_text(json.dumps(results,indent=2))
