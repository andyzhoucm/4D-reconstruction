from pathlib import Path
import hashlib,json,sys
def read(p):return json.loads(p.read_text())
summary={}
for name in sys.argv[1:]:
 d=Path(name);k=d.name;n={'0080':313,'0057':151,'shuffle03':217}[k]
 v=read(d/'verification.json');metrics=read(d/'metrics.json')
 assert n==len(metrics)==v['movie']==v['compare'] and v['ids_equal']
 assert (d/'decisions.jsonl').stat().st_size>0
 item=dict(status=(d/'STATUS').read_text().strip(),frames=n,fps=12,compare_stride=v['stride'],same_ids=True)
 for media in ['movie','compare']:item[media]=hashlib.sha256((d/(media+'.mp4')).read_bytes()).hexdigest()
 if (d/'validation.json').exists():
  a=read(d/'validation.json');a.pop('per_frame',None);item['checks']=a
 if k=='0080':
  item.update(holes=sum(m['holes'] for m in metrics),min_volume_fraction=min(m['volume_fraction'] for m in metrics),bvh_hits=len(read(d/'collision.json')['hits']),occlusion=[[i,metrics[i]['hidden'],metrics[i]['overlap']] for i in [54,208]])
 else:
  item.update(uncovered=sum(m['uncovered'] for m in metrics))
 summary[name]=item
Path('summary.json').write_text(json.dumps(summary,indent=2))
print(len(summary))
