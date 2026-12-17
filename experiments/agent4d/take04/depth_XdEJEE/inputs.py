import json,shutil
from pathlib import Path
M=Path('../motion_uhRx1d')
for key in ['0080','0057','shuffle03','0094']:
 d=Path(key); d.mkdir()
 (d/'STATUS').write_text('diagnostic')
 for p in (M/key).iterdir():
  if p.suffix in ['.jsonl','.png','.npz','.npy'] or p.name in ['tracks.json','input.json','decision04.json','chosen.json','override.json','source.json','seed.json','focus.json','screen_override.json','route.json','boxes.npy','pose.json','rigid.json','motion.json','candidate.json']:
   shutil.copy2(p,d/p.name)
 if key=='shuffle03':continue
 for sub in ['depth','mattes','screen']:
  p=M/key/sub
  if p.exists() and sub!='screen':shutil.copytree(p,d/sub)
 rows=json.load(open(d/'tracks.json'))
 for row in rows:
  for obj,k in [(row,'rgb')]+[(row['masks'],k) for k in row['masks']]:
   p=Path(obj[k]);q=d/('rgb' if k=='rgb' else '')/p.name;q.parent.mkdir(exist_ok=True)
   if not q.exists():shutil.copy2(p,q)
   obj[k]=str(q.resolve())
 (d/'tracks.json').write_text(json.dumps(rows))
