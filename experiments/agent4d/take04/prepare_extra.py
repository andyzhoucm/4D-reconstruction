import json,pathlib,shutil
P=pathlib.Path
for key in ['0053','0077','0086','0090','holdout']:
 d=P('extra')/key;d.mkdir(exist_ok=True)
 c=next(P('../take03/contact02').glob(key+'*/'));b=P('../take03/common01')/c.name
 for name in ['tracks.json','focus.json','roles.json','ranking.json','retry.json','local.npz','raw1.npz','decisions.jsonl','feedback.json','source.json']:
  if (c/name).exists():shutil.copyfile(c/name,d/name)
 if key=='0090':
  shutil.copyfile(b/'raw0.npz',d/'raw0.npz')
  shutil.copyfile(c.parent/'opaque.json',d/'opaque.json')
  shutil.copyfile(c.parent/'decisions.jsonl',d/'decisions.jsonl')
 shutil.copyfile(b/'decisions.jsonl',d/'common_decisions.jsonl')
 shutil.copyfile(b/'tracks.json',d/'input.json')
 (d/'STATUS').write_text('diagnostic')
 (d/'baseline').write_text(str(b.resolve()))
