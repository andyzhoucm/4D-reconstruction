from pathlib import Path
import sys,time,subprocess,json,shutil
P=Path.cwd();root=P.parent
for k in ['0080','0078','0103']:
 d=P/k;b=d/'baseline';b.mkdir(exist_ok=True)
 for i in range(800):
  if (d/'tracks.json').exists():break
  time.sleep(2)
 if not (d/'tracks.json').exists():continue
 rows=json.load(open(d/'tracks.json'))
 for r in rows:
  if k=='0080':r['masks'].pop('0')
 (b/'tracks.json').write_text(json.dumps(rows));shutil.copy(root/k/'focus.json',b/'focus.json')
 (b/'STATUS').write_text('diagnostic: take03 workflow, full-window tracks, shared long-sequence inputs')
 for cmd in [['/usr/local/miniconda3/envs/sam3d-objects/bin/python',str(root/'metric.py'),str(b)],[sys.executable,str(root/'workflow.py'),str(b)]]:
  print(k,cmd[1],flush=True)
  if subprocess.call(cmd):break
