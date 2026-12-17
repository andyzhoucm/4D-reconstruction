from layers import *
import shutil
d=Path('shuffle03');data=read(d/'candidate.json')
for row in data['rows']:
 for k in ['rgb','mask_depth','exclude']:
  p=Path(row[k]);q=d/k/p.name;q.parent.mkdir(exist_ok=True);shutil.copy2(p,q);row[k]=str(q.resolve())
shutil.copy2(data['assets'][0],d/'tool.npz');data['assets']=[str(d/'tool.npz')]
write(d/'local.json',data)
