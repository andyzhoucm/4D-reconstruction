import trimesh,numpy as np,json
from multiprocessing import Pool
from pathlib import Path
d=Path('0080')
def check(i):
 z=np.load(d/'geometry'/f'{i:04}.npz');out=[]
 for j in range(len(z.files)//3):
  m=trimesh.Trimesh(z[f'v{j}'],z[f'f{j}'],process=False)
  m.remove_unreferenced_vertices()
  out.append([bool(m.is_watertight),bool(m.is_winding_consistent),int(m.body_count),round(float(m.volume),2)])
 return out
with Pool(8) as pool:q=pool.map(check,range(313))
(d/'surface_topology.json').write_text(json.dumps(q))
print([(i,a) for i,a in enumerate(q) if any(not w or not c or k!=1 for w,c,k,v in a[:-1])][:6],q[0][-1])
