from pathlib import Path
s=Path('solid/banana.py').read_text().replace('def blade_at(i):','''def depth_at(i):
 # Retract through the far side after each push. Re-enter above the next cut.
 def ease(a,b):
  x=np.clip((i-a)/(b-a),0,1);return x*x*(3-2*x)
 return 18+16*(ease(73,98)-ease(176,199)+ease(228,254))
def blade_at(i):''').replace('[x,y,18]','[x,y,depth_at(i)]').replace('(0,0,15.4)','(0,0,depth_at(i)-2.6)').replace('dz=18.','dz=float(depth_at(i))')
Path('release/banana.py').write_text(s)
s=Path('berry.py').read_text().replace('v,f,c=surface();np.savez_compressed','''import trimesh
from scipy.spatial import cKDTree
v,f,c=surface()
body=trimesh.Trimesh(v,f,process=False);body.fix_normals(multibody=True)
unified=trimesh.boolean.union(body.split(),engine='manifold')
assert unified.is_volume and unified.body_count==1
c=c[cKDTree(v).query(unified.vertices)[1]]
v,f=np.asarray(unified.vertices),np.asarray(unified.faces)
np.savez_compressed''')
s=s.replace('safe=cv2.distanceTransform','''# Condition the final hidden swing on the measured exit boundary, without using hidden RGB.
  blend=np.clip((i-74)/6,0,1)
  pred[0]+=blend*blend*(3-2*blend)*(measure[81,0]-45-pred[0])
  safe=cv2.distanceTransform''')
s=s.replace('return dict(frame=i,visible=',"""return dict(frame=i,board_depth=float(depth),board_top=int(np.where(plate)[0].min()),fruit_bottom=float(body[0][:,1].max()),visible=""")
Path('release/berry.py').write_text(s)
