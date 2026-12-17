from pathlib import Path
s=Path('slot/banana.py').read_text()
a=s.index('def edges');b=s.index('def blade_at')
s=s[:a]+'''import trimesh,manifold3d as ma
from scipy.spatial import cKDTree
def repair(g):
 v,f,c=g
 m=trimesh.Trimesh(v,f,process=False);m.fix_normals()
 assert m.is_volume
 return v,np.asarray(m.faces),c
whole,rear,tip,stem,mid,blade=map(repair,[whole,rear,tip,stem,mid,blade])
def slot(g,cutter):
 v,f,c=g
 obj=ma.Manifold(ma.Mesh(np.ascontiguousarray(v,'f'),np.ascontiguousarray(f,'uint32')))
 cut=obj-cutter
 assert not cut.is_empty() and cut.status()==ma.Error.NoError
 out=cut.to_mesh64();u=np.asarray(out.vert_properties)[:,:3]
 dist,idx=cKDTree(v).query(u)
 color=c[idx].copy();color[dist>2]=[127,203,227]
 return u,np.asarray(out.tri_verts),color
''' +s[b:]
s=s.replace('field=cv2.dilate(k.astype(\'uint8\'),np.ones((7,7),\'uint8\'))>0',"""contour=cv2.convexHull(knife[0][:,:2].astype('f'),clockwise=False)[:,0]
 field=ma.CrossSection([contour]).offset(.45).extrude(5.2).translate((0,0,15.4))""")
Path('solid/banana.py').write_text(s)
