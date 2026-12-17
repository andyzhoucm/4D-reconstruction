from layers import *
import manifold3d as ma,trimesh
from scipy.spatial import cKDTree
d,rows=start('0080');p=read(d/'input_pose.json');res=read(d/'pose.json')['residual']
def asset(j):
 z=np.load(d/f'part{j}.npz')
 t=trimesh.Trimesh(z['v'],z['f'],process=False);t.fix_normals()
 assert t.is_volume
 return t.vertices.copy(),np.asarray(t.faces),z['c']
# Include the near-white flesh along the top. Dark tip is traced on RGB frame zero.
im=cv2.imread(rows[0]['rgb']);b,g,r=im.astype('f').transpose(2,0,1);y,x=np.indices(b.shape)
m=(r>83)&(r>b*1.03)&(g>b*1.015)&(x>237)&(x<334)&(y>242)&(y<341)
m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
cv2.fillPoly(m,[np.int32([[293,325],[305,326],[311,333],[301,338],[296,336]])],1)
ct=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
m=cv2.drawContours(np.zeros_like(m),[ct],0,1,-1)
v,f,c=trans(relief(im,m,12),p=[0,0,18])
raw=trimesh.Trimesh(v,f,process=False);raw.fix_normals();raw.remove_unreferenced_vertices()
v=raw.vertices.copy();f=np.asarray(raw.faces);c=im[v[:,1].astype(int),v[:,0].astype(int)].astype(float)
c[v[:,2]>18]*=.82
assert raw.is_volume
knife=asset(8)
# Coordinates (u,v,s). Constant s is a transverse blade plane. The camera sees
# z=s+0.55*(v-280). The fruit curves away from the camera at the stem.
v[:,2]=v[:,2]-18+1.45*(281-v[:,1])+1.4*np.maximum(302-v[:,0],0)
tree=cKDTree(v)
obj=ma.Manifold(ma.Mesh(np.ascontiguousarray(v,'f'),np.ascontiguousarray(f,'uint32')))
H=.49
def cutter(s,y):
 return ma.Manifold.cube((200,y-160,2*H)).translate((180,160,s-H))
def ease(i,a,b):
 t=np.clip((i-a)/(b-a),0,1);return t*t*(3-2*t)
def cutplane(i):return 62*ease(i,155,185)
def common_pose(i):
 dx,dy,a=res[i];pivot=np.array([289,286,0]);A=yaw(a)
 return A,pivot-A@pivot+[dx,dy,0]
def camera(g,i):
 v,f,c=g;q=v.copy();q[:,2]+=.55*(q[:,1]-280)
 return trans((q,f,c),*common_pose(i))
def piece(g,i,name):
 v,f,c=g
 if name=='tip':
  return trans(g,p=[*p['tip'][i],-2*ease(i,72,104)])
 if name=='mid':v=v+[*p['middle'][i],0]
 if name in ['rear','mid','stem']:
  A=yaw(p['spin'][i]);x=np.array([243,255,0])
  return trans((v,f,c),A,x-A@x+[*p['rear'][i],0])
 return g
def tool(i):
 x,y,a=p['knife'][i];A,t=common_pose(i)
 q=knife[0]@yaw(a+4.899674).T+[x,y,0]
 q=(q-t)@A
 # Thin blade in transverse coordinates.
 q[:,2]=cutplane(i)+q[:,2]*.207
 if i>=151:
  # Fit blade in the moving rear segment frame.
  A=yaw(p['spin'][i]);x0=np.array([243,255,0])
  q=(q-x0-[*p['rear'][i],0])@A+x0
 edge=q[:,1].max()
 if i<155:
  target=min(edge+9*ease(i,36,54)*(1-ease(i,54,66)),(272+15*ease(i,11,53))) if i<54 else max(edge,291.5) if i<=64 else edge
  if i==54:target=291.5
 else:
  target=min(edge+14*ease(i,191,208),267.5) if i<208 else max(275.5,edge) if i<=220 else edge+10*(1-ease(i,220,255))
 # Lift clear when moving across to the second cutting plane.
 target=min(target,248) if 151<=i<=189 else target
 if i<11:target=min(target,271)
 if i>=190 and i<208:target=min(target,251+16*ease(i,190,207))
 q[:,1]+=target-edge
 g=q,knife[1],knife[2]
 return (piece(g,i,'rear') if i>=151 else g),target
edges=np.array([tool(i)[1] for i in range(313)])
def geometry(i):
 # Persistent kerf in fruit coordinates. Only the swept depth is removed.
 a=max(edges[11:min(i+1,55)],default=220)+.08
 b=max(edges[185:i+1],default=200)+.08
 if i>=54:a=365
 if i>=208:b=365
 solid=obj-cutter(0,a) if a>270 else obj
 if b>=254:solid=solid-cutter(62,b)
 parts=[];quality=[]
 for chunk in solid.decompose():
  m=chunk.to_mesh64();u=np.asarray(m.vert_properties)[:,:3];tri=np.asarray(m.tri_verts)
  dist,j=tree.query(u);color=c[j].copy()
  cap=(np.abs(np.abs(u[:,2])-H)<1e-4)|(np.abs(np.abs(u[:,2]-62)-H)<1e-4)
  color[cap]=[141,210,230]
  name='whole' if i<54 else 'tip' if u[:,2].max()<0 else 'rear' if i<208 else 'stem' if u[:,2].min()>62 else 'mid'
  g=piece((u,tri,color),i,name);parts.append(camera(g,i))
  quality.append([name,float(chunk.volume()),int(chunk.genus())])
 blade,_=tool(i);parts.append(camera(blade,i))
 return parts,quality
def render(i,smoke=False):
 g,quality=geometry(i)
 _,_,zb=raster(g[:-1]);_,_,zk=raster(g[-1:]);im,ids,z=raster(g)
 m=np.isfinite(zb);k=np.isfinite(zk);over=m&k;hidden=over&(zk>zb);holes=(m|k)&(ids==0)
 assert not holes.any() and np.allclose(z,np.minimum(zb,zk),atol=.0001)
 dest=d/('smoke' if smoke else 'maps')/f'{i:04}'
 np.savez_compressed(dest,depth=z,banana=m,knife=k,banana_z=zb,knife_z=zk,hidden=hidden,holes=holes,ids=ids)
 diag=im.copy();diag[hidden]=[80,200,60];diag[holes]=[0,0,255];cv2.imwrite(str(dest)+'.png',diag)
 if not smoke:
  np.savez(d/'geometry'/f'{i:04}.npz',**{f'{key}{j}':val for j,o in enumerate(g) for key,val in zip('vf',o[:2])})
  views=[draw(g,(ang,10),(640,480),center=[365,259,0],scale=1.4,aa=2)[0] for ang in [28,-28]]
  wf.panel(i,[cv2.imread(rows[i]['rgb']),im,*views],['RGB','Depth composite','Oblique A','Oblique B'],'0080 / measured motion and kerf')
 return dict(frame=i,overlap=int(over.sum()),hidden=int(hidden.sum()),holes=int(holes.sum()),parts=quality,volume_fraction=sum(x[1] for x in quality)/obj.volume(),edge=edges[i],plane=cutplane(i))
for sub in ['smoke','geometry']:(d/sub).mkdir(exist_ok=True)
if __name__=='__main__':
 if 'full' in sys.argv:
  smoke=read(d/'smoke.json')
  assert all(0<q['hidden']<q['overlap'] for q in smoke if q['frame'] in [54,208])
  run(d,render,313)
 else:
  test=[render(i,True) for i in [0,30,50,53,54,75,115,155,195,207,208,226,270]]
  write(d/'smoke.json',test);print([(x['frame'],x['hidden'],x['overlap'],len(x['parts'])) for x in test])
