from layers import *
import trimesh
d=Path('0094')
asset=np.load(d/'strawberry.npz');v,f,c=[asset[k] for k in 'vfc']
m=trimesh.Trimesh(v,f,process=False)
assert m.is_volume and m.body_count==1 and m.is_winding_consistent
rows=read(d/'pose.json')['frames'];metrics=read(d/'metrics.json');collision=read(d/'collision.json')
obs=np.load(d/'berry.npy')
report=read(d/'verification.json')
assert report['movie']==report['compare']==len(collision)==len(metrics)==len(rows)==178
assert report['ids_equal']
out=[]
for i,(p,q,r) in enumerate(zip(rows,metrics,collision)):
 assert p['frame']==q['frame']==r['frame']==i
 assert r['bvh_hits']==0 and r['swept_bound']>0
 if i:assert np.allclose(np.subtract(p['center'],rows[i-1]['center']),p['velocity'])
 A=yaw(np.degrees(p['angle']));assert np.allclose(A@A.T,np.eye(3))
 g=trans((v,f,c),A,[*p['center'],0])
 _,ids,z=raster([g])
 with np.load(d/'maps'/f'{i:04}.npz') as a:
  rendered=a['ids'];mask0=a['board'];depth=a['depth']
  assert np.isfinite(depth[rendered!=0]).all()
  expect=(ids>0)&(~mask0|(z<=q['board_depth']))
  err=int((expect!=(rendered==1)).sum())
  assert (rendered==1).sum()==q['visible']
  assert q['visible']==0 if 53<=i<=80 else (q['visible']>0 or obs[i,2]==0)
  assert p['inferred']==(53<=i<=80)
  out.append([i,err,int((mask0&(rendered==0)).sum()),float(r['swept_bound'])])
write(d/'checks.json',out)
print(np.sum(out,0),np.max(out,0),np.min(out,0))
