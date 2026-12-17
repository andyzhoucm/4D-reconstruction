from banana import *
topo=read(d/'surface_topology.json');coll=read(d/'collision.json')
m=read(d/'metrics.json');check=read(d/'verification.json')
assert not coll['hits'] and len(m)==len(topo)==check['movie']==check['compare']==313 and check['ids_equal']
assert len(read(d/'pose.json')['raft'])==312
thickness=np.abs(knife[0][:,2]).max()*.207
assert thickness<H
out=[]
for i,(row,parts) in enumerate(zip(m,topo)):
 assert row['frame']==i and len(parts)==2+(i>=54)+(i>=208)
 assert all(w and n and count==1 and vol>0 for w,n,count,vol in parts)
 assert row['holes']==0 and row['volume_fraction']<=1+1.e-6
 if i:assert row['volume_fraction']<=m[i-1]['volume_fraction']+1.e-6
 if i<11:assert abs(1-row['volume_fraction'])<1.e-6
 with np.load(d/'maps'/f'{i:04}.npz') as a:
  h=a['banana']&a['knife']&(a['knife_z']>a['banana_z'])
  assert np.array_equal(h,a['hidden'])
  assert np.array_equal(a['ids']==len(parts),a['knife']&~h)
  assert np.allclose(a['depth'],np.minimum(a['knife_z'],a['banana_z']))
 with np.load(d/'geometry'/f'{i:04}.npz') as g:
  A,t=common_pose(i)
  for j,name in enumerate([x[0] for x in row['parts']]+['knife']):
   verts=(g['v%d'%j]-t)@A
   verts[:,2]-=.55*(verts[:,1]-280)
   s=verts[:,2]
   if name=='knife':
    assert np.max(abs(s-cutplane(i)))<=thickness+1.e-5
    if i>=151:
     B=yaw(p['spin'][i]);pivot=np.array([243,255,0])
     verts=(verts-pivot-[*p['rear'][i],0])@B+pivot
    assert abs(verts[:,1].max()-edges[i])<1.e-5
   if name=='tip':assert s.max()<=-H+1.e-5
   if name in ('rear','mid','stem'):assert s.min()>=H-1.e-5
   if name=='mid':assert s.max()<=62-H+1.e-5
   if name=='stem':assert s.min()>=62+H-1.e-5
 # Continuous model uses a common invertible camera shear and rigid pose per time.
 # Tool moves within the milled slot. During transfer its lower edge stays above fruit.
 if i<54:
  extent=max(edges[:i+1])+.08
  gap=min(H-thickness,extent-edges[i])
 elif 155<=i<=185:
  gap=min(v[:,1].min()-edges[i],H-thickness)
 elif 185<i<208:
  extent=max(edges[185:i+1])+.08
  gap=min(H-thickness,extent-edges[i])
 else:gap=H-thickness
 assert gap>0
 out.append([i,float(gap)])
# Between frames interpolate mounting transforms as rigid rotations and translations.
# Kerf is the running maximum of the linearly interpolated edge plus .08.
# At both event times the depth reaches beyond the last vertex in the active band.
for plane,end in [(0,54),(62,208)]:
 section=obj^cutter(plane,365)
 assert section.bounding_box()[4]<edges[end]
 assert 0<m[end]['hidden']<m[end]['overlap']
assert min(v[:,1])>max(edges[155:186])
write(d/'validation.json',dict(bvh=coll['tests'],hits=0,swept_intervals=312,cut_events=[54,208],min_bound=min(g for i,g in out),min_volume=min(x['volume_fraction'] for x in m),visibility_frames=313,per_frame=out))
print('verified',min(g for i,g in out),min(x['volume_fraction'] for x in m))
