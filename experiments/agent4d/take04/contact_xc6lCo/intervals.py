from layers import *
# A continuous family of tracked height fields. Extend each surface by its nearest
# occupied corner, interpolate corresponding heights, and interpolate silhouette
# signed distances. Back surface is a positive vertical offset at every time.
def field(i):
 with np.load(d/'maps'/f'{i:04}.npz') as a:
  m=a['retained'];z=a['surface_z'].astype(float)
 def corners(a):
  u=np.pad(a,1)
  return u[:-1,:-1]+u[:-1,1:]+u[1:,:-1]+u[1:,1:]
 count=corners(m.astype(float));ok=count>0
 q=corners(z*m)[ok]/count[ok]
 _,idx=cv2.distanceTransformWithLabels((~ok).astype('uint8'),2,5,labelType=cv2.DIST_LABEL_PIXEL)
 ext=q[idx-1]
 signed=cv2.distanceTransform(m.astype('uint8'),2,5)-cv2.distanceTransform((~m).astype('uint8'),2,5)
 return m,ext,signed
def between(a,b,t):
 return ((1-t)*a[2]+t*b[2])>=0,(1-t)*a[1]+t*b[1]
def interval(i):
 a=field(i);b=field(i+1);mid,z=between(a,b,.5)
 assert np.isfinite(z).all() and mid.any()
 lower=min(a[1].min(),b[1].min())
 # Gripper rotates around z and translates parallel to the image. All surface
 # triangles and moving boundaries stay above the minimum of the two fields.
 if cards:assert lower>-21.1
 forward,back=np.load(d/'flow'/f'{i:04}.npy').astype('f')
 def overlap(m,n,u):
  x,y,w,h=box
  flow=np.zeros_like(grid);flow[y:h,x:w]=u
  projected=cv2.remap(n.astype('uint8'),grid+flow,None,0)>0
  count,lab,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
  hits=np.bincount(lab[projected],minlength=count)[1:]
  return [int(stats[j,4]) for j in range(1,count) if hits[j-1]==0 and stats[j,1]+stats[j,3]<480]
 lost=overlap(a[0],b[0],forward);born=overlap(b[0],a[0],back)
 return dict(frame=i,unsupported=lost+born,grip_gap=float(lower+21.1) if cards else None,thickness=1.6 if cards else 5.)
grid=np.indices((480,640))[::-1].transpose(1,2,0).astype('f')
for path in sys.argv[1:]:
 d=Path(path);cards=d.name=='shuffle03';box=read(d/'flow/box.json')
 with Pool(6) as pool:r=pool.map(interval,range(len(read(d/'metrics.json'))-1))
 write(d/'intervals.json',r)
 print(path,len(r),[(x['frame'],x['unsupported']) for x in r if x['unsupported']][:25],flush=True)
