from mathutils.bvhtree import BVHTree
from pathlib import Path
import numpy as np,json
d=Path('0094')
z=np.load(d/'strawberry.npz');v=z['v'];f=z['f'].tolist()
m=json.load(open(d/'metrics.json'));p=json.load(open(d/'pose.json'))['frames']
out=[];radius=np.linalg.norm(v,axis=1).max()
for i,row in enumerate(m):
 a=p[i]['angle'];c,s=np.cos(a),np.sin(a)
 u=v@np.array([[c,s,0],[-s,c,0],[0,0,1]])+[*p[i]['center'],0]
 # Conservative board enclosure, including every visible and occluded plate pixel.
 top=row['board_top']-1;depth=row['board_depth']
 board=[[0,top,depth],[640,top,depth],[640,480,depth],[0,480,depth]]
 hit=BVHTree.FromPolygons(u.tolist(),f,all_triangles=True).overlap(BVHTree.FromPolygons(board,[[0,1,2],[0,2,3]],all_triangles=True))
 gap=row['axis_gap']
 if i:
  prev=m[i-1];old=prev['board_depth']
  # Bound curvature relative to the interpolated chord for constant angular velocity.
  curvature=radius*(a-p[i-1]['angle'])**2/8
  gy=min(prev['board_top']-1,top)-max(row['fruit_bottom'],prev['fruit_bottom'])-curvature
  gz=max(min(old,depth)-v[:,2].max(),v[:,2].min()-max(old,depth))
  gap=max(gy,gz)
  if gap<=0:
   def bound(t):
    theta=p[i-1]['angle']*(1-t)+a*t
    y=v[:,0]*np.sin(theta)+v[:,1]*np.cos(theta)
    return (1-t)*p[i-1]['center'][1]+t*p[i]['center'][1]+y.max()
   times=np.linspace(0,1,33)
   g=[]
   for lo,hi in zip(times,times[1:]):
    dz=[old*(1-t)+depth*t for t in [lo,hi]]
    gy=min(prev['board_top']-1,top)-max(bound(lo),bound(hi))-curvature/1024
    g.append(max(gy,min(dz)-v[:,2].max(),v[:,2].min()-max(dz)))
   gap=min(g)
 out.append(dict(frame=i,bvh_hits=len(hit),swept_bound=float(gap)))
(d/'collision.json').write_text(json.dumps(out))
print(sum(x['bvh_hits'] for x in out),min(x['swept_bound'] for x in out))
