from mathutils.bvhtree import BVHTree
from pathlib import Path
import numpy as np,json,itertools
d=Path('0080')
def read(key):return json.loads((d/(key+'.json')).read_text())
p=read('input_pose');motion=read('pose');stats=read('metrics')
mesh={k:dict(np.load(d/f'part{k}.npz')) for k in range(3,9)}
def rz(a):
 c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
 return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def pose(i):
 x,y,a=p['knife'][i];s={8:mesh[8]['v']@rz(a+4.899674).T+[x,y,stats[i]['insertion']]}
 if i<54:s[3]=mesh[3]['v']
 else:
  s[5]=mesh[5]['v']+[*p['tip'][i],0];pivot=np.array([243,255,0])
  for k in ([4] if i<208 else [6,7]):
   delta=p['middle'][i] if k==7 else [0,0]
   s[k]=(mesh[k]['v']-pivot+[*delta,0])@rz(p['spin'][i]).T+pivot+[*p['rear'][i],0]
 dx,dy,a=motion['residual'][i];pivot=np.array([289,286,0])
 for k in s:
  if k!=8:s[k]=(s[k]-pivot)@rz(a).T+pivot+[dx,dy,0]
 return s
hits=[];tests=0;possible=[]
for i in range(313):
 s=pose(i);trees={}
 def tree(k):
  if k not in trees:trees[k]=BVHTree.FromPolygons(s[k].tolist(),mesh[k]['f'].tolist(),all_triangles=True)
  return trees[k]
 for j,k in itertools.combinations(sorted(s),2):
  a,b=s[j],s[k]
  if i and j in prev and k in prev:
   x,y=np.vstack([a,prev[j]]),np.vstack([b,prev[k]])
   if np.maximum(x.min(0)-y.max(0),y.min(0)-x.max(0)).max()<=0:possible.append([i,j,k])
  if np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)).max()>0:continue
  tests+=1;h=tree(j).overlap(tree(k))
  if h:hits.append([i,j,k,len(h)])
 prev=s
r=dict(tests=tests,hits=hits,swept_bounds_unresolved=possible)
(d/'collision.json').write_text(json.dumps(r))
print(tests,len(hits),len(possible))
