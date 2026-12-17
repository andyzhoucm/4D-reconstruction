from pathlib import Path
s=Path('banana.py').read_text()
s=s.replace("if i<54:return [whole]","if i<54:return [whole]").replace("[*p['middle'][i],0]","np.r_[p['middle'][i],0]+[.18,0,0]").replace("[*p['tip'][i],0]","np.r_[p['tip'][i],0]+[0,.18,0]")
a=s.index('def render')
s=s[:a]+'''
def edges(f):
 e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
 _,ix,cnt=np.unique(np.sort(e,1),axis=0,return_index=True,return_counts=True)
 return e[ix[cnt==1]]
def slot(g,field):
 v,f,c=g;n=len(v)//2
 front=f[(f<n).all(1)]
 # Shared outer skin and two local inner faces. Close each exposed oriented edge.
 a,b,h=v[front[:1]][0]
 if np.cross(b-a,h-a)[2]>0:front=front[:,::-1]
 x,y=np.rint(v[front,:2].mean(1)).astype(int).T
 active=field[y,x]
 outer=edges(front);inside=edges(front[~active])
 def wall(e,j,k):
  a,b=e.T
  return np.vstack([np.c_[b+j,a+j,a+k],np.c_[b+j,a+k,b+k]])
 inner=v[:n].copy();inner[:,2]=15.35
 vv=np.vstack([v,inner,inner+[0,0,5.3]])
 faces=np.vstack([front,front[:,::-1]+n,front[active,::-1]+2*n,front[active]+3*n,
    wall(outer,0,2*n),wall(inside,2*n,3*n),wall(outer,3*n,n)])
 idx,inv=np.unique(faces,return_inverse=True)
 return vv[idx],inv.reshape(-1,3),np.vstack([c,c*.88])[idx]
def blade_at(i):
 x,y,a=p['knife'][i]
 return trans(blade,yaw(a+4.899674),[x,y,18])
(d/'geometry').mkdir(exist_ok=True)
''' + s[a:]
a=s.index(' x,y,angle=p');b=s.index(' g=fruit+',a)
s=s[:a]+''' knife=blade_at(i)
 _,_,zk=raster([knife]);k=np.isfinite(zk)
 field=cv2.dilate(k.astype('uint8'),np.ones((7,7),'uint8'))>0
 fruit=[slot(q,field) for q in fruit]
 _,_,zb=raster(fruit)
 m=np.isfinite(zb);over=m&k;dz=18.
 if not smoke:
  np.savez(d/'geometry'/f'{i:04}.npz',**{f'{name}{j}':val for j,q in enumerate(fruit+[knife]) for name,val in zip('vfc',q)})
''' +s[b:]
s=s.replace("if __name__=='__main__' and 'full' in sys.argv:run(d,render,313)","if 'full' in sys.argv:run(d,render,313)")
Path('slot/banana.py').write_text(s)
s=Path('bvh.py').read_text()
a=s.index('mesh=');b=s.index('hits=[]')
s=s[:a]+'''def pose(i):
 global mesh
 data=np.load(d/'geometry'/f'{i:04}.npz')
 keys=([3] if i<54 else [4,5] if i<208 else [6,7,5])+[8]
 mesh={k:dict(f=data['f%d'%j]) for j,k in enumerate(keys)}
 return {k:data['v%d'%j] for j,k in enumerate(keys)}
''' +s[b:]
Path('slot/bvh.py').write_text(s)
