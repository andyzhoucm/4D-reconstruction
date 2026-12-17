from memorymovie import *
import workflow as wf
from multiprocessing import Pool
import json
cv2.setNumThreads(1)
def raster(parts,a=(0,0),center=(320,240,0),scale=1,size=(640,480)):
 w,h=size
 R=Rotation.from_euler('yx',a,degrees=True).as_matrix()
 z=np.full((h,w),np.inf,'f');ids=np.zeros((h,w),'uint8');im=np.full((h,w,3),238,'uint8')
 for j,(v,f,c) in enumerate(parts):
  q=(v-center)@R.T;q[:,:2]=q[:,:2]*scale+[w/2,h/2]
  u=np.ascontiguousarray(np.c_[q,c],'f');t=np.ascontiguousarray(f,'i')
  fn(w,h,len(t),*[ct.c_void_p(x.ctypes.data) for x in (u,t,z,im,ids)],j+1)
 return im,ids,z
def start(k):
 d=wf.d=Path(k);rows=wf.rows=read(d/'tracks.json')
 for sub in ['render','maps']:(d/sub).mkdir(exist_ok=True)
 return d,rows
def run(d,fun,n):
 with Pool(8) as pool:metrics=pool.map(fun,range(n))
 write(d/'metrics.json',metrics)
 subprocess.run(['ffmpeg','-v','error','-framerate','12','-i',str(d/'render/%04d.jpg'),'-c:v','libx264','-preset','veryfast','-threads','8','-crf','15','-pix_fmt','yuv420p',str(d/'movie.mp4')],check=True)
def shell(m,z,im,back,th):
 # One quadrilateral per supported pixel. Adjacent pixels share corner vertices.
 y,x=np.where(m);w=m.shape[1]+1
 cells=(y*w+x)[:,None]+[0,w,w+1,1]
 ix,inv=np.unique(cells,return_inverse=True);q=inv.reshape(-1,4)
 def corners(a):
  t=np.pad(a*m,((1,1),(1,1)))
  return (t[1:,1:]+t[:-1,1:]+t[1:,:-1]+t[:-1,:-1]).ravel()[ix]
 count=corners(np.ones_like(z,'f'))
 v=np.c_[ix%w-.5,ix//w-.5,corners(z)/count]
 def color(a):return np.stack([corners(b.astype('f'))/count for b in a.transpose(2,0,1)],1)
 f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
 a=np.pad(m,1)
 edges=np.vstack([q[~t[m]][:,[j,(j+1)%4]] for j,t in enumerate([a[1:-1,:-2],a[2:,1:-1],a[1:-1,2:],a[:-2,1:-1]])])
 u,b=edges.T;n=len(v);vb=v.copy();vb[:,2]+=th if np.isscalar(th) else corners(th)/count;c=color(im);cb=color(back)*.84
 walls=np.vstack([np.c_[b,u,u+n],np.c_[b,u+n,b+n]])
 return [(v,f,c),(vb,f[:,::-1],cb),(np.vstack([v,vb]),walls,np.vstack([c,cb]))]
