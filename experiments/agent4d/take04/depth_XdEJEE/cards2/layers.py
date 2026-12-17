from common import *
import json
cv2.setNumThreads(1)
def raster(parts,a=(0,0),center=(320,240,0),scale=1,size=(640,480)):
 w,h=size
 R=Rotation.from_euler('yx',a,degrees=True).as_matrix()
 z=np.full((h,w),np.inf,'f');ids=np.zeros((h,w),'uint8');im=np.full((h,w,3),184,'uint8')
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
