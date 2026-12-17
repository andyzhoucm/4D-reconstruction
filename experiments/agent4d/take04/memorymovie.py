from graph import *
from scipy.ndimage import gaussian_filter1d
import fit_track
def material(v,f,c,center,scale,angle):
 A=Rotation.from_euler('yx',angle,degrees=True).as_matrix()
 q=(v-center)@A.T;pix=q[:,:2]*scale
 dim=np.ceil(np.max(abs(pix),axis=0)*2+8).astype(int);w,h=dim
 z=np.full((h,w),1e8,'f');img=np.zeros((h,w,3),'uint8');idx=np.zeros((h,w),'uint8')
 u=np.ascontiguousarray(np.column_stack([pix+dim/2,q[:,2],c]),'f');f=np.ascontiguousarray(f,'i')
 fn(int(w),int(h),len(f),*[ct.c_void_p(a.ctypes.data) for a in (u,f,z,img,idx)],1)
 y,x=np.where(idx>0)
 return (A,x-w//2,y-h//2,z[y,x],img[y,x])
def scene(models,centers,scale,origin,wh,ghost=None):
 w,h=wh;z=np.full((h,w),1e8,'f');paint=np.full((h,w,3),245,'uint8')
 for i,ctr in enumerate(centers):
  if ctr is None:continue
  A,u,v,depth,c=models[i];q=(ctr-origin)@A.T
  x=u+round(w/2+q[0]*scale);y=v+round(h/2+q[1]*scale)
  mask=(x>=0)&(x<w)&(y>=0)&(y<h)
  x=x[mask];y=y[mask];d=depth[mask]+q[2];front=d<z[y,x]
  if ghost==i:
   paint[y,x]=(.24*c[mask]+.76*paint[y,x]).astype('uint8')
   continue
  z[y[front],x[front]]=d[front];paint[y[front],x[front]]=c[mask][front]
 return paint
def label(img,text,x,y,col=(229,221,210),s=.6):cv2.putText(img,text,(x,y),0,s,col,1,cv2.LINE_AA)
def movie(name,seq,fps=12):
 for j,img in enumerate(seq):
  if j==0:
   h,w=img.shape[:2]
   proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-vf','fps=12','-pix_fmt','yuv420p','-crf','15','-c:v','libx264',str(R/(name+'.mp4'))],stdin=subprocess.PIPE)
  proc.stdin.write(img.tobytes())
 proc.stdin.close();assert proc.wait()==0
def run():
 graph=read(R/'cups.json');rows=read(L/'all0032/tracks.json');a=read(R/'recall/hypotheses.json')
 size=(640,360);fit_track.size=size;cover=0 if a['decision']['policy']=='FOLLOW_A' else 1
 parts=[]
 for j in range(2):
  z=np.load(L/f'cups/obj{j}.npz');parts.append((z['v'],z['f'],z['c']))
 z=np.load(R/'recall/raw.npz');g=z['g'];v=z['v'];c=colors(v,g);v=move(v,fit(g[:,:3],z['camera']))
 sz=bbox(mask(R/'recall/0/0_1.png'))[2:]/3
 v-=v.mean(0);v*=3/F*np.mean(sz/np.ptp(v,0)[:2]);parts.append((v,z['f'],c))
 scale=382;origin=np.array([.23,.13,3.]);models=[]
 for aview in [(0,0),(34,18)]:
  models.append([material(v,f,c,(v.min(0)+v.max(0))/2,scale,aview) for v,f,c in parts])
 def frames():
  for j,e in enumerate(graph):
   hidden=e['nodes'][-1]['state']=='inferred'
   pts=np.array([n['xy'] for n in e['nodes']])
   # Fix scale through time. Maintain foreground/background order of the crossing tracks.
   xyz=np.c_[(pts-[320,180])*3/F,np.zeros(3)+3.]
   xyz[1-cover,2]+=.34
   xyz[-1,2]=xyz[cover,2]
   if hidden:
    s=min(1.,(j-a["first"])/10,(a["end"]-j)/10)
    seat=xyz[cover,1]+.5*(np.ptp(parts[cover][0][:,1])-np.ptp(parts[-1][0][:,1]))-.012
    xyz[-1,1]-=s*max(0,xyz[-1,1]-seat)
   e['centers']=xyz.tolist()
   img=np.full((820,1280,3),(43,29,16),'uint8')
   label(img,'AGENT4D    /    OBJECT MEMORY      F%03d'%j,18,32,(150,238,190),.8)
   txt='INFERRED   /   covered by '+chr(65+cover) if hidden else 'OBSERVED   /   re-identified' if j>=a['end'] else 'OBSERVED'
   label(img,'Block 01    '+txt,677,32,(85,193,255) if hidden else (150,238,190),.69)
   frame=cv2.resize(cv2.imread(rows[j]['rgb']),size,interpolation=cv2.INTER_AREA)
   for l,(x,y) in enumerate(pts[:2]):
    label(frame,chr(65+l),int(x)-5,int(y)-60,(40,200,255),.65)
   img[74:434,:640]=frame
   for ix,(u,v,title) in enumerate([(0,48,'Source  /  tracks A and B'),(640,48,'3D projection  /  fixed shapes'),(0,444,'3D oblique  /  inspection'),(640,444,'X-ray  /  occluder faded, estimated block position')]):
    label(img,title,u+10,v+16)
    if ix:
     view=scene(models[int(ix==2)],xyz,scale,origin,(634,336),cover if ix==3 else None)
     img[v+28:v+364,u+3:u+637]=view
   if j in [0,32,65,95,130,165,189]:cv2.imwrite(str(R/f'cup{j}.jpg'),img)
   yield img
 movie('cups',frames());write(R/'cups.json',graph)
if __name__=='__main__':run()