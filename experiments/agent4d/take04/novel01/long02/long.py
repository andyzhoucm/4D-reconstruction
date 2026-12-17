from common import *
import common as lib
from scipy.interpolate import PchipInterpolator
from functools import partial
import json
def track(knots,sigma=1):
 a=np.array(knots);return gaussian_filter1d(PchipInterpolator(a[:,0],a[:,1:],axis=0)(np.arange(N)),sigma,axis=0,mode='nearest')
def part(n):
 q=np.load(R/'stable01/v2'/k/f'part{n}.npz');return tuple(q[x] for x in ['v','f','c'])
def banana():
 rear,tip,blade=[part(j) for j in range(3)]
 im=get(0);b,g,r=im.astype('f').transpose(2,0,1);y,x=np.indices(b.shape)
 m=(x>234)&(x<334)&(y>243)&(y<343)&(r>86)&(r>b*1.14)&(g>b*1.1)
 m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
 ctr=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0];m=cv2.drawContours(np.zeros_like(m),[max(ctr,key=cv2.contourArea)],0,1,-1)
 whole=trans(relief(im,m,12),p=[0,0,18]);save(3,whole)
 # Knife top edge measured away from occluded bottom. Fit blade tilt separately from handle occlusion.
 pts=[]
 for i in range(N):
  mm=masks(i)[0];x,y,w,h=cv2.boundingRect(mm.astype('uint8'))
  if not (180<w<285 and 140<y<285 and 189<x<380):pts.append([np.nan]*3);continue
  u=np.arange(x+6,x+122);v=np.argmax(mm[:,u],axis=0)
  ok=abs(v-np.median(v))<15
  if ok.sum()<70:pts.append([np.nan]*3);continue
  a,t=np.polyfit(u[ok]-x,v[ok],1);pts.append([x+4,t+4*a,np.rad2deg(np.arctan(a))])
 pts=np.array(pts);good=np.isfinite(pts[:,0]);assert good.mean()>.86
 pts=np.stack([np.interp(np.arange(N),np.where(good)[0],q[good]) for q in pts.T],1)
 sm=gaussian_filter1d(median_filter(pts,(3,1),mode='nearest'),1.28,axis=0,mode='nearest')
 # Reference piece at F162; after second cut only the stem remains behind the blade.
 mi=masks(162)[1];y,x=np.indices(mi.shape)
 stem=trans(relief(get(162),mi&(x<283),10),p=[0,0,18])
 mid=trans(relief(get(162),mi&(x>=283),11),p=[0,0,-18])
 save(4,stem);save(5,mid)
 offsets=track([[0,-7,-2],[48,-7,-2],[72,-5,-1],[91,0,0],[187,0,0],[230,10,0],[262,15,0],[312,11,0]],2.5)
 write(d/'pose.json',dict(knife=sm.tolist(),valid=good.tolist(),split_estimates=[54,208],piece_offset=offsets.tolist(),note='Source-guided split states; no material simulation'))
 def pose(i):
  x,y,a=sm[i];knife=trans(blade,yaw(a+4.899674),[x,y,0]);dx,dy=offsets[i]
  if i<54:return [whole,knife]
  if i<208:return [trans(rear,p=[dx,dy,0]),trans(tip,p=[min(dx,0),dy,0]),knife]
  return [stem,trans(mid,p=[dx,dy,0]),tip,knife]
 return pose
def render(i):
 g=pose(i);src=get(i)
 def view(a,sc,ctr):return draw(g,a,(640,480),center=ctr,scale=sc,aa=2)
 im,ids=view((0,0),1,[320,240,0])
 vs=[view(a,scale,center)[0] for a in [(28,12),(-28,12)]]
 wf.panel(i,[src,im,*vs],['RGB / source','Front / fitted geometry','Oblique +28 / fixed camera','Oblique -28 / fixed camera'],f'take04   /   full sequence    /   {k}   /   diagnostic')
 m=np.logical_or.reduce(masks(i));pr=ids[1::2,1::2]>0
 assert pr.sum()>800
 return dict(frame=rows[i]['id'],iou=float((m&pr).sum()/max(1,(m|pr).sum())),visible=int(pr.sum()))
def main(key):
 global k,d,N,rows,pose,center,scale
 k=key;d=wf.d=lib.d=S/k;rows=lib.rows=wf.rows=read(d/'tracks.json');N=len(rows)
 (d/'render').mkdir(exist_ok=True);(d/'STATUS').write_text('diagnostic')
 center,scale={'0080':([377,258,0],1.34),'0078':([275,132,0],2.4),'0103':([312,248,0],2.4)}[k]
 if k=='0080':pose=banana()
 elif k=='0078':pose=hinged()
 else:pose=bellows()
 with Pool(7) as p:res=p.map(render,range(N),chunksize=3)
 write(d/'metrics.json',res);print(k,N,np.mean([m['iou'] for m in res]),flush=True)
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','12','-i',str(d/'render/%04d.jpg'),'-c:v','libx264','-preset','fast','-crf','15','-threads','6','-pix_fmt','yuv420p','-movflags','+faststart',str(d/'movie.mp4')],check=True)
def hinged():
 p=read(R/'stable01/v2/0078/pose.json')['params'];L,W,H,oa,tilt=p[:5]
 body=tray(L,W,H);lid=tray(L,W,5,True)
 item=tray(23,16,8);item=trans(item,p=[15,-1,0]);item=(*item[:2],np.broadcast_to([206,132,48],item[2].shape))
 pen=tray(79,5,4);pen=trans(pen,p=[-4,3,-10]);pen=(*pen[:2],np.broadcast_to([180,182,182],pen[2].shape))
 hinges=[]
 for x in [-41,41]:
  t=np.linspace(0,2*np.pi,32,endpoint=False)
  hinges.append(rings([np.c_[np.full(len(t),x+u),-1.4+2.05*np.cos(t),W/2+1+2.05*np.sin(t)] for u in [-7,7]],np.outer(.85-.2*np.cos(t),[168,175,182])))
 pivot=np.array([0,-1.4,W/2+1]);lid=trans(lid,p=[0,0,W/2])
 body=stack([body,item,pen]+hinges)
 ang=np.load(d/'yaw.npy');t=np.arange(N);ang=np.interp(t,t[np.isfinite(ang)],ang[np.isfinite(ang)])
 ang=gaussian_filter1d(median_filter(ang,5),2.2)
 # Anchor lid angle at observed opening/closing events. Entire sequence uses one axis.
 opening=track([[0,72],[4,72],[10,143],[14,154],[26,155],[31,145],[38,75],[44,71],[54,71],[60,90],[66,146],[74,150],[80,146],[86,105],[92,72],[165,71],[310,71],[389,71],[397,79],[406,114],[412,128],[420,125],[429,133],[434,127],[442,79],[447,69],[463,69]],1.4)[:,0]
 A=pitch(tilt)@Rotation.from_euler('y',-ang,degrees=True).as_matrix()
 B=Rotation.from_euler('x',opening,degrees=True).as_matrix()
 centers=[];boxes=np.load(d/'boxes.npy')
 for i in range(N):
  j=int(i>=248)
  v=body[0] if j==0 else lid[0]@B[i].T+pivot
  q=(v@A[i].T)[:,:2];x,y,w,h=boxes[i,j]
  centers.append([x+w/2,y+h/2]-(q.min(0)+q.max(0))/2)
 centers=gaussian_filter1d(median_filter(centers,(5,1)),3.1,axis=0)
 # Stabilize under partial occlusion by hands and when changing reference parts.
 for i in range(N):centers[i]=np.clip(centers[i],[257,125],[287,148])
 centers=gaussian_filter1d(centers,2.1,axis=0)
 xyz=np.c_[centers,np.zeros(N)]
 lib.rows=[rows[208]]
 body=texture(body,A[208],xyz[208]);lid=texture(lid,A[208]@B[208],xyz[208]+A[208]@pivot)
 lib.rows=rows
 save(0,body);save(1,lid)
 write(d/'pose.json',dict(yaw=ang.tolist(),lid_rotation=opening.tolist(),center=centers.tolist(),pitch=tilt,hinge=pivot.tolist(),notes='Fixed hinge. Angle keyframes estimated from source, yaw from tracked principal axis.'))
 def pose(i):return [trans(body,A[i],xyz[i]),trans(lid,A[i]@B[i],xyz[i]+A[i]@pivot)]
 return pose
def bellows():
 v,f,c=part(0)
 # Same ripple mesh throughout. Crown and flange stay rigid, pleats compress about anchored foot.
 b=np.load(d/'boxes.npy')[:,0].astype(float);t=np.arange(N)
 x=gaussian_filter1d(median_filter(b[:,0]+b[:,2]*.5,7),3.4)
 bottom=gaussian_filter1d(median_filter(b[:,1]+b[:,3],9),4)
 height=gaussian_filter1d(b[:,3],.77,mode='nearest')
 rest=np.interp(t,[0,90,170,230,422],[98,98,101,102,102])
 compression=np.clip((rest-height)/.91,0,43)
 compression[(t>47)&(t<333)]=0
 # Nozzle angle estimated from observed turntable positions.
 theta=track([[0,-6],[90,-6],[108,17],[124,45],[144,80],[160,105],[180,132],[203,163],[230,184],[422,184]],2.8)[:,0]
 a=np.linspace(0,np.pi*2,129)[:-1];light=(.9-.22*np.cos(a))[:,None]
 base=rings([np.c_[r*np.cos(a),np.full(len(a),y),r*np.sin(a)] for r,y in [(.1,37.1),(39,37.1),(39,53),(38,55),(.1,55)]],light*[51,53,56])
 nozzle=rings([np.c_[r*np.cos(a),46+r*np.sin(a),np.full(len(a),-z)] for r,z in [(7,39.1),(7.5,44),(6,45),(5,55),(4,55),(4,47)]],light*[33,52,200])
 save(0,(v,f,c));save(1,base);save(2,nozzle)
 write(d/'pose.json',dict(x=x.tolist(),bottom=bottom.tolist(),compression=compression.tolist(),turn=theta.tolist(),method='SAM2 height and fixed lower flange with nozzle yaw keyframes'))
 def pose(i):
  u=v.copy();u[:,1]+=np.clip((36-v[:,1])/64,0,1)*compression[i]
  P=pitch(25);pos=[x[i],bottom[i]-52,0]
  return [trans((u,f,c),P,pos),trans(base,P,pos),trans(nozzle,P@rot(theta[i]),pos)]
 return pose
