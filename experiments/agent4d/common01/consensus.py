import numpy as np,cv2
from multiprocessing import Pool
def warp(q):
 i,k=q;h,w=gray[i].shape
 optical=cv2.calcOpticalFlowFarneback(gray[i],gray[k],None,.5,3,21,3,5,1.2,0)
 return cv2.remap(sil[k],optical+grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def temporal_filter(rows,obs):
 global gray,sil,grid
 gray=[cv2.imread(r['rgb'],0) for r in rows];sil=[m.astype('f') for m in obs]
 grid=np.indices(gray[0].shape)[::-1].transpose(1,2,0).astype('f')
 ix=[(i,k) for i in range(len(rows)) for k in [i-1,i+1] if 0<=k<len(rows)]
 out=[]
 with Pool(7) as pool:result=iter(pool.map(warp,ix,chunksize=4))
 for i,m in enumerate(obs):
  a=next(result) if i>0 else m;b=next(result) if i+1<len(rows) else m
  score=(a+b+1.35*m)/3.35
  out.append(cv2.GaussianBlur(score,(5,5),.97)>.51)
 return out
def dominant_region(src,m):
 lab=cv2.cvtColor(src,cv2.COLOR_BGR2LAB).astype('f')
 z=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)
 core=z>np.max(z)*.54
 if core.sum()<60:return m
 base=np.median(lab[core,1:],0);diff=np.linalg.norm(lab[:,:,1:]-base,axis=2)
 # Guard against mixed-material targets; remove only narrow protrusions whose color differs from the core.
 if np.linalg.norm(base-128)<7 or np.median(diff[core])>24:return m
 seed=m&(diff<min(14,max(8,np.percentile(diff[core],65)*1.4)))
 region=cv2.dilate(seed.astype('uint8'),np.ones((17,17),'uint8'))>0
 return m&(region|(z>np.max(z)*.45))