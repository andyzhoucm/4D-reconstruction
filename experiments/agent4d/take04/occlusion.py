from memorymovie import *
from scipy.optimize import least_squares
def periodic(rows,key,block,p,ref):
 # Estimate phase from the pattern of visible and occluded observations, including hidden frames.
 masks=[mask(r['masks'][key]) for r in rows];n=len(rows);t=np.arange(n)
 a=np.array([m.sum() for m in masks]);big=a>.35*np.percentile(a,95)
 centers=np.array([bbox(m)[:2] for m in masks]);r=np.sqrt(np.max(a)/np.pi)
 def design(period):
  u=2*np.pi*t/period
  return np.stack([np.ones(n),np.sin(u),np.cos(u),np.sin(2*u),np.cos(2*u)],1)
 def trial(period):
  B=design(period);w=np.sqrt(a[big]/max(a))[:,None];M=np.linalg.lstsq(B[big]*w,centers[big]*w,rcond=None)[0]
  return np.mean(((B[big]@M-centers[big])*w)**2)+.004*np.sum(M[3:]**2),M
 period=min(np.arange(6,n*.72,.1),key=lambda k:trial(k)[0])
 initial=trial(period)[1];cloud=[]
 for i,m in enumerate(masks):
  edge=m&~(cv2.erode(m.astype('uint8'),np.ones((3,3),'uint8'))>0)
  yy,xx=np.where(edge&~(cv2.dilate(block.astype('uint8'),np.ones((9,9),'uint8'))>0))
  if len(xx)>10:cloud.extend([(i,x,y) for x,y in zip(xx[::4],yy[::4])])
 it,xx,yy=np.asarray(cloud).T
 # For near-isotropic silhouettes use unoccluded contour arcs, rejecting edges along the blocker.
 def loss(z):
  coef=z[1:11].reshape(5,2);xy=design(z[0])@coef
  dist=np.hypot(xx-xy[it,0],yy-xy[it,1])
  return np.r_[dist-z[-1],(xy[big]-centers[big]).ravel()*.65,(coef[3:]*.8).ravel(),(z[-1]-r)*5]
 z=least_squares(loss,np.r_[period,initial.ravel(),r],loss='soft_l1',f_scale=5,max_nfev=40).x
 result=np.tile(p[ref],(n,1));result[:,3:5]=design(z[0])@z[1:11].reshape(5,2)
 return result
def feedback(d,ctx,rows,key,p,ref):
 file=d/'feedback.json'
 if not file.exists():return p
 q=read(file)
 if q.get('mask'):
  m=mask(q['mask']);tex=cv2.imread(rows[ref]['rgb'])
  if q.get('opaque'):
   ctr=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
   filled=cv2.drawContours(np.zeros(m.shape,'uint8'),ctr,-1,1,-1)>0
   # Full plate including circular mark. A single opaque material replaces the uncovered aperture.
   patch=filled&~m
   tex[patch]=np.median(tex[m],axis=0)
   write(d/'hole.json',dict(filled=int(patch.sum())))
   m=filled
  ctx['blocker']=(m,tex)
  bb=bbox(mask(rows[ref]['masks'][key]))
  if q['tool']=='PERIODIC' and min(bb[2:])/max(bb[2:])>.7:return periodic(rows,key,m,p,ref)
 area=np.array([mask(r['masks'][key]).sum() for r in rows]);good=area>area.max()*.6
 return np.stack([np.interp(np.arange(len(p)),np.where(good)[0],v[good]) for v in p.T],axis=1)