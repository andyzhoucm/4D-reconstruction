from layers import *
d=Path('stock/shuffle03')
rows=read(d/'local.json')['rows']
def load(i):
 im=cv2.imread(rows[i]['rgb'],0);m=np.load(d/'maps'/f'{i:04}.npz')['retained']
 n,l,s,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
 return im,m,l,s
out=[]
for i,j,size in [(105,106,1603),(128,127,801),(207,206,248)]:
 a,m,l,s=load(i);b,n,other,_=load(j)
 comp=l==np.where(s[:,4]==size)[0][0]
 y,x=np.where(comp);pts=np.c_[x,y].astype('f')[:,None]
 def flow(img,im,p):
  return cv2.calcOpticalFlowPyrLK(img,im,p,None,winSize=(15,15),maxLevel=3,minEigThreshold=.0005)
 q,st,error=flow(a,b,pts);back,st2,e=flow(b,a,q)
 fb=np.linalg.norm(pts-back,axis=2).ravel();u,v=np.rint(q[:,0]).astype(int).T;u=u.clip(0,639);v=v.clip(0,479)
 ok=(st*st2).ravel().astype(bool)&(fb<1.25)&(error.ravel()<22)&n[v,u]
 print(i,size,ok.sum(),(comp&n).sum(),np.unique(other[v[ok],u[ok]],return_counts=True))
 out.append(dict(frame=i,target=j,size=size,matches=int(ok.sum()),pixels=pts[ok,0].tolist(),corresponding=q[ok,0].tolist()))
write(d/'reacquire.json',out)
