from memorymovie import *
def fit_view(v,m):
 # Sample initial camera rotations around the chosen face. Optimize offsets and scale against support lines.
 a=np.linspace(0,np.pi*2,72,endpoint=False);dirs=np.array([np.cos(a),np.sin(a)])
 sub=v[::max(1,len(v)//2100)];sub=sub/np.ptp(sub,0).max()
 y,x=np.where(m);hull=cv2.convexHull(np.c_[x,y].astype('f'))[:,0];obs=(hull@dirs).max(0);b=bbox(m)
 def cost(p):
  q=(sub@Rotation.from_rotvec(p[:3]).as_matrix().T)[:,:2]*p[5]+p[3:5]
  return np.r_[(q@dirs).max(0)-obs,p[:3]*9]
 res=[]
 for ry in [-.85,-.42,0,.42,.85]:
  for rz in [-.35,0,.35]:
   p=least_squares(cost,[0,ry,rz,*b[:2],max(b[2:])],bounds=([-1,-1.28,-1,0,0,1],[1,1.28,1,1e4,1e4,1e4]),max_nfev=24)
   res.append(p)
 best=min(res,key=lambda p:p.cost);print(best.x.round(3),flush=True)
 return v@Rotation.from_rotvec(best.x[:3]).as_matrix().T