def draw(mesh,angle=None,size=(640,480),center=None,scale=None,aa=1):
 W,H=np.multiply(size,aa).tolist()
 im=np.zeros((H,W,3),np.uint8)+247;ids=np.zeros((H,W),np.uint8);z=np.full((H,W),1e8,np.float32)
 if angle is not None:
  R=Rotation.from_euler('yx',angle,degrees=True).as_matrix()
  vv=np.vstack([v for v,f,c in mesh])@R.T
  if center is None:center=(vv.max(0)+vv.min(0))/2
  else:center=np.array(center)@R.T
  if scale is None:scale=.89*min(np.array(size)/np.maximum(np.ptp(vv,0)[:2],.001))
 for j,(v,f,c) in enumerate(mesh):
  if angle is None:p=proj(v)*W/640;d=v[:,2]
  else:
   v=v@R.T-center;p=v[:,:2]*scale*aa+[W/2,H/2];d=v[:,2]
  arr=np.ascontiguousarray(np.column_stack((p,d,c)),np.float32);tri=np.ascontiguousarray(f,np.int32)
  fn(W,H,len(f),*[ct.c_void_p(a.ctypes.data) for a in [arr,tri,z,im,ids]],j+1)
 if aa!=1:im=cv2.resize(im,size,interpolation=cv2.INTER_AREA)
 return im,ids
