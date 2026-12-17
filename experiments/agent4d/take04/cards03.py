import numpy as np,cv2
# Conservative inner silhouettes traced on source RGB. Never use chroma to discard clipped highlights.
def recover(i,m,exc,src):
 q=np.zeros_like(m,'uint8')
 if 23<=i<=42:p=[[388,347],[443,347],[500,384],[400,388]]
 elif 42<=i<=46:p=[[355,341],[425,348],[510,380],[495,390],[398,388]]
 elif 47<=i<=74:p=[[375,350],[420,346],[527,372],[556,385],[476,399],[394,378]]
 elif 75<=i<=111:p=[[403,351],[475,343],[574,389],[446,391]]
 elif 112<=i<=130:p=[[415,345],[508,350],[570,390],[460,389]]
 elif 131<=i<=142:p=[[408,345],[519,350],[568,393],[501,390],[398,372]]
 elif i>=143:p=[[450,342],[580,355],[614,391],[570,387],[452,369]]
 else:p=[]
 if p:cv2.fillConvexPoly(q,np.array(p,'i'),1)
 q=q>0
 # Continue cards under occlusions only in the card band. Use nearest confirmed texture there.
 band=(np.indices(m.shape)[0]>290)
 near=cv2.dilate(exc.astype('uint8'),np.ones((13,13),'uint8'))>0
 known=(m|q)&~exc
 filled=cv2.morphologyEx(known.astype('uint8'),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(49,31)))>0
 extra=(q&exc)|(near&band&filled&~known)
 if extra.any() and known.any():
  _,idx=cv2.distanceTransformWithLabels((~known).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
  src[extra]=src[known][idx[extra]-1]
 return known|extra,[int(q.sum()),int((q&~m&~exc).sum()),int(extra.sum())]
