import numpy as np,cv2,json
r=json.load(open('0078/tracks.json'));ang=[]
for i,x in enumerate(r):
 y,u=np.where(cv2.imread(x['masks'][str(int(i>=249))],0)>127)
 if len(y)<50:ang.append(np.nan);continue
 a=np.linalg.eigh(np.cov(np.array([u,y])))[1][:,-1]
 q=np.rad2deg(np.arctan2(-a[1]/.457,a[0]));ang.append(q)
ang=np.array(ang);q=np.interp(np.arange(464),[0,163,181,245,313,463],[-12,-12,0,88,175,178]);ang=q+(ang-q+90)%180-90
print(list(zip(range(0,464,8),np.round(ang[::8],1))))
np.save('0078/yaw.npy',ang)
