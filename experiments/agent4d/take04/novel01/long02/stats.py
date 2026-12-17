import cv2,numpy as np,json,sys
k=sys.argv[1]
r=json.load(open(k+'/tracks.json'))
b=np.array([[cv2.boundingRect(cv2.imread(p,0)) for p in t['masks'].values()] for t in r]);np.save(k+'/boxes.npy',b)
for i in range(0,len(b),int(sys.argv[2])):print(i,*[' '.join(map(str,q))+' /' for q in b[i]])
