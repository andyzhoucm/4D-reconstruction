from memorymovie import *
d=Path('extra/cloth');rows=read(d/'tracks.json')
# Source-observed fabric apex. The black pole is a different participant.
apex=[365,365,365,365,365,365,365,365,365,364,359,350,345,337,324,307,286,270,273,279,283,286,295,305,322,355,369,372]
for i,r in enumerate(rows):
 m=mask(r['masks']['0']);m[:apex[i]]=False
 n,l,s,c=cv2.connectedComponentsWithStats(m.astype('uint8'));m=l==1+s[1:,4].argmax()
 p=d/f'fabric{i}.png';cv2.imwrite(str(p),m.astype('uint8')*255);r['masks']['0']=str(p.resolve())
write(d/'tracks.json',rows)
