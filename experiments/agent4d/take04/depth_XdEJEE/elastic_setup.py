from pathlib import Path
s=Path('release/banana.py').read_text()
a=s.index('def slot');b=s.index('def depth_at')
s=s[:a]+'''def contact(g,dist,depth):
 # Keep vertex correspondences. Limit compression to the back skin in the blade footprint.
 v,f,c=g;v=v.copy();back=v[len(v)//2:]
 x,y=np.rint(back[:,:2]).astype(int).T
 w=np.clip((dist[y,x]-4)/9,0,1);w=w*w*(3-2*w)
 back[:,2]-=(1-w)*np.maximum(0,back[:,2]-(depth-2.8))
 assert (back[:,2]>v[:len(back),2]).all()
 return v,f,c
''' +s[b:]
s=s.replace('return 18+16*(ease(73,98)-ease(176,199)+ease(228,254))','return 34-11*(ease(9,54)-ease(73,110)+ease(190,208)-ease(228,268))')
a=s.index(' contour=');b=s.index(' _,_,zb=',a)
s=s[:a]+''' swept=k.copy()
 for t in [i-1,i+1]:
  if 0<=t<313:swept|=raster([blade_at(t)])[1]>0
 dist=cv2.distanceTransform((~swept).astype('uint8'),2,5)
 fruit=[contact(q,dist,depth_at(i)) for q in fruit]
''' +s[b:]
Path('elastic/banana.py').write_text(s)
