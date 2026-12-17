from pathlib import Path
s=Path('multi/shells.py').read_text()
s=s.replace(' # Resolve diagonal', ''' # Grow along actual source appearance beyond the previous mask's dilation radius.
 def connected(seed,support):
  count,lab,stats,_=cv2.connectedComponentsWithStats(support.astype('uint8'))
  overlap=np.bincount(lab[seed],minlength=count)
  return (lab!=0)&(overlap[lab]>=12)
 def close(mask,n):
  return cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))>0
 if cards:
  stock=(r>g*.965)&(g>b*1.17)&(r>83)&(y>198)&(y<414)&(x>86)&(x<609)
  sheet=connected(keep,close(stock,9))
  # Only close narrow suit and print notches within independently observed cardstock.
  paper=close(sheet,19)&~((g>1.16*r)&(g>1.06*b))&~((b>r*1.3)&(b>g*1.1))
  keep|=paper
  exc=exc&~stock
 else:
  body=(y>184)&(x>114)&(x<584)
  white=(g>62)&(b>g*.59)&(b<g*1.27)&(r>g*.82)&(r<g*1.33)
  tan=(r>g*.92)&(b<g*.85)&(g>49)&(r>64)&(y>230)
  label=(b>g*.93)&(b>r*1.06)&(b>55)&(r>g*.56)&(x>205)&(x<481)&(y>232)
  band=(r>1.16*g)&(r>1.12*b)&(r-g>7)&(r>24)&(y>130)&(x>138)&(x<570)
  cloth=connected(keep,close(((white|tan|label)&body)|band,5))
  keep|=cloth
  # Avoid retaining dark table and backing at the aperture.
  table=(g>1.42*r)&(g>b*1.035)&(r<65)&~label
  keep&=~table
  keep|=connected(keep,close(band,9))&band
  keep=close(keep,3)
  # Extend depth into newly recovered fabric by normalized diffusion.
  z0=np.load(d/'depth'/(Path(row['rgb']).stem+'.npy'))
  unfiltered=((z0/np.median(z0[m])-1)*640).clip(-68,68)
  z=blur(unfiltered*keep)/np.maximum(.001,blur(keep))
 # Resolve diagonal''')
s=s.replace("key+' / tracked layers'","key+' / bidirectional flow and surface layers'")
Path('recover/shells.py').write_text(s)
