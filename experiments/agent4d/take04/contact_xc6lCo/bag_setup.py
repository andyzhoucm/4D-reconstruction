from pathlib import Path
s=Path('recover/shells.py').read_text()
s=s.replace('  keep=close(keep,3)','''  # Distinguish dim red webbing from the black cloth under the bag.
  darkband=(r-g>5)&(r-b>4)&(r>20)&(y>325)&(x>135)&(x<565)
  darkband=close(darkband,7)
  darkbase=(b>r*1.1)&(b>g*1.025)&(r<65)&(y>350)&(x<316)
  keep&=~darkbase
  keep|=connected(cv2.dilate(keep.astype('uint8'),np.ones((23,23),'uint8'))>0,darkband)
  keep=close(keep,3)''')
s=s.replace(' specks=keep',""" if not cards:
  # A strap passing outside the camera can re-enter as a disconnected segment.
  clipped=np.unique(cc[-1,:]);stable[clipped[areas[clipped]>95]]=True
 specks=keep""")
Path('bag/shells.py').write_text(s)
