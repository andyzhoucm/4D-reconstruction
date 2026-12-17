from pathlib import Path
s=Path('recover/shells.py').read_text()
s=s.replace('  exc=exc&~stock','''  # Remove backing and projected gripper texels even inside a protected contour.
  table=(g>r*1.13)&(g>b*1.03)&(r<160)
  jaw=(b>1.24*r)&(b>g*1.04)
  invalid=table|jaw
  valid=keep&~invalid
  nb,ng,nr=neighbor.transpose(2,0,1)
  adjacent=(votes>0)&(nr>=ng*.97)&(nr>nb*1.13)
  bridge=close(valid,23)
  # Preserve the true negative space between stacks and under a raised card.
  obscured=jaw|(exc&~table)
  keep=valid|(keep&obscured&(bridge|adjacent))
  exc=(exc|jaw)&~stock
  votes[exc&~adjacent]=0
  # Trim thin isolated specular spurs only when they have no temporal support.
  core=cv2.morphologyEx(keep.astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),'uint8'))>0
  keep&=core|stock|(votes>0)|bridge&obscured
  keep|=close(keep,5)&~invalid&((r>g*.93)|(votes==2))''')
Path('deck/shells.py').write_text(s)
s=Path('validate_layers.py').read_text().replace("'recover' if","'deck' if")
Path('audit_final.py').write_text(s)
