from pathlib import Path
s=Path('stock/shells.py').read_text()
s=s.replace(' # Resolve diagonal', ''' if cards:
  # Source-traced near corners and reflective edge, visible on either side of the jaw.
  controls={
   105:[[371,317],[477,300],[462,325],[358,343]],
   106:[[390,345],[467,337],[495,361],[410,357]],
   126:[[355,351],[405,347],[421,390],[381,379]],
   127:[[352,354],[407,347],[421,391],[378,378]],
   128:[[352,354],[408,347],[421,391],[378,378]],
   129:[[354,354],[405,348],[422,391],[379,379]],
   205:[[242,368],[267,387],[276,409],[241,399]],
   206:[[244,367],[272,389],[278,411],[243,400]],
   207:[[244,367],[272,389],[279,411],[243,400]],
   208:[[247,364],[284,381],[287,396],[242,398]]}
  if i in controls:
   q=cv2.fillConvexPoly(np.zeros_like(m,'uint8'),np.array(controls[i],'i'),1)>0
   # Extend known card plane behind the gripper, never bake blue jaw pixels into its texture.
   keep|=q&(~table|jaw)
   exc|=keep&jaw
   keep&=~(jaw&~q&~stock&~bridge)
   votes[jaw&~adjacent]=0
 # Resolve diagonal''')
Path('edges/shells.py').write_text(s)
