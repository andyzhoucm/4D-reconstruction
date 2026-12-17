from pathlib import Path
p=Path('shells.py').read_text()
p=p.replace("patch=keep", """if not cards:
  # Green backing seen through the loop. Keep red stitching and neutral printed areas.
  green=(g>r*1.32)&(g>b*1.08)&(g>26)
  strong=cv2.erode(green.astype('uint8'),np.ones((3,3),'uint8'))>0
  keep &= ~(green & (cv2.dilate(strong.astype('uint8'),np.ones((5,5),'uint8'))>0))
 patch=keep""")
p=p.replace("np.savez_compressed", """_,backid,backdepth=raster(parts,(180,0))
 maps['reverse_ids']=backid;maps['reverse_depth']=backdepth
 metrics['back_visible']=int((backid==2).sum())
 metrics['green_removed']=int((m&~keep).sum())
 assert metrics['back_visible']>0
 np.savez_compressed""")
Path('bag2/shells.py').write_text(p)
