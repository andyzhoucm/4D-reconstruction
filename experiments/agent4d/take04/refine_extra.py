from pathlib import Path
p=Path('participants.py');s=p.read_text().replace("  write(d/'taper.json'", """  # Lift the top sheets around the binding, retaining a wedge at the free edge.
  top=q[:,zaxis].min();t=np.clip((half-q[:,zaxis])/(half-top),0,1)
  lift=.21*half*s**1.4*np.clip((t-.68)/.22,0,1)
  q[:,zaxis]-=lift
  write(d/'opening.json',dict(max_lift=float(max(lift)),hinge='left',model='continuous page fan'))
  write(d/'taper.json'""")
s=s.replace(" def view(ang):", """ gap=None
 if len(geom)==2:
  # Thin blade behind exposed clay. Fabric sits ahead of stationary bottle.
  a=geom[0][0];b=geom[1][0]
  if objs[0][1]=='thin':
   a[:,2]+=b[:,2].max()+.25-a[:,2].min()
   gap=float(a[:,2].min()-b[:,2].max())
  else:
   a[:,2]+=b[:,2].min()-.25-a[:,2].max()
   gap=float(b[:,2].min()-a[:,2].max())
  assert gap>0
 def view(ang):""").replace('dict(frame=i,areas','dict(frame=i,min_gap=gap,areas').replace("'SAM3D    /   appearance-aware alignment'","'Diagnostic  /  oriented lid' if d.name=='holdout' else 'Diagnostic  /  spine + raised page edge'").replace("write(d/'results.json'","write(d/'metrics.json'")
p.write_text(s)
p=Path('occlusion.py');s=p.read_text().replace("m=mask(q['mask']);ctx['blocker']=(m,cv2.imread(rows[ref]['rgb']))","""m=mask(q['mask']);tex=cv2.imread(rows[ref]['rgb'])
  if q.get('opaque'):
   ctr=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
   filled=cv2.drawContours(np.zeros(m.shape,'uint8'),ctr,-1,1,-1)>0
   # Full plate including circular mark. A single opaque material replaces the uncovered aperture.
   patch=filled&~m
   tex[patch]=np.median(tex[m],axis=0)
   write(d/'hole.json',dict(filled=int(patch.sum())))
   m=filled
  ctx['blocker']=(m,tex)""")
p.write_text(s)
p=Path('surfaces.py');s=p.read_text().replace("occ,tex=ctx[\"blocker\"];geom.append(mesh(occ,np.full(occ.shape,-.15*w),tex))","""occ,tex=ctx["blocker"];front=min(q[:,2].min() for q,f,c in geom)
  geom.append(mesh(occ,np.full(occ.shape,front-1.),tex))""").replace(' return [i,int(m.sum())',' if "blocker" in ctx:\n  stats=[int(((ids!=2)&occ).sum()),int((ids==2).sum())];assert not ((ids!=2)&occ).any()\n return [i,int(m.sum())')
p.write_text(s)
