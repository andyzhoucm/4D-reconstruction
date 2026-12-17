from pathlib import Path
s=Path('base_shell.py').read_text()
a=s.index('  other=cv2');b=s.index('  pm=',a)
s=s[:a]+'''  other=cv2.imread(rows[j]['rgb'])
  x0,y0,x1,y1=box
  a,bflow=np.load(d/'flow'/f'{min(i,j):04}.npy').astype('f')
  if j<i:a,bflow=bflow,a
  grid=np.dstack([x,y]).astype('f')
  sub=grid[y0:y1,x0:x1];sub+=a
  rev=cv2.remap(bflow,sub-np.array([x0,y0],'f'),None,1,borderMode=cv2.BORDER_CONSTANT,borderValue=(200,200))
  reliable=np.zeros_like(m);reliable[y0:y1,x0:x1]=np.linalg.norm(a+rev,axis=2)<1.25
''' + s[b:]
s=s.replace('good=cv2.remap(pm.astype(\'uint8\'),grid,None,0)>0','good=(cv2.remap(pm.astype("uint8"),grid,None,0)>0)&reliable')
s=s.replace('def prior(i)',"box=read(d/'flow/box.json')\ndef prior(i)")
s=s.replace(' patch=keep', ''' # Recover contour support without bridging the two handles.
 if cards:
  strong=(r>g*.96)&(g>b*1.08)&(r>94)&(y>273)&(y<415)
  keep|=near&strong&~exc&((votes>0)|raw)
  keep|=near&exc&(votes==2)&(y>290)
 else:
  keep|=near&((strap&(votes>0))|((votes==2)&support&~green))
  interior=(y>210)&(y<450)&(x>146)&(x<550)&(votes>0)&near
  keep|=interior&(r>90)&(r>1.15*g)&(r>1.18*b)
 # Resolve diagonal-only contacts that otherwise create four faces on one edge.
 def diagonal(a):
  return (a[:-1,:-1]==a[1:,1:])&(a[1:,:-1]==a[:-1,1:])&(a[:-1,:-1]!=a[1:,:-1])
 count=int(diagonal(keep).sum())
 for _ in range(32):
  yy,xx=np.where(diagonal(keep))
  if not len(xx):break
  idx=np.where(keep[yy,xx],1,0)
  keep[yy,xx+idx]=True
 assert not diagonal(keep).any()
 patch=keep''')
s=s.replace('metrics=dict(frame=i,','metrics=dict(frame=i,diagonal_contacts=count,recovered=int((keep&~m).sum()),')
s=s.replace('  maps[name+','  maps[name+')
s=s.replace(' maps[\'reverse_ids\']',""" # Check the two-sided surface from the opposite direction.
 assert int((backid==2).sum())==int(keep.sum()),(i,int((backid==2).sum()),int(keep.sum()))
 maps['reverse_ids']""")
s=s.replace("maps=dict(raw=raw","maps=dict(surface_z=z.astype('f'),back_texture=back,front_texture=tex,raw=raw")
s=s.replace("  im,ids,depth=raster(parts,angle);views.append(im)","""  im,ids,depth=raster(parts,angle)
  im[ids==0]=[81,73,65]
  views.append(im)""")
Path('shells.py').write_text(s)
