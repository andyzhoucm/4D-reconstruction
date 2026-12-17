from pathlib import Path
s=Path('banana.py').read_text()
s=s.replace('v,f,c=asset(3);knife=asset(8)', '''# Include the near-white flesh along the top. Dark tip is traced on RGB frame zero.
im=cv2.imread(rows[0]['rgb']);b,g,r=im.astype('f').transpose(2,0,1);y,x=np.indices(b.shape)
m=(r>83)&(r>b*1.03)&(g>b*1.015)&(x>237)&(x<334)&(y>242)&(y<341)
m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
cv2.fillPoly(m,[np.int32([[293,325],[305,326],[311,333],[301,338],[296,336]])],1)
ct=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
m=cv2.drawContours(np.zeros_like(m),[ct],0,1,-1)
v,f,c=trans(relief(im,m,12),p=[0,0,18])
raw=trimesh.Trimesh(v,f,process=False);raw.fix_normals();raw.remove_unreferenced_vertices()
v=raw.vertices.copy();f=np.asarray(raw.faces);c=im[v[:,1].astype(int),v[:,0].astype(int)].astype(float)
c[v[:,2]>18]*=.82
assert raw.is_volume
knife=asset(8)''')
s=s.replace('H=.68','H=.49').replace('q[:,2]*.19','q[:,2]*.207')
s=s.replace(' edge=q[:,1].max()', ''' if i>=151:
  # Fit blade in the moving rear segment frame.
  A=yaw(p['spin'][i]);x0=np.array([243,255,0])
  q=(q-x0-[*p['rear'][i],0])@A+x0
 edge=q[:,1].max()''')
s=s.replace('286.8) if i<54','(272+15*ease(i,11,53))) if i<54')
s=s.replace('target=min(target,249) if 151<=i<=189 else target','''target=min(target,248) if 151<=i<=189 else target
 if i<11:target=min(target,271)
 if i>=190 and i<208:target=min(target,251+16*ease(i,190,207))''')
s=s.replace('return (q,knife[1],knife[2]),target',"""g=q,knife[1],knife[2]
 return (piece(g,i,'rear') if i>=151 else g),target""")
s=s.replace('max(edges[:min(i+1,55)])+.25','max(edges[11:min(i+1,55)],default=220)+.08').replace('default=200)+.25','default=200)+.08')
s=s.replace('if i>=54:a=365','if i>=54:a=365').replace('solid=obj-cutter(0,a)','solid=obj-cutter(0,a) if a>270 else obj')
s=s.replace("['RGB','Depth composite'","['RGB','Depth composite'")
Path('cut2/banana.py').write_text(s)
