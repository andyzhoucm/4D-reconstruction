from pathlib import Path
p=Path('berry_bvh.py')
s=p.read_text().replace('  gap=max(gy,gz)','''  gap=max(gy,gz)
  if gap<=0:
   def bound(t):
    theta=p[i-1]['angle']*(1-t)+a*t
    y=v[:,0]*np.sin(theta)+v[:,1]*np.cos(theta)
    return (1-t)*p[i-1]['center'][1]+t*p[i]['center'][1]+y.max()
   times=np.linspace(0,1,33)
   g=[]
   for lo,hi in zip(times,times[1:]):
    dz=[old*(1-t)+depth*t for t in [lo,hi]]
    gy=min(prev['board_top']-1,top)-max(bound(lo),bound(hi))-curvature/1024
    g.append(max(gy,min(dz)-v[:,2].max(),v[:,2].min()-max(dz)))
   gap=min(g)''')
Path('sweep.py').write_text(s)
