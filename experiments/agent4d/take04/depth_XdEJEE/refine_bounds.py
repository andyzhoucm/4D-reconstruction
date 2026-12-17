from pathlib import Path
s=Path('elastic/bounds.py').read_text().replace('def check(i):',"""p=json.load(open(d/'input_pose.json'));r=json.load(open(d/'pose.json'))['residual']
def axis(i,j,k):
 a=np.radians(r[i][2]+(p['spin'][i] if k==7 else 0))
 return np.array([np.cos(a),np.sin(a),0]) if k==7 else np.array([-np.sin(a),np.cos(a),0])
def check(i):""")
s=s.replace('if len(sel):out.append([i,j,k,len(sel)])',"""if len(sel):
    face=new[k][1]
    for t in np.arange(8)/8:
     def limits(v,w,f):
      p=v+(w-v)*t;q=v+(w-v)*(t+.125)
      return np.minimum(p,q)[f].min(1),np.maximum(p,q)[f].max(1)
     lo,hi=limits(a,b,sel);L,H=limits(x,y,face)
     idx=(hi>=L.min(0)).all(1)&(lo<=H.max(0)).all(1)
     if not idx.any():continue
     lo,hi=lo[idx],hi[idx]
     ix=(H>=lo.min(0)).all(1)&(L<=hi.max(0)).all(1)
     if any(((H[ix]>=l).all(1)&(L[ix]<=h).all(1)).any() for l,h in zip(lo,hi)):
      out.append([i,j,k,len(lo)]);break""")
s=s.replace('if not ok:out.append([i,j,k,-1])',"""if not ok:
    u=axis(i-1,j,k);v=axis(i,j,k)
    c0=(x@u).min()-(a@u).max()
    c1=(x@v+y@u).min()-(a@v+b@u).max()
    c2=(y@v).min()-(b@v).max()
    if min(c0,c1,c2)<-1e-8 or c2<=0:out.append([i,j,k,-1])""")
Path('elastic/refined.py').write_text(s.replace('bounds.json','refined.json'))
