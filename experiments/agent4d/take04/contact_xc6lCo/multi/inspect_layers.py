from layers import *
def holes(m):
 n,a,stats,_=cv2.connectedComponentsWithStats((~m).astype('uint8'),connectivity=4)
 outer=np.unique(np.r_[a[:,0],a[0],a[:,-1],a[-1]])
 sel=np.ones(n,bool);sel[outer]=False;sel[0]=False
 return sorted(stats[sel,4].tolist(),reverse=True)
def check(i):
 a=np.load(d/'maps'/f'{i:04}.npz');m=a['retained'];ids=a['front_ids']
 assert not ((ids==0)&m).any()
 assert np.array_equal(np.roll(m[:,::-1],1,axis=1),a['reverse_ids']==2)
 r=dict(frame=i,area=int(m.sum()),front=holes(m))
 for side in ('A','B','front','reverse'):
  z=a[side+'_depth'];q=a[side+'_ids']
  assert np.array_equal(np.isfinite(z),q>0)
  if side in ('A','B'):r[side]=holes(q>0)
 if i:
  p=np.load(d/'maps'/f'{i-1:04}.npz')['retained'];x,y,u,v=box
  flow=np.load(d/'flow'/f'{i-1:04}.npy')[1].astype('f')
  grid=np.indices(p.shape)[::-1].transpose(1,2,0).astype('f')
  grid[y:v,x:u]+=flow
  pred=cv2.remap(p.astype('uint8'),grid,None,0)>0
  r['iou']=float((m&pred).sum()/(m|pred).sum())
 return r
for k in ['0057','shuffle03']:
 d=Path(k);box=read(d/'flow/box.json')
 data=read(d/'metrics.json')
 with Pool(7) as pool:q=pool.map(check,range(len(data)))
 write(d/'layer_check.json',q)
 print(k,'iou',np.percentile([x['iou'] for x in q[1:]],[0,5,50]),'worst',sorted([(x['iou'],x['frame']) for x in q[1:]])[:4],flush=True)
 for j in ['front','A','B']:print(j,sorted([(sum(x[j]),x['frame']) for x in q],reverse=True)[:5])
 print([q[i] for i in ([56,79] if k=='0057' else [22,51,71,133])])
