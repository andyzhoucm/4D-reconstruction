adjust=[];evidence=[]
for i,r in enumerate(data['rows']):
 m=mask(Path('shuffle02')/f'card{i:03}.png');t=mask(r['exclude'])
 dist=cv2.distanceTransform((~m).astype('uint8'),cv2.DIST_L2,5)
 x,y,a=r['pose'];xyz=v[:,:2]@rotate(a/100).T+[x,y]
 shift=0.;contacts=[]
 for side in [-1,1]:
  oy,ox=np.where(t);use=((ox-np.mean(np.array(obs[i])[:,0]))*side>12)&(oy>obs[i][int(side>0)][1]-18)
  if not use.any() or dist[oy[use],ox[use]].min()>4:continue
  edge=xyz[(v[:,0]*side>0)&(v[:,1]>198)].round().astype(int)
  edge=edge[(edge[:,0]>=0)&(edge[:,0]<640)&(edge[:,1]>=0)&(edge[:,1]<466)]
  if not len(edge):continue
  gaps=[j for j in range(14) if m[edge[:,1]+j,edge[:,0]].any()]
  if gaps:shift=max(shift,gaps[0]+2 if gaps[0]>0 else 0);contacts.append([side,gaps[0]])
 adjust.append(shift);evidence.append(contacts)
for i,r in enumerate(data['rows']):
 step=max(adjust[i],.62*max(adjust[max(0,i-1):i+2]))
 r['pose'][1]+=step;new[i][:,1]+=step
write(d/'contacts.json',dict(adjust=adjust,evidence=evidence))
