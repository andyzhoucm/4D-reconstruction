"""Select whole tracks from global-motion compensated flow and boundary contact."""
import cv2,sys,json,numpy as np
from pathlib import Path
from multiprocessing import Pool
cv2.setNumThreads(1)

def sample(i):
    field=np.load(d/'flow'/f'{i:04}.npy',mmap_mode='r')[0,::3,::3].astype('f')
    motion=np.linalg.norm(field-np.median(field,axis=(0,1)),axis=-1)
    masks=[cv2.imread(path,0)[::3,::3]>127 for path in rows[i]['masks'].values()]
    values=[];touch=[]
    for m in masks:
        y,x=np.where(m)
        border=(x<2)|(x>=m.shape[1]-2)|(y<2)|(y>=m.shape[0]-2)
        area=m.mean()
        m2=cv2.erode(m.astype('uint8'),np.ones((3,3),'uint8'))>0
        core=motion[m2] if m2.sum()>=10 else motion[m]
        values.append((area,np.mean(np.minimum(core,8)) if len(core) else 0.,min(1.,border.sum()/max(1,np.sqrt(m.sum())))))
        ring=cv2.dilate(m.astype('uint8'),np.ones((7,7),'uint8'))>0
        touch.append([(ring&q).sum() for q in masks])
    return values,touch

if __name__=='__main__':
    d=Path(sys.argv[1])
    rows=json.loads((d/'tracks.json').read_text())
    with Pool(5) as pool:res=pool.map(sample,range(len(rows)-1))
    values=np.array([v for v,t in res])
    touches=np.array([t for v,t in res]).sum(0)
    affinity=touches/np.maximum(1,np.diag(touches))
    area,motion,border=values.transpose(2,1,0)
    size=np.percentile(area,90,axis=1)
    weights=np.sqrt(area)
    edge=(border*weights).sum(1)/np.maximum(.001,weights.sum(1))
    speed=np.array([np.percentile(m[a>max(.0001,.2*s)],85) if np.any(a>max(.0001,.2*s)) else 0 for a,m,s in zip(area,motion,size)])
    print(np.round(np.c_[size,speed,edge],3),flush=True)
    print(np.round(affinity,3),flush=True)
    score=speed*np.sqrt(size)/(1+4*edge)
    primary=int(np.argmax(score))
    moving=speed>max(.75,.20*speed[primary])
    moving[primary]=True
    # Retain even static, enclosed parts near a moving foreground component.
    attached=affinity[moving].max(axis=0)>.025
    support=(edge<.08)&attached
    keep=moving|support
    decision=dict(speed=speed.tolist(),area=size.tolist(),boundary=edge.tolist(),attached=attached.tolist(),keep=keep.tolist())
    (d/'activity.json').write_text(json.dumps(decision))
    with (d/'decisions.jsonl').open('a') as log:log.write(json.dumps(decision)+'\n')
