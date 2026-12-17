"""Screen overlapping projected grid cells for shell penetration.
Identical XY tessellation gives a linear depth difference on each triangle.
Excludes contacts along cell edges, containment off-grid and swept collision.
"""
from geometry import surface
from pathlib import Path
from itertools import combinations
from multiprocessing import Pool
import numpy as np,json,sys,cv2
cv2.setNumThreads(1)

def grid(m,z):
    def corners(a):
        t=np.pad(a,1)
        return t[1:,1:]+t[1:,:-1]+t[:-1,1:]+t[:-1,:-1]
    return corners(z*m)/np.maximum(1,corners(m.astype('f')))

def check(i):
    with np.load(d/'maps'/f'{i:04}.npz') as a:
        masks=a['retained']
    pairs=[(a,b) for a,b in combinations(range(len(masks)),2) if (masks[a]&masks[b]).any()]
    if not pairs:return (i,0,0)
    z=np.load(d/'depth'/f'{i:06}.npy')
    heights={k:grid(masks[k],surface(masks[k],z,cam['reference'])) for k in set(sum(pairs,()))}
    overlaps=hits=0
    for a,b in pairs:
        y,x=np.where(masks[a]&masks[b])
        delta=heights[a]-heights[b]
        diff=np.stack([delta[y+r,x+c] for r in range(2) for c in range(2)])
        margin=cam['thickness']-1e-5
        overlaps+=len(x)
        hits+=int(((diff.min(0)<margin)&(diff.max(0)>-margin)).sum())
    return i,overlaps,hits

if __name__=='__main__':
    d=Path(sys.argv[1])
    cam=json.loads((d/'camera.json').read_text())
    n=json.loads((d/'verification.json').read_text())['movie']
    with Pool(6) as pool:rows=pool.map(check,range(n))
    summary=dict(frames=n,overlap_frames=sum(x>0 for i,x,y in rows),penetrating_frames=sum(y>0 for i,x,y in rows))
    print(summary)
    (d/'screen.json').write_text(json.dumps(dict(summary=summary,rows=rows)))
