"""Independent volume screen using the actual front and rear vertex buffers.
Test common XY cells and their two linear triangles, including containment.
"""
from pathlib import Path
from itertools import combinations
from multiprocessing import Pool
import numpy as np,json,sys

def vertices(mask,values):
    h,w=mask.shape
    grid=np.zeros((h+1,w+1),bool)
    for u,v in [(0,0),(0,1),(1,1),(1,0)]:
        grid[u:u+h,v:v+w]|=mask
    z=np.full((h+1,w+1,2),np.nan,'f')
    z[grid]=values.reshape(2,-1).T
    assert np.all(z[grid,1]>z[grid,0])
    return z

def check(i):
    with np.load(d/'maps'/f'{i:04}.npz') as a:
        masks=a['retained']
    pairs=[(a,b) for a,b in combinations(range(len(masks)),2) if (masks[a]&masks[b]).any()]
    if not pairs:return (i,0,0)
    with np.load(d/'mesh'/f'{i:04}.npz') as file:
        heights={k:vertices(masks[k],file[f'z{k}']) for k in set(sum(pairs,()))}
    overlaps=hits=0
    for a,b in pairs:
        y,x=np.where(masks[a]&masks[b])
        def corners(j):
            return np.stack([heights[j][y+r,x+c] for r,c in [(0,0),(1,0),(1,1),(0,1)]])
        A,B=corners(a),corners(b)
        assert np.isfinite(A).all() and np.isfinite(B).all()
        overlaps+=len(x)
        hits+=int((~((A[:,:,1]<=B[:,:,0]).all(0)|(B[:,:,1]<=A[:,:,0]).all(0))).sum())
    return i,overlaps,hits

if __name__=='__main__':
    d=Path(sys.argv[1])
    n=json.loads((d/'verification.json').read_text())['movie']
    with Pool(6) as pool:rows=pool.map(check,range(n))
    summary=dict(frames=n,overlap_frames=sum(x>0 for i,x,y in rows),penetrating_frames=sum(y>0 for i,x,y in rows))
    print(summary)
    (d/'screen.json').write_text(json.dumps(dict(summary=summary,rows=rows)))
