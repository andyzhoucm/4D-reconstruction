"""Similarity registration and L4GM-format Gaussian transfer (wxyz quaternion)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def fit(x,y):
    # Center large splat clouds in float64 to avoid accumulated float32 error.
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    a,b = x-x.mean(0), y-y.mean(0)
    u,s,vt = np.linalg.svd(a.T@b)
    sign = np.sign(np.linalg.det(u@vt))
    u[:,-1] *= sign
    scale = float((s[0]+s[1]+sign*s[2])/max(1e-12,(a*a).sum()))
    R = (u@vt).T
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Degenerate similarity")
    return R,scale,y.mean(0)-scale*x.mean(0)@R.T


def move(v,T):
    R,s,t = T
    return (s*(v@R.T)+t).astype(np.float32)


def transfer(g,T):
    R,s,t = T
    out = g.copy()
    out[:,:3] = move(g[:,:3],T)
    out[:,4:7] *= s
    rot = Rotation.from_matrix(R)*Rotation.from_quat(g[:,[8,9,10,7]])
    out[:,7:11] = np.roll(rot.as_quat(),1,axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite splats")
    return out


def register(v,target):
    # Trimmed ICP, initial pose from the two SAM camera predictions.
    x = v[::max(1,len(v)//3000)]
    y = target[::max(1,len(target)//5000)]
    scale = np.linalg.norm(np.ptp(y,0))/max(np.linalg.norm(np.ptp(x,0)),1e-9)
    T = np.eye(3),scale,y.mean(0)-scale*x.mean(0)
    tree = cKDTree(y)
    for _ in range(10):
        d,j = tree.query(move(x,T))
        keep = d <= np.quantile(d,.85)
        new = fit(x[keep],y[j[keep]])
        if not .7*scale <= new[1] <= 1.4*scale:
            break
        T = new
    return T


def quality(v,target,m,focal):
    # Coarse projected occupancy for pre-ranking only, before joint occlusion.
    import cv2
    h,w = m.shape
    z = v[:,2]
    if z.min() <= 0:
        return 0.
    xy = np.rint(v[:,:2]*focal/z[:,None]+[w/2,h/2]).astype(int)
    p = np.zeros((h,w),np.uint8)
    x,y = xy.T
    good = (x>=0)&(x<w)&(y>=0)&(y<h)
    p[y[good],x[good]]=1
    p = cv2.dilate(p,np.ones((3,3),np.uint8)).astype(bool)
    iou = (p&m).sum()/max(1,(p|m).sum())
    a,b = v[::max(1,len(v)//4000)],target[::max(1,len(target)//4000)]
    dist = cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean()
    return float(.8*iou+.2*np.exp(-5*dist/max(np.linalg.norm(np.ptp(b,0)),1e-8)))
