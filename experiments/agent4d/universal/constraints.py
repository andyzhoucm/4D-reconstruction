"""Estimate temporal depth, construct variable thickness, solve z gaps at shared mesh corners."""
import numpy as np,cv2
from scipy.ndimage import median_filter,gaussian_filter1d
from geometry import surface

def filtered_centers(samples):
    z=np.array(samples,float)
    for col in z.T:
        ok=np.flatnonzero(np.isfinite(col))
        col[:]=np.interp(np.arange(len(col)),ok,col[ok]) if len(ok) else 1.
    return gaussian_filter1d(median_filter(z,(5,1),mode='nearest'),1.2,axis=0)

def profile(m,z,center,reference):
    depth=surface(m,z,reference)
    dist=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)
    # A silhouette only gives an upper scale for thickness, not metric volume.
    radius=min(0.10*np.sqrt(m.sum()),0.52*dist.max())
    inner=np.minimum(1.,dist/max(1.,radius))
    relief=radius*inner*(2-inner)
    # Keep the interior fit and constrain edge drift around track-level depth.
    relative=depth[m]-np.median(depth[m])
    depth[m]=np.clip((center-1)*640,-240,240)+relative-.34*relief[m]
    return depth,1.5+relief

def separate(objects,shape):
    # Plates are sorted near to far. A difference of piecewise linear depths
    # attains its minimum at a corner on the common XY triangulation.
    occupied=np.full((shape[0]+1)*(shape[1]+1),-np.inf)
    shifts={};pair_gaps=[]
    for _,j,parts in sorted(objects,key=lambda item:item[:2]):
        front,back,side=parts
        v=front[0];index=np.rint(v[:,1]+.5).astype(int)*(shape[1]+1)+np.rint(v[:,0]+.5).astype(int)
        gap=float((v[:,2]-occupied[index]).min())
        shift=max(0.,.25-gap)
        if np.isfinite(gap):pair_gaps.append(gap+shift)
        for vertices,_,_ in parts:vertices[:,2]+=shift
        occupied[index]=back[0][:,2]
        shifts[j]=shift
    return shifts,min(pair_gaps,default=None)
