"""Robust low-frequency depth in pixel units for novel-view reprojection."""
import numpy as np
import cv2

def surface(mask, z, reference):
    h,w=z.shape
    y,x=np.where(mask)
    size=max(1.,len(x)**.5)
    xyz=np.stack((x-x.mean(),y-y.mean(),np.ones(len(x))),1)
    target=(z[mask]/reference-1)*w
    # Fit tilt to the interior. Sensor discontinuities tend to occur near silhouettes.
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)[mask]
    prior=np.minimum(1.,dist/max(1.,.06*size))**2
    coeff=np.array([0.,0.,np.median(target)])
    for _ in range(5):
        residual=target-xyz@coeff
        mad=max(1.,1.4826*np.median(np.abs(residual)))
        weighted=xyz.T*(prior/np.hypot(1.,residual/(2*mad)))
        coeff=np.linalg.solve(weighted@xyz+np.diag([1.,1.,1e-7]),weighted@target)
        coeff[:2]/=max(1.,np.linalg.norm(coeff[:2]))
    plane=xyz@coeff
    extent=max(1.,.12*size)
    error=np.zeros_like(z,'f')
    error[mask]=extent*np.tanh((target-plane)/extent)*prior
    sigma=max(1.,size*.045)
    smooth=lambda a:cv2.GaussianBlur(a,(0,0),sigma)
    delta=smooth(error)/np.maximum(.001,smooth(mask.astype('f')))
    depth=np.zeros_like(z,'f')
    depth[mask]=np.clip(plane+delta[mask],-w*.5,w*.5)
    return depth
