"""Conservative silhouette completion for compact targets in manipulation scenes."""
import cv2,numpy as np
from scipy.ndimage import distance_transform_edt

def complete(i,rows,raw,masks,src,z,back,roles,orient):
    inferred=np.zeros(z.shape,bool)
    if 'tool' not in roles:return inferred
    for k,label in enumerate(roles):
        if label!='target':continue
        m=masks[k].copy();x,y,w,h=cv2.boundingRect(m.astype('uint8'))
        if min(w,h)<10:continue
        hull=np.zeros_like(m,'uint8')
        cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(m.astype('uint8'))),1)
        if m.sum()<.50*hull.sum():continue
        gap=(hull>0)&~masks.any(0)
        if not gap.any():continue
        ys,xs=np.where(gap);samples=[]
        for j in np.unique(np.linspace(0,len(rows)-1,min(17,len(rows))).astype(int)):
            if i==j:continue
            r=rows[j];a=cv2.imread(r['masks'][str(k)],0)
            u,v,b,c=cv2.boundingRect(a)
            if min(b,c)<8 or not .65<b*h/(c*w)<1.55:continue
            X=u+np.minimum(b-1,((xs-x+.5)*b/w).astype(int))
            Y=v+np.minimum(c-1,((ys-y+.5)*c/h).astype(int))
            rgb=cv2.imread(r['rgb'])[Y,X].astype('f')
            rgb[a[Y,X]==0]=np.nan
            samples.append(rgb)
        if len(samples)<3:continue
        votes=np.isfinite(np.asarray(samples)[:,:,0]).sum(0)
        supported=votes>=max(2,len(samples)*.2)
        _,lab,stats,_=cv2.connectedComponentsWithStats(gap.astype('uint8'))
        evidence=np.bincount(lab[ys,xs],weights=supported,minlength=len(stats))
        fill=gap&(evidence[lab]>=.3*stats[lab,4]);fill[ys[supported],xs[supported]]=True
        if not fill.any():continue
        masks[k]=orient(m|fill)
        fill=masks[k]&~m
        nearest=distance_transform_edt(~m,return_distances=False,return_indices=True)
        idx=tuple(nearest[:,fill])
        z[fill]=z[idx];src[fill]=src[idx]
        ok=supported&fill[ys,xs]
        if ok.any():src[ys[ok],xs[ok]]=np.nanmedian(np.asarray(samples)[:,ok],axis=0)
        back[fill]=src[fill];inferred|=fill
    return inferred
