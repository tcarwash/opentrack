"""Bounded optical-flow search on a common image crop.

The original image coordinate grid is restored after checked flow. A crop
edge is treated as missing support, not extrapolated. Global recognition
remains responsible for reacquisition after large displacement.
"""
import numpy as np
from verified_pose import checked_flow
from fast_features import search_region

def regional_flow(previous,current,points,*,margin=64):
    a,b=np.asarray(previous),np.asarray(current)
    p=np.asarray(points,float)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or b.dtype!=np.uint8 or p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or not np.isfinite(margin) or margin<32:
        raise ValueError('invalid regional flow input')
    h,w=a.shape[:2]
    roi=search_region(p,w,h,margin)
    if roi is None:return checked_flow(a,b,p)
    x0,y0,x1,y1=roi;origin=np.array([x0,y0])
    q,g=checked_flow(a[y0:y1,x0:x1],b[y0:y1,x0:x1],p-origin)
    q=q+origin
    g &= np.isfinite(q).all(axis=1)
    q[~g]=np.nan
    return q,g
