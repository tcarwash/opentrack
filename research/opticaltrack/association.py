"""Conservative single-subject cross-camera compatibility checks.

Geometric agreement is not proof of identity. This module rejects incompatible
views, but cannot disambiguate multiple people occupying similar epipolar rays.
"""
from itertools import combinations
import numpy as np
from geometry import Observation,triangulate

def compatible(a,pa,b,pb,*,min_shared=5,min_fraction=.65,gate_px=5.):
    names=sorted(set(pa)&set(pb))
    if len(names)<min_shared: return False
    aa=a.undistort([pa[n].pixel for n in names])
    bb=b.undistort([pb[n].pixel for n in names])
    good=0
    for x,y in zip(aa,bb):
        o=[Observation(a.camera.camera_id,a.camera.projection,tuple(x),0.),
           Observation(b.camera.camera_id,b.camera.projection,tuple(y),0.)]
        good+=triangulate(o,max_error_px=gate_px) is not None
    return good>=min_shared and good/len(names)>=min_fraction

def select_views(cal,views,anchor):
    """Largest pairwise-compatible subset containing anchor; ties abstain."""
    if anchor not in views: return {}
    ids=sorted(set(views)-{anchor})
    if len(ids)>7: raise ValueError('maximum eight views for association')
    pairs={}
    for a,b in combinations([anchor]+ids,2):
        pairs[frozenset((a,b))]=compatible(cal.by_id[a],views[a],cal.by_id[b],views[b])
    for n in range(len(ids),0,-1):
        candidates=[]
        for rest in combinations(ids,n):
            group=(anchor,)+rest
            if all(pairs[frozenset((a,b))] for a,b in combinations(group,2)):
                candidates.append(group)
        if candidates:
            return {i:views[i] for i in candidates[0]} if len(candidates)==1 else {}
    return {}
