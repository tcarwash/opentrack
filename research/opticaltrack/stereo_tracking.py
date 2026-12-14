"""Experimental arrival-paired stereo landmarks; no runtime or input output."""
import numpy as np
from geometry import Observation,triangulate
PALM=('0','5','9','13','17')
def points(a,b,cal,times,*,max_skew=.030,max_error=4.):
    if abs(times[0]-times[1])>max_skew:return {}
    result={}
    for key in a.keys()&b.keys():
        observations=[]
        for cid,p,t in zip(('front','side'),(a[key],b[key]),times):
            c=cal.by_id[cid]
            try:
                raw=np.asarray(p,float)
                if raw.shape!=(2,) or not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw>=[c.width,c.height]):break
                uv=c.undistort(raw[None])[0]
                observations.append(Observation(cid,c.camera.projection,tuple(uv),t))
            except (ValueError,TypeError):break
        if len(observations)!=2:continue
        e=triangulate(observations,max_skew_s=max_skew,max_error_px=max_error,min_angle_deg=4.)
        if e is None:continue
        z=[(c.camera.R@e.position_m+c.camera.t)[2] for c in cal.cameras]
        if min(z)<.12 or max(z)>4:continue
        result[key]=e
    return result

def hands(front,side,cal,times):
    # No camera-local ID correspondence: use reciprocal unambiguous geometry.
    candidates={}
    for i,a in enumerate(front):
        if a.get('confidence',0)<.85:continue
        for j,b in enumerate(side):
            if b.get('confidence',0)<.85:continue
            e=points(a['points'],b['points'],cal,times)
            if not all(k in e for k in PALM) or len(e)<12:continue
            p={k:v.position_m for k,v in e.items()}
            width=np.linalg.norm(p['5']-p['17'])
            length=np.linalg.norm(p['0']-p['9'])
            if not .035<=width<=.14 or not .035<=length<=.15:continue
            if max(np.linalg.norm(v-p['0']) for v in p.values())>.30:continue
            # Prefer geometry supported by many joints and small reprojection error.
            score=float(np.median([v.rms_px for v in e.values()]))+.12*(21-len(e))
            candidates[i,j]=(score,e)
    matches=[]
    for (i,j),(score,e) in sorted(candidates.items()):
        row=sorted(v[0] for (x,y),v in candidates.items() if x==i)
        col=sorted(v[0] for (x,y),v in candidates.items() if y==j)
        if score!=row[0] or score!=col[0]:continue
        if len(row)>1 and row[1]-score<.75 or len(col)>1 and col[1]-score<.75:continue
        matches.append((i,j,e))
    return matches
