"""Wrist-associated 21-point hand preview; no metric body/hand fusion."""
import hashlib
from pathlib import Path
import numpy as np
from zoo_pose import _load_local

ASSETS={
 'mp_handpose.py':'7d67bfc645f8807496af26b8f393e084d72113cf5293a520b0e9905e9a331aa5',
 'mp_palmdet.py':'f06ce44a9b77e12b49d72416388829fd1a481ffe7a516d914e5a8c6ca50710be',
 'palm_detection_mediapipe_2023feb.onnx':'78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c',
 'handpose_estimation_mediapipe_2023feb.onnx':'db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c',
}
EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]

def slots(rows):
    out=[]
    for row in rows:
        p=row['landmarks']
        for side in ('left','right'):
            w=p.get(side+'_wrist');e=p.get(side+'_elbow')
            if w is None:continue
            forearm=float(np.linalg.norm(np.asarray(w)-e)) if e is not None else 40.
            out.append((row['id'],side,np.asarray(w,float),max(15.,min(90.,.5*forearm))))
    return out

def attach(rows,hands):
    """Unique reciprocal wrist proximity; no inferred handedness override."""
    s=slots(rows)
    if not s or not hands:return []
    c=np.array([[np.linalg.norm(w-np.asarray(h['points']['0']))/r for h in hands] for _,_,w,r in s])
    out=[]
    for i,(body,side,w,r) in enumerate(s):
        order=np.argsort(c[i]);j=int(order[0]);col=np.argsort(c[:,j])
        if c[i,j]>1 or col[0]!=i:continue
        if len(order)>1 and c[i,order[1]]-c[i,j]<.25:continue
        if len(col)>1 and c[col[1],j]-c[i,j]<.25:continue
        out.append({**hands[j],'body_id':body,'side':side})
    return out

class HandLive:
    def __init__(self,root='.local-models/hands'):
        root=Path(root)
        for name,digest in ASSETS.items():
            with (root/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('hand asset mismatch: '+name)
        p=_load_local(root/'mp_palmdet.py','opticaltrack_palm')
        h=_load_local(root/'mp_handpose.py','opticaltrack_hand')
        self.palm=p.MPPalmDet(str(root/'palm_detection_mediapipe_2023feb.onnx'))
        self.pose=h.MPHandPose(str(root/'handpose_estimation_mediapipe_2023feb.onnx'))
    def infer(self,rgb,rows):
        import cv2
        if not slots(rows):return []
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);h,w=bgr.shape[:2]
        # Full-image palm search once, bounded to four candidates near wrists.
        candidates=[]
        s=slots(rows)
        for p in self.palm.infer(bgr):
            p=np.asarray(p,float)
            if p.shape!=(19,) or not np.isfinite(p).all() or np.any(p[2:4]-p[:2]<8):continue
            if not any(np.linalg.norm(p[4:6]-q)<=2*r for _,_,q,r in s):continue
            candidates.append(p)
        hands=[]
        for p in candidates[:4]:
            try:r=self.pose.infer(bgr,p.copy())
            except cv2.error:continue
            if r is None:continue
            r=np.asarray(r,float)
            if r.shape!=(132,) or not np.isfinite(r).all() or r[-1]<.8:continue
            xy=r[4:67].reshape(21,3)[:,:2]
            valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
            if not valid[0] or valid.sum()<12:continue
            if np.max(np.ptp(xy[valid],axis=0))<10:continue
            points={str(i):xy[i].tolist() for i in np.flatnonzero(valid)}
            if any(np.linalg.norm(xy[0]-np.asarray(a['points']['0']))<12 for a in hands):continue
            hands.append({'points':points,'confidence':float(r[-1]),'kind':'hand_neural'})
        return attach(rows,hands)
