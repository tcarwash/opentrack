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
    def detect(self,rgb,rows=()):
        """Find hands independently, with bounded wrist crops and global search."""
        import cv2
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);h,w=bgr.shape[:2]
        s=slots(rows)
        self.diagnostics={'wrist_slots':len(s),'searches':0,'palms':0,'pose_attempts':0,'pose_rejected':0,'accepted':0}
        # Wrist crops increase effective hand resolution. Without wrists, search
        # the whole view and alternate overlapping side crops.
        regions=[]
        for _,_,q,r in s[:4]:
            radius=int(np.clip(r*2.8,48,130));x,y=map(int,q)
            regions.append((max(0,x-radius),max(0,y-radius),min(w,x+radius),min(h,y+radius)))
        regions.append((0,0,w,h))
        if not s and w>=320:
            split=round(.58*w)
            phase=getattr(self,'phase',0);self.phase=1-phase
            regions.append((0,0,split,h) if phase==0 else (w-split,0,w,h))
        hands=[]
        for x0,y0,x1,y1 in regions:
            if min(x1-x0,y1-y0)<32:continue
            crop=bgr[y0:y1,x0:x1]
            image=cv2.convertScaleAbs(crop,alpha=1.8) if crop.mean()<85 else crop
            self.diagnostics['searches']+=1
            palms=self.palm.infer(image);self.diagnostics['palms']+=len(palms)
            for p in palms[:2]:
                p=np.asarray(p,float)
                if p.shape!=(19,) or not np.isfinite(p).all() or np.any(p[2:4]-p[:2]<8):continue
                palm_wrist=p[4:6]+[x0,y0]
                if any(np.linalg.norm(palm_wrist-np.asarray(a['points']['0']))<12 for a in hands):continue
                self.diagnostics['pose_attempts']+=1
                try:r=self.pose.infer(image,p.copy())
                except cv2.error:r=None
                if r is None:
                    self.diagnostics['pose_rejected']+=1;continue
                r=np.asarray(r,float)
                if r.shape!=(132,) or not np.isfinite(r).all() or r[-1]<.8:
                    self.diagnostics['pose_rejected']+=1;continue
                xy=r[4:67].reshape(21,3)[:,:2]+[x0,y0]
                valid=(xy[:,0]>=x0)&(xy[:,0]<x1)&(xy[:,1]>=y0)&(xy[:,1]<y1)
                if not valid[0] or valid.sum()<12 or np.max(np.ptp(xy[valid],axis=0))<10:
                    self.diagnostics['pose_rejected']+=1;continue
                if any(np.linalg.norm(xy[0]-np.asarray(a['points']['0']))<12 for a in hands):continue
                hands.append({'points':{str(i):xy[i].tolist() for i in np.flatnonzero(valid)},'confidence':float(r[-1]),'kind':'hand_neural'})
                if len(hands)>=4:break
            if len(hands)>=4:break
        self.diagnostics['accepted']=len(hands)
        return hands

    def infer(self,rgb,rows):
        return attach(rows,self.detect(rgb,rows))
