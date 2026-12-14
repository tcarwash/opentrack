"""Wrist-associated hand preview with bounded prior-hand recovery; no metric fusion."""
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
    def __init__(self,root='.local-models/hands',*,close_range=False,fast_search=False):
        root=Path(root)
        for name,digest in ASSETS.items():
            with (root/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('hand asset mismatch: '+name)
        p=_load_local(root/'mp_palmdet.py','opticaltrack_palm')
        h=_load_local(root/'mp_handpose.py','opticaltrack_hand')
        self.palm=p.MPPalmDet(str(root/'palm_detection_mediapipe_2023feb.onnx'))
        self.pose=h.MPHandPose(str(root/'handpose_estimation_mediapipe_2023feb.onnx'))
        self.missed_wrists=0;self.missed_hands=0;self.last_hands=[]
        self.search_counter=0;self.close_range=close_range;self.frame_index=0;self.fast_search=fast_search
    def detect(self,rgb,rows=()):
        """Find hands independently, with bounded wrist crops and global search."""
        import cv2
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);h,w=bgr.shape[:2]
        s=slots(rows)
        self.frame_index=getattr(self,'frame_index',0)+1
        self.diagnostics={'wrist_slots':len(s),'searches':0,'palms':0,'pose_attempts':0,'pose_rejected':0,'accepted':0}
        # Wrist crops increase effective hand resolution. Without wrists, search
        # the whole view and alternate overlapping side crops.
        regions=[]
        retry=self.missed_wrists>0 or self.missed_hands>0
        for _,_,q,r in s[:4]:
            radius=int(np.clip(r*2.8,91 if retry else 48,130));x,y=map(int,q)
            regions.append((max(0,x-radius),max(0,y-radius),min(w,x+radius),min(h,y+radius)))
        if retry and self.last_hands and (not s or len(s)<2):
            for hand in self.last_hands[:2 if not s else 1]:
                xy=np.asarray(list(hand['points'].values()),float)
                if not len(xy):continue
                lo=xy.min(axis=0);hi=xy.max(axis=0);center=(lo+hi)/2
                radius=int(np.clip(max(72.,.8*float(np.max(hi-lo)))+16*min(self.missed_hands,4),72,160))
                x,y=map(int,center)
                regions.append((max(0,x-radius),max(0,y-radius),min(w,x+radius),min(h,y+radius)))
        if s and len(s)<2 and w>=320:
            self.search_counter+=1
            if self.search_counter%3==0 or retry:
                split=round(.58*w)
                wrist_x=float(s[0][2][0])
                regions.append((w-split,0,w,h) if wrist_x< w/2 else (0,0,split,h))
        regions.append((0,0,w,h))
        if not s and w>=320:
            split=round(.58*w)
            phase=getattr(self,'phase',0);self.phase=1-phase
            regions.append((0,0,split,h) if phase==0 else (w-split,0,w,h))
        hands=[]
        if (getattr(self,'close_range',False) and not s and self.last_hands
                and self.missed_hands==0 and self.frame_index%3):
            predicted=self.refine_previous(bgr)
            if len(predicted)==len(self.last_hands):
                self.last_hands=predicted
                self.diagnostics.update(accepted=len(predicted),prior_refined=len(predicted))
                return predicted
        def _slots_satisfied():
            return bool(s) and all(any(np.linalg.norm(w-np.asarray(h['points']['0']))<=r for h in hands) for _,_,w,r in s)
        if getattr(self,'close_range',False) and not s:
            pad=round(max(w,h)*.25)
            regions.append((-pad,-pad,w+pad,h+pad))
        if getattr(self,'fast_search',False) and not s:
            # One global search per pass, with alternating recovery crops on
            # misses. Keep neural prior refinement and confidence gates intact.
            global_region=(0,0,w,h)
            alternatives=[r for r in regions if r!=global_region]
            regions=[global_region]
            if alternatives and self.frame_index%3==0:
                regions.append(alternatives[(self.frame_index//3)%len(alternatives)])
        for x0,y0,x1,y1 in regions:
            if _slots_satisfied():break
            if min(x1-x0,y1-y0)<32:continue
            padded=x0<0 or y0<0
            if padded:
                if hands and all(len(a['points'])>=18 for a in hands):continue
                crop=cv2.copyMakeBorder(bgr,-y0,y1-h,-x0,x1-w,cv2.BORDER_CONSTANT,value=(90,90,90))
            else:crop=bgr[y0:y1,x0:x1]
            image=cv2.convertScaleAbs(crop,alpha=1.8) if crop.mean()<85 else crop
            self.diagnostics['searches']+=1
            palms=self.palm.infer(image);self.diagnostics['palms']+=len(palms)
            for p in palms[:2]:
                p=np.asarray(p,float)
                if p.shape!=(19,) or not np.isfinite(p).all() or np.any(p[2:4]-p[:2]<8):continue
                palm_wrist=p[4:6]+[x0,y0]
                def near(a,point):
                    pts=np.asarray(list(a['points'].values()),float)
                    return np.linalg.norm(point-np.asarray(a['points']['0']))<max(12.,.12*float(np.linalg.norm(np.ptp(pts,axis=0))))
                if any(near(a,palm_wrist) and len(a['points'])>=18 for a in hands):continue
                self.diagnostics['pose_attempts']+=1
                try:r=self.pose.infer(image,p.copy())
                except cv2.error:r=None
                if r is None:
                    self.diagnostics['pose_rejected']+=1;continue
                r=np.asarray(r,float)
                if r.shape!=(132,) or not np.isfinite(r).all() or r[-1]<.8:
                    self.diagnostics['pose_rejected']+=1;continue
                xy=r[4:67].reshape(21,3)[:,:2]+[x0,y0]
                valid=(xy[:,0]>=max(0,x0))&(xy[:,0]<min(w,x1))&(xy[:,1]>=max(0,y0))&(xy[:,1]<min(h,y1))
                if not valid[0] or valid.sum()<12 or np.max(np.ptp(xy[valid],axis=0))<10:
                    self.diagnostics['pose_rejected']+=1;continue
                candidate={'points':{str(i):xy[i].tolist() for i in np.flatnonzero(valid)},'confidence':float(r[-1]),'kind':'hand_neural'}
                duplicate=next((i for i,a in enumerate(hands) if near(a,xy[0])),None)
                if duplicate is not None:
                    if len(candidate['points'])>len(hands[duplicate]['points']):hands[duplicate]=candidate
                    continue
                hands.append(candidate)
                if len(hands)>=4:break
            if len(hands)>=(2 if getattr(self,'fast_search',False) else 4):break
        # A periodic global scan can miss a hand even though the local
        # landmark model still sees it. Refine only when necessary, and
        # merge fresh, distinct observations, never cached landmarks.
        if getattr(self,'close_range',False) and not s and len(hands)<len(self.last_hands) and self.missed_hands==0:
            for a in self.refine_previous(bgr):
                pts=np.asarray(list(a['points'].values()),float)
                threshold=max(12.,.16*float(np.linalg.norm(np.ptp(pts,axis=0))))
                if all(np.linalg.norm(np.asarray(a['points']['0'])-np.asarray(b['points']['0']))>=threshold for b in hands):
                    hands.append(a)
                if len(hands)>=len(self.last_hands):break
        self.missed_wrists=min(3,self.missed_wrists+1) if s and len(hands)<len(s) else 0
        if hands:self.last_hands=[{**hand,'points':dict(hand['points'])} for hand in hands];self.missed_hands=0
        else:self.missed_hands=min(8,self.missed_hands+1)
        self.diagnostics['accepted']=len(hands)
        return hands

    def refine_previous(self,bgr):
        # Prior landmarks propose a palm ROI; every accepted point comes
        # from a new neural inference, not a copied/held previous pose.
        import cv2
        h,w=bgr.shape[:2];out=[]
        for old in self.last_hands[:2]:
            try:
                pts=np.array([old['points'][str(k)] for k in (0,5,9,13,17,1,2)],float)
                lo,hi=pts.min(0),pts.max(0);scale=float(max(hi-lo))
                if scale<15:continue
                center=(lo+hi)/2;half=scale*.58
                palm=np.r_[center-half,center+half,pts.ravel(),1.]
                self.diagnostics['pose_attempts']+=1
                r=self.pose.infer(bgr,palm)
                if r is None:continue
                r=np.asarray(r,float)
                if r.shape!=(132,) or not np.isfinite(r).all() or r[-1]<.90:continue
                xy=r[4:67].reshape(21,3)[:,:2]
                valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
                if not valid[0] or valid.sum()<18 or not all(valid[k] for k in (4,5,8,9,17)):continue
                new=xy[[0,5,9,13,17,1,2]]
                ns=max(np.ptp(new,axis=0))
                if not .65<=ns/scale<=1.55 or np.linalg.norm(new[0]-pts[0])>.45*scale:continue
                if any(np.linalg.norm(xy[0]-np.asarray(a['points']['0']))<max(12.,.2*scale) for a in out):continue
                out.append({'points':{str(i):xy[i].tolist() for i in np.flatnonzero(valid)},'confidence':float(r[-1]),'kind':'hand_neural'})
            except (cv2.error,ValueError,KeyError,TypeError):continue
        return out

    def infer(self,rgb,rows):
        return attach(rows,self.detect(rgb,rows))
