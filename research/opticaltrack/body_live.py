"""Live multi-person image landmarks and separate body-relative skeletons.
Track numbers are short-lived spatial associations, never identity claims.
No metric room reconstruction or invented hidden joints.
"""
from dataclasses import dataclass
import numpy as np
from zoo_pose import semantic_pixels
from hybrid_pose import ImageTrack
from relative_preview import relative_points
from video_preview import IMAGE_EDGES
from body_continuity import torso_cost,ArmConsistency,TORSO

@dataclass
class Detection:
    points:dict
    relative:dict
    confidence:float
    box:np.ndarray

def convert(pose,w,h,threshold=.5):
    p=np.asarray(pose.pixels,float)
    if p.shape!=(33,4) or not np.isfinite(p).all() or not np.isfinite(pose.confidence) or pose.confidence<.5:return None
    v=(p[:,2:].min(axis=1)>=threshold)&(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)
    # Exclude out-of-frame points before creating derived midpoints.
    q=p.copy();q[~v,2:]=0
    points={n:a[:2].tolist() for n,a in semantic_pixels(q,threshold).items()}
    # Body output needs torso support, not just a cluster of facial landmarks.
    torso={'left_shoulder','right_shoulder','left_hip','right_hip'}
    if len(points)<4 or len(torso&points.keys())<2:return None
    xy=np.asarray(list(points.values()))
    lo=xy.min(axis=0);hi=xy.max(axis=0)
    if np.max(hi-lo)<20:return None
    track=ImageTrack(p[:,:2],v,'detector',0.,0.,'current_frame')
    inferred=relative_points(pose,track)
    if not inferred and v[11] and v[12]:
        # Seated/upper-body fallback: a shoulder-centered inferred skeleton,
        # not an observed hip or full-body pose.
        from zoo_pose import LANDMARKS
        b=np.asarray(pose.relative_body,float)
        if b.shape==(33,3) and np.isfinite(b).all():
            b=(b-(b[11]+b[12])/2)*[1.,-1.,-1.]
            if np.max(np.linalg.norm(b,axis=1))<=5:
                inferred={n:{'p':b[i].tolist(),'kind':'inferred'} for n,i in LANDMARKS.items() if v[i]}
                if v[0]:inferred['nose']={'p':b[0].tolist(),'kind':'inferred'}
                inferred['shoulder_midpoint']={'p':[0.,0.,0.],'kind':'inferred'}
    return Detection(points,inferred,float(pose.confidence),np.r_[lo,hi])

def cost(a,b):
    common=sorted(set(a.points)&set(b.points))
    if len(common)<3:return float('inf')
    span=max(30.,np.linalg.norm(a.box[2:]-a.box[:2]),np.linalg.norm(b.box[2:]-b.box[:2]))
    ds=np.array([np.linalg.norm(np.asarray(a.points[k])-b.points[k])/span for k in common])
    return float(np.median(ds))

class BodyLive:
    def __init__(self,detector,*,max_people=4,hold_s=.5,recover=True,confirm_frames=1,hand_tracker=None):
        self.detector=detector;self.max_people=max_people;self.hold=hold_s;self.recover=bool(recover);self.recovery_attempts=0;self.recovery_accepted=0
        self.hand_tracker=hand_tracker;self.confirm_frames=confirm_frames;self.hits={};self.suppressed=0;self.tracks={};self.arm_checks={};self.next_id=1;self.last=None;self.detector_diagnostics={}
    def update(self,rgb,t):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid time')
        self.last=t;h,w=rgb.shape[:2]
        candidates=[d for p in self.detector.infer(rgb) if (d:=convert(p,w,h)) is not None][:self.max_people]
        self.detector_diagnostics=dict(getattr(self.detector,"diagnostics",{}))
        self.tracks={k:v for k,v in self.tracks.items() if t-v[0]<=self.hold}
        self.arm_checks={k:v for k,v in self.arm_checks.items() if k in self.tracks}
        self.hits={k:v for k,v in self.hits.items() if k in self.tracks}
        recovered=set()
        # A single bounded retry per frame for a recently missing torso.
        # Avoid cutting off raised arms: retain the full image height.
        if self.recover and len(candidates)<self.max_people:
            for seen,d in sorted(self.tracks.values(),key=lambda v:v[0],reverse=True):
                if t-seen>.25 or any(torso_cost(d,c)<=.25 for c in candidates):continue
                torso=np.array([d.points[k] for k in TORSO if k in d.points])
                if len(torso)<2:continue
                center=float(np.mean(torso[:,0]))
                extent=max(100.,float(np.max(np.linalg.norm(torso[:,None]-torso[None,:],axis=2)))*2.2)
                x0=max(0,int(center-extent));x1=min(w,int(center+extent))
                if not 120<=x1-x0<=.9*w:continue
                self.recovery_attempts+=1
                from zoo_pose import PoseObservation
                matches=[]
                for p in self.detector.infer(rgb[:,x0:x1]):
                    q=np.asarray(p.pixels,float).copy()
                    inside=(q[:,0]>=0)&(q[:,0]<x1-x0)&(q[:,1]>=0)&(q[:,1]<h)
                    q[~inside,2:]=0;q[:,0]+=x0
                    c=convert(PoseObservation(q,p.relative_body,p.confidence),w,h)
                    if c is not None and torso_cost(d,c)<=.20 and not any(torso_cost(c,a)<=.18 for a in candidates):matches.append(c)
                if len(matches)==1:
                    recovered.add(len(candidates));candidates.append(matches[0]);self.recovery_accepted+=1
                break
        old=list(self.tracks);matches={};used=set()
        if old and candidates:
            c=np.array([[torso_cost(self.tracks[k][1],d) for d in candidates] for k in old])
            # Unique reciprocal nearest matches with margin; no forced crossing.
            for i,k in enumerate(old):
                order=np.argsort(c[i]);j=order[0]
                col=np.argsort(c[:,j])
                if not np.isfinite(c[i,j]) or c[i,j]>.25 or col[0]!=i:continue
                if len(order)>1 and c[i,order[1]]-c[i,j]<.10:continue
                if len(col)>1 and c[col[1],j]-c[i,j]<.10:continue
                matches[int(j)]=k;used.add(k)
        rows=[];seen=set();self.suppressed=0
        for j,d in enumerate(candidates):
            k=matches.get(j)
            if k is None:
                # Do not turn an ambiguous duplicate of an existing body into
                # another displayed person or retire a confirmed track.
                if any(torso_cost(a,d)<=.25 for _,a in self.tracks.values()):
                    self.suppressed+=1;continue
                k=self.next_id;self.next_id+=1
            self.tracks[k]=(t,d);seen.add(k)
            self.hits[k]=min(self.confirm_frames,self.hits.get(k,0)+1)
            if self.hits[k]<self.confirm_frames:
                self.suppressed+=1;continue
            check=self.arm_checks.setdefault(k,ArmConsistency())
            suspect=check.check(d.relative)
            # Retain raw image landmarks; distinguish suspect inferred arm joints.
            relative={n:{**v,'kind':'suspect' if n in suspect else v['kind']} for n,v in d.relative.items()}
            rows.append({'id':k,'landmarks':d.points,'relative_body':relative,'suspect_joints':sorted(suspect),'confidence':d.confidence,
                         'box':d.box.tolist(),'kind':'detector_recovery' if j in recovered else 'detector','relative_origin':'hips' if 'hip_midpoint' in d.relative else 'shoulders' if d.relative else None})
        for k in list(self.hits):
            if k not in seen and self.hits[k]<self.confirm_frames:
                self.hits.pop(k);self.tracks.pop(k,None);self.arm_checks.pop(k,None)
        self.detector_diagnostics['unconfirmed_or_ambiguous']=self.suppressed
        if self.hand_tracker:
            hands=self.hand_tracker.infer(rgb,rows)
            for row in rows:row['hands']=[h for h in hands if h['body_id']==row['id']]
            self.detector_diagnostics['attached_hands']=len(hands)
        return sorted(rows,key=lambda r:r['id']) if self.confirm_frames>1 else rows

def flatten(rows):
    points={};edges=[]
    for row in rows:
        prefix=f"body{row['id']}:"
        points.update({prefix+k:v for k,v in row['landmarks'].items()})
        edges.extend((prefix+a,prefix+b) for a,b in IMAGE_EDGES)
    return points,edges

class TiledBodyDetector:
    """Bounded overlapping crops; deduplicate overlapping current detections."""
    def __init__(self,detector,max_people=4):
        self.detector=detector;self.max_people=max_people
    def infer(self,rgb):
        from zoo_pose import PoseObservation
        h,w=rgb.shape[:2]
        candidates=[]
        # Full frame and two overlapping horizontal crops for wide scenes.
        # No crop-only hallucinations outside the crop's actual image extent.
        split=round(w*.55)
        regions=[(0,w),(0,split),(w-split,w)] if w>=320 else [(0,w)]
        for x0,x1 in regions:
            for p in self.detector.infer(rgb[:,x0:x1]):
                q=np.asarray(p.pixels,float).copy()
                inside=(q[:,0]>=0)&(q[:,0]<x1-x0)&(q[:,1]>=0)&(q[:,1]<h)
                q[~inside,2:]=0;q[:,0]+=x0
                pose=PoseObservation(q,p.relative_body,p.confidence)
                d=convert(pose,w,h)
                if d is None:continue
                # Prefer candidates with more visible joints and higher score.
                rank=(len(d.points),d.confidence)
                candidates.append((rank,d,pose))
        candidates.sort(key=lambda x:x[0],reverse=True)
        selected=[]
        for _,d,p in candidates:
            if any(cost(d,a)<.12 for a,_ in selected):continue
            selected.append((d,p))
            if len(selected)>=self.max_people:break
        return [p for _,p in selected]
