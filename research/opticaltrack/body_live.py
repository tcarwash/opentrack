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
    def __init__(self,detector,*,max_people=4,hold_s=.5):
        self.detector=detector;self.max_people=max_people;self.hold=hold_s
        self.tracks={};self.next_id=1;self.last=None
    def update(self,rgb,t):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):raise ValueError('invalid time')
        self.last=t;h,w=rgb.shape[:2]
        candidates=[d for p in self.detector.infer(rgb) if (d:=convert(p,w,h)) is not None][:self.max_people]
        self.tracks={k:v for k,v in self.tracks.items() if t-v[0]<=self.hold}
        old=list(self.tracks);matches={};used=set()
        if old and candidates:
            c=np.array([[cost(self.tracks[k][1],d) for d in candidates] for k in old])
            # Unique reciprocal nearest matches with margin; no forced crossing.
            for i,k in enumerate(old):
                order=np.argsort(c[i]);j=order[0]
                col=np.argsort(c[:,j])
                if c[i,j]>.25 or col[0]!=i:continue
                if len(order)>1 and c[i,order[1]]-c[i,j]<.10:continue
                if len(col)>1 and c[col[1],j]-c[i,j]<.10:continue
                matches[int(j)]=k;used.add(k)
        rows=[]
        for j,d in enumerate(candidates):
            k=matches.get(j)
            if k is None:
                # Retire nearby unmatched tracks rather than assigning an
                # ambiguous detection to a previously held number later.
                for a in list(self.tracks):
                    if a not in used and cost(self.tracks[a][1],d)<=.25:del self.tracks[a]
                k=self.next_id;self.next_id+=1
            self.tracks[k]=(t,d)
            rows.append({'id':k,'landmarks':d.points,'relative_body':d.relative,'confidence':d.confidence,
                         'box':d.box.tolist(),'kind':'detector','relative_origin':'hips' if 'hip_midpoint' in d.relative else 'shoulders' if d.relative else None})
        return rows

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
