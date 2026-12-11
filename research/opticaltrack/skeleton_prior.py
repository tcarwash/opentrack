"""Optional personalized bone-length gate; learns only from corroborated joints."""
from collections import deque
import numpy as np

EDGES=(('head','neck'),('neck','left_shoulder'),('neck','right_shoulder'),
       ('neck','pelvis'),('left_shoulder','right_shoulder'),('pelvis','left_hip'),
       ('pelvis','right_hip'),('left_hip','right_hip'))+tuple(
       (f'{s}_{a}',f'{s}_{b}') for s in ('left','right')
       for a,b in [('shoulder','elbow'),('elbow','wrist'),('hip','knee'),
                   ('knee','ankle'),('ankle','toe')])


class BoneGate:
    def __init__(self,min_samples=12):
        if not isinstance(min_samples,int) or not 3<=min_samples<=90:
            raise ValueError('invalid sample count')
        self.min_samples=min_samples
        self.samples={edge:deque(maxlen=90) for edge in EDGES}

    @staticmethod
    def trusted(e):
        return e is not None and len(e.camera_ids)>=3 and e.kind=='triangulated'

    def update(self, estimates):
        rejected=set()
        # Compare weaker measurements only against independently corroborated
        # neighboring estimates. Do not decide which of two weak joints is wrong.
        for edge,h in self.samples.items():
            a,b=(estimates.get(n) for n in edge)
            if a is None or b is None: continue
            distance=float(np.linalg.norm(a.position_m-b.position_m))
            if len(h)>=self.min_samples:
                center=float(np.median(h)); mad=float(np.median(np.abs(np.asarray(h)-center)))
                gate=max(.065,4*1.4826*mad,.18*center)
                if abs(distance-center)>gate:
                    if self.trusted(a) and not self.trusted(b): rejected.add(edge[1])
                    if self.trusted(b) and not self.trusted(a): rejected.add(edge[0])
            if self.trusted(a) and self.trusted(b) and .015<distance<1.5:
                h.append(distance)
        return {n:None if n in rejected else e for n,e in estimates.items()}


class AdaptiveHorizon:
    """Shorten extrapolation as velocity becomes inconsistent; never extend cap."""
    def __init__(self, cap=.10):
        if not np.isfinite(cap) or cap<=0: raise ValueError('invalid cap')
        self.cap=cap

    def __call__(self,h):
        if len(h)<3: return min(self.cap,.034)
        v=np.array([(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(h,list(h)[1:])])
        spread=float(np.median(np.linalg.norm(v-np.median(v,axis=0),axis=1)))
        speed=float(np.linalg.norm(np.median(v,axis=0)))
        return min(self.cap,max(.034,.10/(1+spread+speed*.25)))
