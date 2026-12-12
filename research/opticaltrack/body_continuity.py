"""Torso-based spatial association and cautious body-relative arm checks.

No fixed joint-angle limits: overhead reaches and crossed arms are valid.
Learn segment lengths only from current, accepted model landmarks.
"""
from collections import deque
import numpy as np

TORSO=('left_shoulder','right_shoulder','left_hip','right_hip')
ARMS=(('left_shoulder','left_elbow'),('left_elbow','left_wrist'),
      ('right_shoulder','right_elbow'),('right_elbow','right_wrist'))

def torso_cost(a,b):
    common=[k for k in TORSO if k in a.points and k in b.points]
    if len(common)<2:return float('inf')
    pa=np.asarray([a.points[k] for k in common]);pb=np.asarray([b.points[k] for k in common])
    # Use corresponding torso distances for scale, not moving wrists or feet.
    scale=max(30.,float(np.max(np.linalg.norm(pa[:,None]-pa[None,:],axis=2))),
              float(np.max(np.linalg.norm(pb[:,None]-pb[None,:],axis=2))))
    return float(np.median(np.linalg.norm(pa-pb,axis=1))/scale)

class ArmConsistency:
    def __init__(self):
        self.lengths={e:deque(maxlen=45) for e in ARMS}
    def check(self,relative):
        """Flag gross segment-length inconsistencies, without correcting or hiding raw 2D."""
        rejected=set()
        for a,b in ARMS:
            if a not in relative or b not in relative:continue
            length=float(np.linalg.norm(np.asarray(relative[a]['p'])-relative[b]['p']))
            hist=self.lengths[(a,b)]
            if not np.isfinite(length) or length<.025 or length>1.0:
                rejected.add(b);continue
            if len(hist)>=8:
                med=float(np.median(hist));mad=float(np.median(np.abs(np.asarray(hist)-med)))
                # Wide bound to accommodate model bias and normal motion.
                if abs(length-med)>max(.10,.55*med,5*1.4826*mad):
                    rejected.add(b);continue
            if a not in rejected:hist.append(length)
            else:rejected.add(b)
        return rejected
