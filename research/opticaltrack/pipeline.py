"""Standalone calibrated multi-camera landmark pipeline.

Inputs are already-associated 2D landmarks in native image pixels and mapped
capture clocks. This does not claim exposure synchronization from arrival time.
Only independently triangulated observations enter the metric replay.
"""
from dataclasses import dataclass
import numpy as np
from calibration import Calibration
from synchronization import Matcher,TimedFrame
from spatial import JointObservation,reconstruct_skeleton
from temporal import TemporalTracker

@dataclass(frozen=True)
class Landmark:
    pixel: tuple[float,float]
    confidence: float=1.

@dataclass(frozen=True)
class PipelineFrame:
    capture_s: float
    cameras: tuple
    observations: dict
    tracks: dict

class Pipeline:
    def __init__(self,calibration:Calibration,anchor_id,*,max_skew_s=.012):
        if anchor_id not in calibration.by_id: raise ValueError('unknown anchor')
        if not 0<max_skew_s<=.012: raise ValueError('unsupported skew')
        self.calibration=calibration; self.anchor_id=anchor_id
        self.matcher=Matcher(calibration.by_id,max_skew_s=max_skew_s)
        self.tracker=TemporalTracker()
        self.skew=max_skew_s

    def push(self,camera_id,sequence,capture_s,landmarks,*,uncertainty_s=0.,timestamp_kind='mapped_exposure'):
        if timestamp_kind not in ('mapped_exposure','synthetic_exposure','declared_video_exposure'):
            raise ValueError('exposure timestamp required')
        c=self.calibration.by_id.get(camera_id)
        if c is None: raise ValueError('unknown camera')
        if not isinstance(landmarks,dict) or len(landmarks)>256: raise ValueError('invalid landmarks')
        clean={}
        for name,point in landmarks.items():
            if not isinstance(name,str) or not 0<len(name)<=100: raise ValueError('invalid landmark name')
            p=np.asarray(point.pixel,float)
            if p.shape!=(2,) or not np.isfinite([*p,point.confidence]).all() or not 0<=point.confidence<=1:
                raise ValueError('invalid landmark')
            if 0<=p[0]<c.width and 0<=p[1]<c.height and point.confidence>=.25:
                clean[name]=Landmark(tuple(p),float(point.confidence))
        self.matcher.push(TimedFrame(camera_id,sequence,capture_s,clean,uncertainty_s))

    def step(self):
        matched=self.matcher.match(self.anchor_id)
        if matched is None: return None
        t,frames=matched
        joints={}
        for frame in frames:
            c=self.calibration.by_id[frame.camera_id]
            # A single excessively uncertain exposure cannot contribute even
            # when it is the anchor. Pairwise skew was checked by Matcher.
            if frame.uncertainty_s>self.skew: continue
            names=list(frame.payload)
            if not names: continue
            pixels=c.undistort([frame.payload[n].pixel for n in names])
            for n,p in zip(names,pixels):
                joints.setdefault(n,[]).append(JointObservation(
                    c.camera,tuple(p),frame.capture_s,frame.payload[n].confidence))
        estimates=reconstruct_skeleton(joints,max_skew_s=self.skew,depth_blend=0.)
        return PipelineFrame(t,tuple(f.camera_id for f in frames),estimates,self.tracker.update(t,estimates))

def zoo_landmarks(pose,threshold=.5):
    """Adapter for the existing 33-point neural detector.

    Preserve raw landmark semantics; do not rename nose or derived midpoints
    as anatomical head/neck/pelvis centers. Caller owns person association.
    """
    from zoo_pose import semantic_pixels
    return {n:Landmark(tuple(p[:2]),float(min(p[2:])))
            for n,p in semantic_pixels(pose.pixels,threshold).items()}
