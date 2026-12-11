"""Single-person, calibrated RGB/RGB-D observation reconstruction.

All timestamps share a mapped clock. Depth is optical-axis Z in metres,
registered to the undistorted RGB pixel, NOT radial distance.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from geometry import Observation, triangulate


@dataclass(frozen=True)
class Camera:
    camera_id: str
    K: np.ndarray
    R: np.ndarray  # world -> camera; camera x right, y down, z forward
    t: np.ndarray

    def __post_init__(self):
        k, r, t = (np.array(a, dtype=float, copy=True) for a in (self.K,self.R,self.t))
        if (k.shape != (3,3) or r.shape != (3,3) or t.shape != (3,) or
            not all(np.isfinite(a).all() for a in (k,r,t)) or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(r), 1.) or
            not np.allclose(k[2], [0,0,1]) or min(k[0,0],k[1,1]) <= 0 or
            np.linalg.matrix_rank(k) != 3 or not self.camera_id):
            raise ValueError('invalid calibration')
        for name,a in zip(('K','R','t'),(k,r,t)):
            a.setflags(write=False)
            object.__setattr__(self,name,a)

    @property
    def projection(self):
        return self.K @ np.column_stack((self.R,self.t))

    def project(self, world):
        c = self.R @ world + self.t
        if c[2] <= 0:
            raise ValueError('point behind camera')
        q = self.K @ c
        return q[:2]/q[2], float(c[2])

    def backproject(self, pixel, depth_m):
        if np.shape(pixel) != (2,) or not np.isfinite([*pixel,depth_m]).all() or depth_m <= 0:
            raise ValueError('invalid depth or pixel')
        c = np.linalg.solve(self.K, [*pixel,1.]) * depth_m
        return self.R.T @ (c-self.t)


@dataclass(frozen=True)
class JointObservation:
    camera: Camera
    pixel: tuple[float,float]
    capture_s: float
    confidence: float = 1.
    depth_m: float | None = None
    depth_sigma_m: float = .025  # assumed model, not calibrated covariance


@dataclass(frozen=True)
class JointEstimate:
    position_m: np.ndarray
    capture_s: float
    kind: str
    camera_ids: tuple[str,...]


def reconstruct(observations, *, max_skew_s=.012, depth_gate_m=.12, depth_blend=.5):
    """Conservative metric estimate, or None. Input must refer to same joint/person.

    Conflicting depth is not averaged blindly. RGB geometry remains usable when
    independently supported. No monocular RGB depth inference.
    """
    if not np.isfinite([max_skew_s,depth_gate_m,depth_blend]).all() or max_skew_s < 0 or depth_gate_m <= 0 or not 0 <= depth_blend <= 1:
        raise ValueError('invalid gates')
    obs = list(observations)
    ids = [o.camera.camera_id for o in obs]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate camera')
    for o in obs:
        if (np.shape(o.pixel) != (2,) or not np.isfinite([*o.pixel,o.capture_s,o.confidence,o.depth_sigma_m]).all()
                or not 0 <= o.confidence <= 1 or o.depth_sigma_m <= 0):
            raise ValueError('invalid observation')
    obs = [o for o in obs if o.confidence >= .25]
    if not obs or max(o.capture_s for o in obs)-min(o.capture_s for o in obs)>max_skew_s:
        return None
    rgb = triangulate([Observation(o.camera.camera_id,o.camera.projection,o.pixel,o.capture_s,o.confidence)
                       for o in obs], max_skew_s=max_skew_s)
    depths = [(o,o.camera.backproject(o.pixel,o.depth_m)) for o in obs
              if o.depth_m is not None and np.isfinite(o.depth_m) and o.depth_m > 0]
    def supports(x):
        result = []
        for o in obs:
            try:
                uv,_ = o.camera.project(x)
            except ValueError:
                continue
            if np.linalg.norm(uv-o.pixel) <= 4.:
                result.append(o)
        return result

    if rgb is not None:
        # A depth measurement consistent with triangulation can improve a weak
        # baseline, but shared pixel errors are correlated. Use conservative
        # fixed blend, not a claimed optimal covariance fusion.
        agree = [(o,p) for o,p in depths if np.linalg.norm(p-rgb.position_m)<=depth_gate_m
                 and len(supports(p)) >= 2]
        if agree and depth_blend > 0:
            w = np.array([o.confidence/o.depth_sigma_m**2 for o,p in agree])
            dp = np.average([p for o,p in agree],axis=0,weights=w)
            x = (1-depth_blend)*rgb.position_m+depth_blend*dp
            supporting = supports(x)
            if len(supporting) >= len(rgb.camera_ids):
                return JointEstimate(x,float(np.mean([o.capture_s for o in supporting])),
                                     'rgbd_fused',tuple(o.camera.camera_id for o in supporting))
        return JointEstimate(rgb.position_m,rgb.timestamp_s,'triangulated',rgb.camera_ids)
    if not depths:
        return None
    # Find a mutually consistent depth cluster. Ambiguous two-way disagreement
    # is rejected; no selection based solely on detector confidence.
    candidates=[]
    for o,p in depths:
        group=[(d,q) for d,q in depths if np.linalg.norm(q-p)<=depth_gate_m]
        if any(np.linalg.norm(a[1]-b[1])>depth_gate_m for a,b in combinations(group,2)):
            continue
        if len(group) <= len(depths)/2:
            continue
        weights=[d.confidence/d.depth_sigma_m**2 for d,q in group]
        x=np.average([q for d,q in group],axis=0,weights=weights)
        supporting=supports(x)
        if len(supporting) <= len(obs)/2:
            continue
        support_ids={d.camera.camera_id for d in supporting}
        if any(d.camera.camera_id not in support_ids for d,q in group):
            continue
        candidates.append((len(group),len(supporting),x,supporting))
    if not candidates:
        return None
    _,_,x,supporting=max(candidates,key=lambda c:c[:2])
    return JointEstimate(x,float(np.mean([o.capture_s for o in supporting])),
                         'depth',tuple(o.camera.camera_id for o in supporting))


def reconstruct_skeleton(joints, **kwargs):
    """Return semantic joint IDs with metric estimates, None when unsupported."""
    return {name:reconstruct(observations, **kwargs) for name,observations in joints.items()}
