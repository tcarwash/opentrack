"""Experimental multi-view geometry; no camera or VR runtime dependency."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class Observation:
    camera_id: str
    projection: np.ndarray
    pixel: tuple[float, float]
    timestamp_s: float
    confidence: float = 1.0


@dataclass(frozen=True)
class Estimate:
    position_m: np.ndarray
    camera_ids: tuple[str, ...]
    rms_px: float
    timestamp_s: float
    covariance_m: np.ndarray | None = None


def _refine(obs, x0, *, iterations=3, huber_px=2.0):
    x = x0.copy()
    H = np.zeros((3, 3), dtype=float)
    for _ in range(iterations):
        H.fill(0.)
        g = np.zeros(3, dtype=float)
        ok = True
        for o in obs:
            P = o.projection
            p = P[:, :3] @ x + P[:, 3]
            if p[2] <= 1e-6:
                ok = False
                break
            r = p[:2] / p[2] - o.pixel
            J = (P[:2, :3] * p[2] - np.outer(p[:2], P[2, :3])) / (p[2] ** 2)
            err = float(np.linalg.norm(r))
            w = o.confidence * min(1., huber_px / max(err, 1e-9))
            H += w * (J.T @ J)
            g += w * (J.T @ r)
        if not ok:
            break
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(3), -g)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all() or np.linalg.norm(step) > .5:
            break
        cand = x + step
        if any((o.projection @ np.append(cand, 1.))[2] <= 1e-6 for o in obs):
            break
        x = cand
        if np.linalg.norm(step) < 1e-7:
            break
    # Compute final Jacobian precision matrix for analytical 3x3 covariance.
    H.fill(0.)
    for o in obs:
        P = o.projection
        p = P[:, :3] @ x + P[:, 3]
        if p[2] <= 1e-6:
            return x, None
        J = (P[:2, :3] * p[2] - np.outer(p[:2], P[2, :3])) / (p[2] ** 2)
        H += o.confidence * (J.T @ J)
    try:
        cov = np.linalg.inv(H + 1e-9 * np.eye(3))
    except np.linalg.LinAlgError:
        cov = None
    return x, cov


def _fit(obs):
    rows = []
    for o in obs:
        p = o.projection
        for row in (o.pixel[0] * p[2] - p[0], o.pixel[1] * p[2] - p[1]):
            norm = np.linalg.norm(row[:3])
            if norm <= 1e-12:
                return None
            rows.append(row * np.sqrt(o.confidence) / norm)
    _, _, vh = np.linalg.svd(rows)
    h = vh[-1]
    if abs(h[3]) < 1e-12:
        return None
    x = h[:3] / h[3]
    return x if np.all(np.isfinite(x)) else None


def _error(o, x):
    p = o.projection @ np.append(x, 1.)
    if p[2] <= 1e-9:
        return np.inf
    return float(np.linalg.norm(p[:2] / p[2] - o.pixel))


def _angle(a, b, x):
    rays = [x + np.linalg.solve(o.projection[:, :3], o.projection[:, 3]) for o in (a, b)]
    norms = [np.linalg.norm(r) for r in rays]
    if min(norms) < 1e-9:
        return 0.
    cosine = abs(np.dot(rays[0], rays[1]) / (norms[0] * norms[1]))
    return np.degrees(np.arccos(np.clip(cosine, 0., 1.)))


def triangulate(observations, *, max_skew_s=.012, max_error_px=4., min_angle_deg=2., min_confidence=.25):
    """Return None for unsupported geometry; timestamps must share a clock."""
    if not (np.isfinite([max_skew_s, max_error_px, min_angle_deg, min_confidence]).all() and
            max_skew_s >= 0 and max_error_px > 0 and 0 < min_angle_deg < 90 and 0 < min_confidence <= 1):
        raise ValueError('invalid thresholds')
    valid = []
    ids = set()
    for o in observations:
        p = np.asarray(o.projection, dtype=float)
        if o.camera_id in ids:
            raise ValueError('duplicate camera observation')
        ids.add(o.camera_id)
        if (p.shape != (3, 4) or not np.all(np.isfinite(p)) or
                np.linalg.matrix_rank(p[:, :3]) != 3 or np.shape(o.pixel) != (2,) or
                not np.isfinite([*o.pixel, o.timestamp_s, o.confidence]).all() or
                not 0 <= o.confidence <= 1):
            raise ValueError('invalid observation')
        if o.confidence >= min_confidence:
            valid.append(Observation(o.camera_id, p, o.pixel, o.timestamp_s, o.confidence))
    if len(valid) < 2 or max(o.timestamp_s for o in valid) - min(o.timestamp_s for o in valid) > max_skew_s:
        return None
    best = None
    for a, b in combinations(valid, 2):
        x = _fit([a, b])
        if x is None or _angle(a, b, x) < min_angle_deg:
            continue
        inliers = [o for o in valid if _error(o, x) <= max_error_px]
        if len(inliers) < 2:
            continue
        x = _fit(inliers)
        if x is None:
            continue
        x_ref, cov = _refine(inliers, x)
        if max(_error(o, x_ref) for o in inliers) <= max(_error(o, x) for o in inliers) + 1e-9:
            x = x_ref
        errors = [_error(o, x) for o in inliers]
        if max(errors) > max_error_px or max(_angle(i, j, x) for i, j in combinations(inliers, 2)) < min_angle_deg:
            continue
        rms = float(np.sqrt(np.mean(np.square(errors))))
        if cov is not None and len(inliers) > 2:
            cov = cov * max(1., rms ** 2)
        score = (len(inliers), -rms)
        if best is None or score > best[0]:
            best = score, Estimate(x, tuple(o.camera_id for o in inliers), rms, float(np.mean([o.timestamp_s for o in inliers])), cov)
    # A two-view consensus cannot resolve an outlier when extra views disagree.
    if best is None or (len(valid) > 2 and best[0][0] <= len(valid) / 2) or (len(valid) > 2 and best[0][0] < 3):
        return None
    return best[1]
