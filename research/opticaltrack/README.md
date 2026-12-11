# OpticalTrack research core

Goal: a standalone, local-first optical spatial tracker, usable with ordinary webcams, without VR hardware, and optionally as an independent measurement source for the Rift S runtime. OpenTrack remains an upstream-compatible head-tracking front end; its six-element Pose API is not a skeleton API. Keep the spatial engine independent and bridge only the selected head pose back into OpenTrack.

## Architecture and research milestones

1. Capture adapters: one or many webcams, independently timestamped frames, configurable exposure and bounded queues; calibrate intrinsics, lens distortion, and camera-to-world transforms. A single camera gives inferred depth, not verified metric 3D.
2. Detector adapters: body keypoints, hands, face, headset/controller rigid bodies, printed fiducials. Support markerless, marker-assisted and mixed operation; evaluate model licensing separately. No cloud inference requirement.
3. Time alignment and multi-view association: per-camera clock mapping, exposure timestamps, identity association, epipolar and reprojection gating; never combine unrelated people or asynchronous motion without compensation.
4. Spatial estimation: robust triangulation, bone constraints and optional temporal filtering. Distinguish observed, inferred, predicted and unavailable joints; do not invent visible tracking during occlusion. Rigid objects use quaternion orientations and independent covariance.
5. Standalone UI: camera discovery, calibration, live skeleton view, recording/replay, latency and tracking quality panels. Output to animation, robotics, flight sims and VR via adapters. Multiple people are a later research target.
6. Rift S integration: optional external absolute observations, not mapped/smoothed OpenTrack joystick coordinates. Calibrate room-to-runtime transform and timebase; use innovations, freshness and uncertainty gates; never replace the high-rate IMU or silently change tracking origin. Begin with replay, then shadow mode, then opt-in fusion. Leave existing runtime untouched until validated.

## Measurement contract (proposed v0)

Right-handed world coordinates in metres, +Y up, +X right, +Z backward relative to a calibrated forward view. Explicit calibration ID, source ID, sequence, capture timestamp and clock domain, track ID, semantic joint/rigid-body ID, position and optional orientation (unit quaternion xyzw), validity, observation kind, and uncertainty/covariance when empirically calibrated. Receiver must reject unknown frames/timebases, stale/out-of-order samples, and invalid values. A body joint is a position observation; it is not automatically a 6DoF rigid-body pose. Single-view inferred points must not masquerade as metric measurements. Recording should preserve timestamps and detector observations to enable deterministic offline experiments.

## First prototype

`geometry.py` performs synchronized multi-view point triangulation with pair hypotheses, reprojection consensus, minimum ray-angle and positive-depth checks. Projection matrices must map world metres to undistorted pixel coordinates, in the form K[R|t] with positive camera depth. Callers supply same-person, same-joint observations. No camera capture or neural inference is implemented yet. Reprojection RMS is a diagnostic, not calibrated covariance. Two cameras alone cannot identify which observation is wrong; use three or more for outlier tolerance. No uncalibrated monocular fallback. Run `python3 -m unittest discover -s research/opticaltrack -p 'test_*.py' -v` from the repo root (NumPy required).

## Acceptance targets

Measure metric joint error, rigid pose error, effective end-to-end latency and jitter, missed-track duration, identity swaps, recovery time and compute cost. Benchmark 1/2/3+ cameras, different baselines, clock skew, motion blur, lighting, occlusion and frame drops. Compare raw triangulation to temporal and skeletal constraints with held-out recorded data. Keep physical VR output disabled until coordinate/time conventions and failure behavior are verified.

## RGB-D and Kinect support

Support both Xbox 360 and Xbox One Kinect sensors as optional first-class metric depth sources, including mixed webcam/Kinect rigs. See [Kinect and RGB-D roadmap](KINECT.md) for backend, calibration, interference, skeletal fusion and standalone/Rift S acceptance milestones.
