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

## Offline milestone: calibrated RGB/RGB-D skeleton observations

- `spatial.py`: calibrated camera intrinsics/extrinsics, metric optical-axis depth back-projection, RGB triangulation and conservative depth fusion/fallback. Input must already be registered, undistorted, timestamp-aligned and associated to the same person/joint. A single RGB view does not produce measured metric depth. Single RGB-D can produce an uncorroborated depth measurement; depth discontinuities and false keypoints still require robust gating.
- `simulate.py`: deterministic 17-joint moving skeleton with configurable Gaussian pixel/depth noise, random missing observations and gross errors, plus capture skew. This is an observation-level simulator, not rendering or neural detector validation. The same RGB random sequence is used when comparing depth variants of the same rig. Results compare a fixed depth blend and RGB-first fallback; neither is a calibrated covariance estimator.
- `capture.py`: bounded RGB capture smoke-test adapter using FFmpeg, defaults to synthetic test pattern. Explicit V4L2 device selection only. Records host arrival time, not exposure time; not suitable for precise camera synchronization. No body detector is connected yet.
- Reproduce: `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s research/opticaltrack -p 'test_*.py' -v`; `python3 research/opticaltrack/simulate.py --frames 120`; `python3 research/opticaltrack/capture.py --frames 30`.
- Physical test when a webcam is available: identify the correct capture-capable /dev/video node, verify advertised modes, then run `python3 research/opticaltrack/capture.py --device /dev/videoN --frames 30` with compatible width/height/FPS. Device permissions and actual streaming remain unverified. Do not start VR output.
- Next: paired multi-seed and held-out tests, temporal/skeletal outlier rejection, recorded observation replay, local pose detector and per-camera calibration, then synchronized actual capture. The synthetic errors are not expected real-world performance.

### First synthetic baseline (seed 42, 120 frames, 2,040 joints per configuration)

See `synthetic-baseline.json` for reproducible metrics. With three cameras, RGB-only yielded 86.42% coverage, 0.72 cm median and 1.42 cm P95 error. Adding depth with fixed blending yielded 91.27%, 0.83 cm and 1.82 cm; RGB-first depth fallback yielded 91.27%, 0.73 cm and 1.63 cm. Prefer evaluating fallback rather than assuming depth improves well-conditioned triangulation. Large worst-case errors remain (35.37 cm for these three-camera configurations; 91.77 cm for single depth). A temporal/skeletal gate is high priority before any VR integration. Single seed, ideal calibration and synthetic detector observations only; not a real Kinect performance claim. The strict timestamp gate intentionally rejects the 20 ms inter-camera-skew scenario. No physical capture, markerless detector or VR output has been tested.

## Learned components

See [MODEL_ADAPTERS.md](MODEL_ADAPTERS.md) for optional local CV and trained inference insertion points, experimental reliability filtering and relative depth calibration. Inferred and predicted measurements remain distinct from metric observations.

## Offline temporal tracking and replay

- `temporal.py`: two-sample cold-start/reacquisition confirmation, robust accepted-only velocity history, bounded predictions (100 ms default), explicit observation/prediction provenance. This expects time-aligned inputs; output timestamps are frame times, not camera exposure times. It cannot reject a coherent sequence of false observations in general. No runtime integration.
- `replay.py`: versioned local JSONL recordings of reconstructed joint observations, calibration/frame/clock labels, explicit null observations, monotonicity and timestamp validation, and deterministic replay. Not a raw image recorder or VR wire protocol; partial files can remain if recording fails. Rejects inferred/predicted input and will not overwrite an existing session.
- `temporal_experiment.py`: compare raw, fixed and existing trained gates, accepted observations and bounded predictions. Run from this directory with `OPENBLAS_NUM_THREADS=1 python3 temporal_experiment.py --frames 90`; add `--hybrid` for a separate fresh-seed comparison combining the previously trained gate with the temporal tracker. Reported runtime is the temporal update only and depends on the host. Synthetic observation-level experiment, not physical tracking or neural-detector evidence.
- First baseline: 9,180 joint opportunities per ordinary/stress split. Temporal total coverage 98.17% / 95.51% including predictions; observed-only coverage 81.53% / 76.08%. Stress predicted-only P95 error 11.41 cm, so predictions must remain distinguishable and are not appropriate as direct external metric corrections. The previous learned gate rejects more gross measured errors but retains fewer measurements under stress. Remaining cold starts, persistent false detections and velocity-model failures need skeletal priors and stronger validation.

Hybrid fresh-seed comparison (9,180 joint opportunities per split): ordinary raw/temporal-observed/hybrid-observed gross errors (>10 cm) 311/11/0, with hybrid measured coverage 77.11% and maximum measured error 9.42 cm. Stress raw/temporal-observed/hybrid-observed gross errors 252/19/5, with hybrid measured coverage 73.71% and maximum measured error 12.98 cm. Including predictions, hybrid coverage 96.25% ordinary and 92.97% stress; gross errors 48/91. Hybrid does not improve all-output stress gross error count (temporal alone 90) and reduces coverage. Keep modes experimental, preserve raw replay, and do not promote inferred/predicted coordinates to external metric measurements. Test new motion families and actual camera recordings before selecting production defaults.

## Biomechanical research direction

See [BIOMECHANICS.md](BIOMECHANICS.md) for scientific sources, limitations, subject-specific morphology, articulated inverse kinematics and motor-control research. `biomechanics.py` provides the first configurable articulated synthetic motion generator; the old point-motion simulator remains a baseline.

## Hybrid 2D and motion-profile candidates

See MODEL_ADAPTERS.md for the image-level hybrid detector/flow benchmark and the learned short-horizon motion-profile experiment. Both are experimental; neither changes the metric reconstruction defaults nor enables any VR output.

## Standalone offline pipeline

See [STANDALONE.md](STANDALONE.md) for the camera calibration, clock matching, rendered multi-camera demo, metric reconstruction and replay integration.

The local browser preview now supports rendered targets, metric replay, local single-camera video, explicitly selected Linux webcam (untested on hardware), and synchronized calibrated multi-video groups. Optional anatomical and inferred body-relative layers remain separate from observations. See STANDALONE.md for the survey CLI, recording controls and reproducible integration tests.
