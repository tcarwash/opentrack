# Kinect and heterogeneous RGB-D camera roadmap

Status: planned, no physical sensor validation yet. Support low-cost secondhand Xbox Kinect devices as first-class optional capture sources, not as a requirement for OpticalTrack. Preserve ordinary webcam-only operation, and allow mixed RGB/RGB-D rigs, with or without HMD/controllers.

## Hardware and drivers

- Kinect v1 (Xbox 360 / Kinect for Windows v1): OpenKinect libfreenect, USB 2, structured-light depth, RGB, optional tilt/accelerometer. Require appropriate external power/USB adapter. Record model/serial and check calibration, depth units and validity codes.
- Kinect v2 (Xbox One / Kinect for Windows v2): OpenKinect libfreenect2, USB 3, time-of-flight depth, RGB and IR, registered color/depth support. Require compatible power/USB adapter and host controller. Evaluate CPU/OpenGL/OpenCL processing as supported by local hardware.
- Future: other RGB-D sensors via the same adapter contract. No dependence on proprietary Microsoft skeleton SDKs. Check driver and model licensing before redistribution.

## Integration milestones

1. Define a capability-negotiated capture interface for color, IR, depth, timestamps, intrinsics, distortion, depth-to-color registration, calibration IDs and optional tilt state. Store raw and calibrated depth separately, with invalid-pixel mask and units. No hardware-specific types in spatial core.
2. Implement replayable synthetic RGB-D adapter and metric back-projection tests (coordinate convention, invalid/missing data, scale, occlusion, registration, time skew, depth discontinuities). Verify the calibrated optical-axis depth convention rather than assuming radial range. Add v1 and v2 hardware backends independently.
3. Run local markerless 2D body detection on color frames, recover depth robustly near joints with foreground-aware sampling, and fuse registered depth with triangulation from other cameras. Expose uncertainty; inferred joints cannot masquerade as measured points. Test hands, feet, occlusion, people overlap and marker-assisted rigid bodies.
4. Calibrate mixed rigs into one room frame. Evaluate RGB-D point clouds, floor plane, static room geometry and fiducials for persistent room registration; optional tilt must update/invalidate extrinsics. Test one Kinect plus webcams, two Kinects, and mixed v1/v2. Measure active-IR interference (structured-light pattern overlap or ToF crosstalk), invalid depth, USB bandwidth/controller sharing and clock drift. Permit disabling individual depth streams or changing placement if interference is severe; don't assume external emitter synchronization.
5. Add standalone skeleton/point-cloud preview, calibration and recording. Compare depth-only, RGB-only and mixed measurements against ground truth. Track accuracy, latency, missed observations and recovery, CPU/GPU cost. Reuse the versioned measurement contract for optional Rift S observations only after replay/shadow-mode validation. Do not send inferred skeleton points as rigid headset poses.

## References

- https://github.com/OpenKinect/libfreenect
- https://github.com/OpenKinect/libfreenect2

## Registered-depth adapter checkpoint

Implemented the device-independent portion of milestone 2: rgbd_capture.py defines rectified registered RGB and optical-Z depth frames with a validity mask, distinct mapped timestamps, calibration fingerprint and explicitly assumed depth noise. Joint sampling rejects insufficient support, invalid center pixels, depth discontinuities and RGB/depth skew. Point-cloud generation uses the calibrated camera model and returns no points on excessive skew. rgbd_replay.py stores explicit uint16 millimetres, masks and timestamps in local NPZ frames with a versioned calibration-linked manifest; it validates calibration and per-camera timestamp monotonicity. Local trusted archives only; no pickle loading.

rgbd_experiment.py exercised 90 synthetic replay frames with 22 rejected depth samples and an intentionally weak 8 cm RGB stereo baseline. P95 error: depth alone 9.32 mm (68 available), RGB alone 258.62 mm (89 available), existing mixed reconstruction 258.53 mm (90 available), experimental depth preference 147.43 mm (90 available). The depth policy uses registered depth if all available views independently reproject within a tighter pixel gate; it does not solve bad stereo fallback or guarantee correct surface depth. Keep it opt-in for experiments, not a default. The depth-surface fixture uses ideal registration and synthetic noise; no body/real Kinect accuracy claim.

Hardware backend availability probe on the desktop found no libfreenect/libfreenect2 in the dynamic linker cache or pkg-config and no freenect/pylibfreenect2 Python modules in the existing environment. No driver installation, device open, or raw Kinect registration was attempted. Native v1/v2 acquisition, factory calibration/registration, timestamp mapping and interference tests remain outstanding. The replay boundary is ready to receive registered frames from separately validated device adapters. See rgbd-baseline.json.

uncertainty.py adds an optional first-order projection-Jacobian stereo covariance model, conditional on assumed independent pixel noise and exact calibration. The gate rejects weakly observable triangulation when the largest modeled position standard deviation exceeds 60 mm, while depth preference checks its supplied axial noise estimate. Neither is a validated full uncertainty bound; detector association errors, depth surface errors, lateral pixel uncertainty on the depth branch, lens/extrinsic and timing uncertainty remain unmodeled. In the same weak-baseline synthetic replay, uncertainty-gated mode retained 68/90 estimates (all depth) with 9.32 mm P95; the 22 other frames abstained. This is an accuracy/coverage tradeoff, not a correction of the missing-depth samples. The experimental gate remains separate from the default reconstruction. Registered-depth cloud preview and replay are available using preview.py --rgbd-demo or --rgbd-replay; hardware drivers remain pending.
