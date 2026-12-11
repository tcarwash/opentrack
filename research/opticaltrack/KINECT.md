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
