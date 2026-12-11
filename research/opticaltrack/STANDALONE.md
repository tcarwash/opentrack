# Standalone integration checkpoint

The offline pipeline connects versioned camera calibration, clock mapping, bounded timestamp matching, per-camera 2D landmark inputs, metric triangulation, temporal tracking, recording and the HTML replay viewer. The input must already be associated to the same person; a neural adapter preserves detector landmark semantics (nose and shoulder/hip midpoint are not anatomical centers). The rendered demo uses colored targets instead of neural human detection. No live capture or VR connection.

## Calibration and time
- calibration.py stores native image dimensions, distortion, K/R/t, and a canonical SHA-256 calibration ID; world coordinates are right-handed metres Y-up, camera optical coordinates x right/y down/z forward. Distorted input landmarks are undistorted prior to reconstruction.
- room_calibration.py optionally estimates extrinsics from independently measured noncoplanar room targets and known intrinsics. RANSAC fit and disjoint noncoplanar holdout target reprojection checks; synthetic distortion and pose tests, not a physical calibration. Planar-only target setup, intrinsic estimation, global bundle adjustment and physical calibration workflow remain pending.
- synchronization.py fits affine clock maps from independent ordered timing anchors, rejects inconsistent anchors, includes declared clock uncertainty in pairwise matching, and consumes each frame once. Clock fit uncertainty is a specified residual budget, not a validated prediction interval. No automatic drift recalibration, extrapolation uncertainty or exposure clock recovery. Matcher is greedy and anchor-driven; caller must buffer enough future secondary frames before matching. Hardware arrival timestamps are explicitly rejected by pipeline.py.

## Reproduce
From research/opticaltrack with optional OpenCV environment:
```sh
OPENBLAS_NUM_THREADS=1 .local-models/venv/bin/python standalone_demo.py --frames 90 --output .local-models/standalone-demo-new
```
Choose a new output directory. Generated calibration.json, first-frame PNGs per camera, session.jsonl, viewer.html and report.json. Open viewer.html in a browser for local replay. No files leave the computer. Baseline in standalone-baseline.json: 90 frames, 84 four-camera groups, six two-camera groups due to deliberate skew, 99.08% metric coverage, 3.19 mm P95 and 19.50 mm maximum error on synthetic color centroids. 174 ms median sequential processing (including simulation rendering and color extraction); not real-time or a human tracking accuracy benchmark. No actual camera clock calibration. Viewer export verified, not visually checked. Existing depth and experimental anatomy/async modules are not yet integrated into this baseline.

Next: real camera calibration workflow, recorded multiview video and associated neural detections, bounded worker per camera, standalone live preview, measured vs inferred external tracking contract and shadow-mode validation. Do not enable Oculus fusion until clock, frame, covariance and failure handling have been tested.

## Printable room markers

The six-target A4 vector sheet is [room-targets-a4.svg](room-targets-a4.svg). Print actual size (100%, no fit-to-page), verify the 100 mm reference line and measure the actual black square edge; use the measured size in the room model. Each ID is a DICT_4X4_50 marker, nominally 70 mm square. Keep the white margin. IDs 0–2 are proposed fit markers, 3–5 independent validation markers. Mount each group at different depths so its measured corners are noncoplanar. The upright orientation and position of each physical marker must be surveyed in the common room frame; the sheet alone does not establish camera pose or absolute scale.

marker_calibration.py provides marker_corners(center,right,up,size_m), fit_image(...) using the known world corners of distinct fit/check marker groups, and a print-sheet generator. Camera intrinsics and lens distortion must already be known. Six rendered markers with 250 mm sides (not the printed sheet size) in a 960x720 synthetic camera image produced 12 fit inliers, 0.511 px fit RMS, 0.506 px holdout RMS, 0.822 px holdout maximum, 4.39 mm camera-center error and 0.0742 degree rotation error. Deliberately shifting a holdout marker by 80 mm caused rejection. This tests the image-to-pose path, not physical survey precision, printer output, real lens calibration or long-term room stability. The generated SVG is validated as XML; physical printing has not been tested. See marker-calibration-baseline.json.

## Local external tracking shadow protocol v1

external_tracking.py defines opticaltrack.external-position JSON datagrams, explicitly in right-handed metres Y-up and shared host monotonic seconds. Includes session/calibration identifiers, monotonic sequence and capture time, synthetic flag, per-joint position/time and supporting camera IDs. Only triangulated positions with at least two camera IDs are encoded. No inferred depth, prediction, anatomical correction, quaternion or calibrated covariance is provided. A receiver rejects stale/future, duplicate/out-of-order, incompatible, malformed and synthetic packets by default, with synthetic opt-in for offline tests. Sender is IPv4 loopback-only; this is a local trusted-process protocol, not authenticated or suitable for an untrusted network. Calibration IDs identify matching parameters, not sender authenticity. Receiver must still establish a trusted calibration and common clock, apply independent validation, and not fuse these samples until hardware tests are complete.

shadow_demo.py exercises actual UDP loopback and replays existing synthetic observations with a single new monotonic epoch and deliberate 15 ms delivery offset. Run from research/opticaltrack:
```sh
.local-models/venv/bin/python shadow_demo.py .local-models/standalone-demo-01/calibration.json .local-models/standalone-demo-01/session.jsonl
```
90 packets, 1,516 position observations, maximum datagram 3,449 bytes, maximum measured send/receive/validation 0.354 ms on this host in the final run. Not capture-to-VR latency. No driver connected; no SteamVR or Rift S changes. See shadow-baseline.json.
