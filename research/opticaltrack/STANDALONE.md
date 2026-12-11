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
