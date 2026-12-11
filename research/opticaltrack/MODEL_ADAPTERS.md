# Local CV and trained-adapter research

All adapters are optional, versioned and independently benchmarked. Preserve the classical geometry baseline. Do not make an inferred or predicted pose look like an observed metric measurement. Model and weights licenses, preprocessing, coordinate conventions, supported hardware and latency must be tracked individually. No cloud dependency. No model downloads or runtime installs without deliberate selection.

## Insertion points and contracts

- Image preprocessing: RGB/IR/depth input plus capture metadata; optional low-light/blur models. Compare detector accuracy and added latency, not visual quality alone.
- 2D detector: per-person keypoints, confidence, source frame, image geometry. Classical ArUco/AprilTag and optical-flow baselines; investigate lightweight MediaPipe/MoveNet-style pose estimators and ONNX-compatible detectors. Headset/controller rigid-object detectors must be independently evaluated; skeletal keypoints alone do not provide orientation.
- Depth: distinguish metric sensor Z, stereo geometry, learned metric estimates, and relative depth/disparity. Evaluate lightweight monocular models, e.g. Depth Anything/MiDaS-style relative inverse depth only when model semantics match; model-derived depth stays inferred. Use independent calibrated anchors (Kinect, stereo, markers, room geometry) for scale/shift and hold-out validation. Never assume metric scale from one RGB image.
- Correspondence/calibration: classical feature/marker matches first; optional learned feature matching and human joint correspondence. Check reprojection, calibration stability, and multi-person association.
- Reliability: causal features from geometry, residuals, visibility and temporal history -> advisory score or rejection. Preserve raw estimates and rejected events. Do not treat uncalibrated classifier scores as covariance.
- Temporal: benchmark constant velocity, alpha-beta/Kalman, adaptive profile selection, and small temporal models; compare extrapolation horizons, jitter, lag, reacquisition, fast motion and stale-data behavior.
- Skeleton: body proportions and kinematic priors; infer occluded limbs with explicitly predicted/inferred validity and bounded horizon. No invented measurements.
- Room relocalization: geometric and learned image descriptors, floor/depth geometry, fiducials; evaluate drift, lighting and repeated-texture failures.
- Rift S: optional externally timestamped measurements only, with independent calibration and freshness/innovation gates. Learned outputs are advisory until separately validated; existing runtime unchanged.

## Current offline experiments

- adapters.py / adapter_experiment.py: train a small class-balanced logistic reliability classifier on synthetic observation sessions. Uses seven causal features, only past raw estimates and present observations, no truth at inference. Threshold chosen on separate validation sessions; held-out seed and faster/noisier stress sessions reported. Compare with raw and fixed temporal gate. Raw history can be contaminated by consecutive outliers; cold-start and real-world generalization remain open.
- depth_adapter.py: robust affine inverse-depth scale/shift from independent metric anchors, checks anchor spread, rejects out-of-range values and requires held-out validation. Outputs inferred depth only; no pretrained depth model or live integration yet.
- Next: real detector and depth model selection, pinned model artifacts and isolated environment, replayable image datasets, per-stage latency and compute budgets, calibrated confidence, depth discontinuity rejection, and robust temporal recovery. Prefer CPU-light model first; GPU acceleration optional. No physical camera or Oculus integration in this milestone.

### Reliability experiment checkpoint

Reproduce with `OPENBLAS_NUM_THREADS=1 python3 adapter_experiment.py --frames 90` from this directory. The model JSON and report are intentionally small, inspectable and versioned. Training used 15,923 estimates (612 gross errors, defined as >10 cm). Validation chose a 0.38 threshold. Held-out sessions: raw 437 gross errors, fixed temporal gate 54, learned gate 13. Learned gate retained 95.79% of good raw estimates and rejected 97.03% of bad ones. Faster/noisier stress sessions: raw 473, fixed gate 47, learned gate 13; learned retained 89.16% of good estimates versus 94.03% for fixed gate. Remaining maximum error is 69.87 cm in held-out and 62.19 cm in stress. Thus keep the learned gate experimental, not a production default. This evaluates synthetic detector observations with a single simulated body family, not camera imagery or real human generalization. No runtime performance claim. Compare thresholds, cold-start safety and consecutive-outlier handling next.

## Local model and CV smoke checkpoint

Local-only .local-models directory, Python 3.12 environment; OpenCV 4.11.0 and ONNX Runtime 1.22.1 successfully imported. MediaPipe 0.10.21 and 0.10.32 both fail at import because PortAudio cannot connect to PulseAudio in the remote session. The PoseLite adapter is unverified. Do not change host audio just to run a vision smoke test; consider a standalone ONNX body detector. Weights are not redistributed in this repository.

- MediaPipe pose landmarker lite: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task SHA256 59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a.
- Depth Anything V2 Small ONNX: https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/709283e53fbd1183571e606f5cb37beae681336d/onnx/model.onnx SHA256 afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c. CPU smoke on blank 640x480 image returned a finite relative depth map in ~1480 ms (first inference, two ORT threads); not an accuracy benchmark or a viable per-frame real-time path at this speed. Fixed square resize is experimental. No metric interpretation.
- vision.py / vision_experiment.py: optional OpenCV ArUco, forward-backward LK optical flow, and noncoplanar RANSAC PnP with refinement. Report: vision-baseline.json. Rendered translation tests and independent synthetic 3D correspondences, not end-to-end rigid object tracking.
- viewer.py: offline HTML replay with orbit, scrub and provenance colors. Generated 180-frame local demo; payload and JS syntax checked, not visually browser-tested.
- skeleton_prior.py / prior_experiment.py: per-side robust bone length estimates from corroborated joints and optional adaptive prediction horizon. Stress combined candidate reduced gross errors from 142 to 75 while coverage fell from 95.59% to 91.84%; leave opt-in. The previous simulator has limited movement diversity; see BIOMECHANICS.md for improved articulated motion.
