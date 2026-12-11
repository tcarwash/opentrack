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
