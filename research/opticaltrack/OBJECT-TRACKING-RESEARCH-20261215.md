# OpticalTrack: object-centric tracking research and implementation decision record

**Date:** 2026-12-15 (Pacific). **Status:** investigation, not production approval.
**Scope:** CPU-first on `tyler-ldesktop`, webcam-based calibrated multicamera RGB, novel handheld objects; later OpenVRify physical cockpit overlay.
**Principle:** independently verified pose measurements must remain distinct from temporal extrapolation, inferred geometry, and learned model hypotheses.

## Executive findings

1. **Do not replace SIFT with XFeat unconditionally.** An isolated CPU-only benchmark of a third-party ONNX XFeat export shows a strong resolution dependence: good matching on one 800×600 public photograph, but almost no correct rotational correspondences at our actual 640×480 format. This is about the *particular export + preprocessing + selected image*, not a disproof of the published XFeat method.
2. **Build a fast classical path first.** ORB gives a useful recognition-speed/precision point; AKAZE has better raw recall on the selected 800×600 planar benchmark, but is substantially slower. The preexisting project's `fast-features-baseline.json` corroborates that extraction speed does not alone predict *metric pose acceptance*. Maintain separate recognition and tracking workers.
3. **M3T is the best structural reference for contours and multi-view RGB**, but is a *model-based* tracker. It needs a mesh/known object geometry and a native rendering context. Do not pass a sparse point cloud or an uncalibrated proxy mesh and claim accurate pose.
4. **Point2Pose is the strongest algorithmic research reference for unknown-object persistent identity and occlusion recovery**, but its advertised 30 Hz runs on an RTX 4090 with RGB-D, not our i7/AMD + two webcams. Some optional learned tracker weights have noncommercial licenses.
5. **The geometric input is our biggest unknown.** The stereo rig's baseline was rescaled provisionally and does not have verified exposure synchronization. Low-texture orientation may be physically underdetermined for symmetric shapes. Dense stereo reconstruction and visible contour pose should be gated until independent depth/scale validation.
6. **Fix UI isolation before adding heavy models.** The current object preview performs SIFT, matching, RANSAC and nonlinear least squares synchronously on the GUI thread. The repo already has prototypes for `LatestInference`, `AsyncRigid`, bounded flow, and keyframe mapping. Build around those, not an entirely new synchronization layer.

## Machine/environment evidence

Observed on `tyler-ldesktop` during this pass:

- CPU: **Intel Core i7-6700K, 8 logical CPUs**. GPU visible via PCI: **AMD Navi 22 (RX 6700 family)**. `nvidia-smi` did not provide a CUDA device.
- Project virtual environment: Python OpenCV **4.11.0** and ONNX Runtime **1.22.1**, **CPUExecutionProvider** (also Azure provider), **no PyTorch** and **no Open3D**.
- System OpenCV for C++: **4.10.0**, Eigen3 **3.4.0**, GLEW **2.2.0**, OpenGL available.
- **M3T configure not yet possible** on this host: `glfw3Config.cmake` absent; `opencv2/xfeatures2d` headers also absent. Current upstream M3T CMakeLists requests `glfw3` and `xfeatures2d`. No package installs were performed. M3T's `RendererGeometry` initializes a hidden GLFW/OpenGL 3.3 window; headless/Wayland lifecycle requires testing.
- Upstream source was copied **outside the project worktree** into `/storage5/dev/opentrack-upstream-research/M3T` (sparse source snapshot, ~4.6 MiB) and `/storage5/dev/opentrack-upstream-research/XFeat-ONNX`. The only research model downloaded is `.local-models/research/xfeat.onnx` (~2.6 MiB). Neither is a production dependency or tracked file.
- Results saved under ignored `debug/research/feature-comparison.json` and `debug/research/feature-comparison-640x480.json`. No webcam stills, people, objects or calibration files were exported during this investigation.

## Feature matching experiment: actual results

**Method:** source image = the public `assets/ref.png` shipped with [XFeat-ONNX](https://github.com/DavideCatto/XFeat-ONNX), known planar transformations (20° rotation, 0.65× scale, perspective warp, brightness reduction, occlusion, Gaussian blur), three measured repetitions per scenario, mutual descriptor match plus ratio test, true geometric correctness measured by transformed image coordinates within 4px. The XFeat ONNX extraction filters keypoints outside source image and below score 0.05. Timings include extraction only, divided by two images; not matching/RANSAC/fusion or camera capture. **This is not a stereo or 6DoF object benchmark.**

| Method | 800×600 extraction (typical ms/image) | 20° correct at 800×600 | Blur correct at 800×600 | 640×480 extraction (typical ms/image) | 20° correct at 640×480 |
|---|---:|---:|---:|---:|---:|
| SIFT | ~104 | 1,063 | 203 | ~77 | 1,083 |
| AKAZE | ~55 | 1,838 | 1,145 | ~34 | 1,039 |
| ORB | ~11 | 859 | 620 | ~8.5 | 885 |
| XFeat ONNX (third-party) | ~52 | 355 | 547 | ~34 | **0** |

At 640×480, the third-party XFeat export returned keypoints outside the image frame, which were rejected; the reference-image rotation count was zero. Before a fair official XFeat conclusion: verify ONNX graph semantics against upstream PyTorch on identical input, test the fixed 640×480 export path and input normalization, and assess 3D-viewpoint transitions on labeled real footage. Do not compare runtime speeds as though SIFT/AKAZE had identical keypoint caps or matching cost.

Project's *earlier and separate* synthetic rigid fixture benchmark (`fast-features-baseline.json`, 18 smooth frames) shows direct SIFT 18/18 pose accepted at ~169 ms median end-to-end, direct ORB 12/18 at ~35 ms, direct AKAZE 17/18 at ~84 ms. The hybrid/cropped flow approach retained higher acceptance but had p95 stalls due synchronous refresh. These experiments use different images and cannot be combined into a single accuracy ranking.

**Re-run:** from the project root using the existing virtual environment:

```sh
.local-models/venv/bin/python tracking_research_benchmark.py \
  --reference /storage5/dev/opentrack-upstream-research/XFeat-ONNX/assets/ref.png \
  --rounds 3
.local-models/venv/bin/python tracking_research_benchmark.py \
  --reference /storage5/dev/opentrack-upstream-research/XFeat-ONNX/assets/ref.png \
  --resize 640 480 --rounds 3 \
  --output debug/research/feature-comparison-640x480.json
```

For native 3D tests use the existing `test_stereo_object*.py` and fixture benchmarks, but add independent physical ground truth.

## External project selection (actual licensing/dependency review)

| Research target | Valuable mechanism | Requirements / licensing | Integration decision |
|---|---|---|---|
| [M3T / ICG / SRT3D](https://github.com/DLR-RM/3DObjectTracking) | Region/contour residual, texture/depth modalities, multibody kinematic constraints, multicamera pose optimizer | MIT; native C++ OpenGL/GLFW/Eigen/OpenCV, geometric `Body` / region or depth model; camera class is extensible | **Priority A for after mesh**. Build separate C++ worker with a `ColorCamera::UpdateImage` adapter, current RGB frames and validated camera-to-world calibration. Investigate software/headless OpenGL and missing optional/native dependencies. |
| [XFeat](https://github.com/verlab/accelerated_features) | Learned 64D descriptor and reliability map; handles viewpoint/illumination variation | Apache-2.0; official PyTorch code/weights, CPU claimed supported; ONNX export studied here is **third party** | **Priority A research, not default**. First validate official-vs-ONNX output under 640×480 and a real stereo object dataset. |
| [XFeat-ONNX](https://github.com/DavideCatto/XFeat-ONNX) | Small CPU ONNX graph usable by existing runtime | Apache-2.0; 2.6 MB downloaded, dynamic-shape behavior requires validation | **Blocked for production** by severe 640×480 quality regression in the planar test. |
| [ORB / AKAZE / SIFT (OpenCV)](https://docs.opencv.org/) | Feature discovery, sparse correspondence, geometry-aware PnP | Already available; license of OpenCV package should be checked for distribution | **Immediate CPU path**. Run adaptive ORB fast tracking, SIFT/AKAZE slower rescue; always verify stereo and pose support. |
| [Point2Pose](https://github.com/tzuyuan/point-to-pose) | Unknown-object identity using tracked image points; occlusion recovery; online TSDF and optional Gaussian representation | Main repository BSD-3-Clause. Live demo tested with RealSense, ≥8 GB CUDA, RTX 4090 used for 30 Hz. Optional CoTracker3 weights **CC BY-NC**. | **Algorithmic reference only initially**: object-specific point tracks, masks, keyframe pose graph, model-first relocalization. No direct dependency without license/hardware review. |
| [BundleTrack](https://github.com/wenbowen123/BundleTrack) | Model-free RGB-D pose graph and memory bank with learned feature matching | Apache-2.0 main repo; CUDA-heavy (~10 Hz published implementation) | **Study pose-graph gating and keyframe selection**, not direct CPU drop-in. |
| [BundleSDF](https://github.com/NVlabs/BundleSDF) | Unknown-object RGB-D pose+neural SDF reconstruction, memory frames | NVIDIA custom source license with noncommercial use limitation; CUDA / Docker, RGB-D and separate segmentation stack | **Research/evaluation only**. Do not copy licensed code into general OpticalTrack runtime. |
| [SAM 2](https://github.com/facebookresearch/sam2) | Prompted video mask propagation | Apache-2.0 main code; PyTorch, efficient GPU path, additional optional components with own licenses | **Slow mask service**, not frame-critical. First compare preexisting OpenCV GrabCut/foreground segmentation and hand-exclusion logic. |
| [Open3D](https://github.com/isl-org/Open3D) | TSDF, ICP and mesh extraction with calibrated depth/poses | MIT; not installed here | **Later geometry service**, once per-frame depth has an independent error budget. Fusing guessed monocular depth would make plausible but unsupported 3D shape. |
| [ViSP](https://github.com/lagadic/visp) | Mature edge- and CAD-based model tracking | GPL-2.0; C++ | **Algorithmic comparator**. GPL compatibility and integration obligations need separate review. |
| [FoundationPose](https://github.com/NVlabs/FoundationPose) | New-object pose estimation from CAD or views | NVIDIA Source Code License, CUDA and GPU extensions | **Defer on AMD CPU host**. Independent GPU research may be useful later. |

License descriptions are repository-level summaries, not a substitute for checking weights, bundled submodules, model checkpoints, and intended distribution.

## Additional experiment: texture-free stereo silhouette pose

We implemented an offline `tracking_silhouette_pose_experiment.py` proof-of-concept with a known asymmetric L-shaped union of two cuboids, exact binary masks in both camera views, and a deliberately perturbed initial pose. No texture descriptors, cameras, GPU or pretrained models are involved. It is deliberately **model-based**, and assumes known segmentation as well as an initial pose sufficiently near the truth.

| Quantity | Cached symmetric-chamfer trial |
|---|---:|
| Initial contour mismatch | 20.62 px |
| Final contour mismatch | 0.594 px |
| Final position error | 2.66 mm |
| Final rotation error | 0.97° |
| Function evaluations | 551 |
| Time | 2,972 ms |
| Optimizer success flag | **false** (hit evaluation limit) |

This proves that metric pose *information exists in low-texture stereo silhouettes* under controlled asymmetric geometry, but **does not prove convergence, real-time behavior or live physical accuracy**. The full symmetric objective initially took ~5,159 ms. Caching the observed contour distance fields preserved the exact same optimum and approximately halved runtime. A one-direction-only objective with an area regularizer was faster (~554 ms) but converged to **19 mm / 33.45°** error: do not adopt it on speed grounds alone. The cheap one-sided loss can reward geometrically incorrect minima. Follow-up work should use a multi-resolution, robust edge correspondence or region-based tracker (M3T-style) initialized by a separately confirmed pose, with full contour evidence validating the result. Do not process hundreds of contour fit evaluations on the GUI thread.

Run: `.local-models/venv/bin/python tracking_silhouette_pose_experiment.py`. Its JSON is aggregated and includes no images. Data: `research-results/silhouette-pose-synthetic.json`.

## Proposed concrete architecture

```text
Native V4L2 cameras (driver timestamps, capture metadata)
    |--- raw RGB + immutable frame IDs -- [latest-only capture queue]
    |
    +--> Segmentation worker       (OpenCV baseline -> SAM2 optional)
    |       mask, confidence, object ID, source frame, age
    +--> Recognition worker        (SIFT / ORB / AKAZE / validated XFeat)
    |       2D keypoints + descriptors, exact camera/frame, evidence
    +--> Geometry service          (sparse stereo now; depth later)
    |       triangulated XYZ, reprojection, baseline/exposure uncertainty
    +--> Model store               (original+validated new 3D features)
    |       keyframes, texture/shape representation, provenance
    +--> Pose worker               (two-camera PnP, later M3T region/depth)
    |       measured SE(3), per-view inliers, residuals, ambiguities
    +--> Temporal worker           (LK optical flow, limited prediction)
    |       extrapolated pose, age, distinct provenance
    +--> Viewer / external shadow  (30/60 Hz; NEVER waits on model work)
```

Interface invariants:
- Frame packets: device identity, raw image size, distortion/calibration version, monotonic stamp **kind** (driver-SOE vs host arrival), counter, optional raw frame reference. No made-up exposure synchronization.
- Pose packets: `position_m`, unit quaternion or rotation, model frame ID, camera IDs, independently verified per-camera support, RMS reprojection, source timestamps, processing age, uncertainty/provenance field.
- Maps: only accept new keyframes if a pose is already independently supported; no circular use of unverified new landmarks to validate their own pose. Preserve immutable reference features, limit map size and enrollment angle step; reject background/hands.
- Work queues: latest frame only, bounded memory, worker restart and timeout, no GUI blocking. Feedback from optical flow remains explicitly estimated and must not silently become fresh stereo support.
- Pose must reflect physical ambiguities: featureless sphere/symmetric cylindrical handle does not reveal arbitrary yaw; report an equivalence class or unobservable axis rather than a false orientation.

## Research experiment plan — go/no-go tests

1. **Freeze fix first:** Wrap existing `StereoObject.update` in isolated latest-only inference using preexisting `async_inference.py` patterns; instrument submit-to-result and GUI event latency. Target GUI p95 under 16 ms and reliable Quit while worker exceeds 1 second. No stale results accepted.
2. **Two-tier recognition:** Compare direct ORB + LK vs ORB with AKAZE/SIFT rescue and official XFeat (after ONNX validation). Use same object/pose datasets and exact source timestamps. Test CPU 1/2/4 threads; record total cost including matching/verification.
3. **Low-texture geometric evidence:** Calibrate a 3D asymmetric object with known dimensions and silhouettes; compare region/edge alignment plus stereo agreement against feature-only. Symmetric cube/cylinder control should exhibit a reported orientation ambiguity. First study `silhouette_object.py` and `clutter_object.py`, currently 2D-only; don't relabel them as 6DoF.
4. **Object-centric keyframe mapping:** Change one camera viewpoint / object orientation at a time, require measured overlap, and add independently confirmed keyframes. Evaluate whether a held-out rotation and distance generalize without mapping drift. Support physical marker fixture **only as ground truth**, not as training texture.
5. **Depth/mesh feasibility:** Stationary object first: rectification and disparity uncertainty; compare stereo plane depth to independent measurement at multiple distances. Then validate bounded-depth TSDF/visual hull, with explicit tracking loss on poor depth.
6. **Benchmark corpus:** [BOP T-LESS, ITODD, LM-O](https://bop.felk.cvut.cz/datasets/) for industrial objects and standardized pose metrics, plus a small separately collected **privacy-controlled** stereo sequence of a patterned box, plain plastic tool, reflective object and symmetric object. Dataset licensing and GT completeness differ.
7. **Physical validation:** Ground-truth reference independent of tracking mask or descriptors. Sweep range (~0.4–1.5 m), yaw/pitch (0–75°), hand occlusion, texture/lighting, depth and fast motion. Measure pose acceptance fraction, error distribution, 95th percentile jitter, occlusion reacquire latency, frame drops, invalid/false poses and UI p95.

### Recommended implementation order

- **Now:** worker/GUI separation; ORB + optical flow candidate with SIFT/AKAZE rescue, geometric verification and no change to default.
- **After that:** attach an optional sparse/contour pose measurement and validate against a measured asymmetric mesh. Prototype the shape residual before spending time compiling all of M3T.
- **Then:** object mask propagation, repeatable multi-view mapping, ground-truth stereo depth, eventual M3T or Open3D adapters.
- **Defer:** large neural pose/reconstruction stacks as hard dependencies while the current cameras and CPU cannot sustain them and the depth input remains provisional.

## Primary references (checked 2026-12-15)

- M3T source and camera contract: https://github.com/DLR-RM/3DObjectTracking/tree/master/M3T
- XFeat original and license: https://github.com/verlab/accelerated_features
- XFeat ONNX third-party release: https://github.com/DavideCatto/XFeat-ONNX/releases/tag/V1.0.0
- Intel export caveat, especially dynamic NMS: https://www.intel.com/content/www/us/en/support/articles/000102315/software.html
- Point2Pose README and third-party weights warning: https://github.com/tzuyuan/point-to-pose
- BundleTrack: https://github.com/wenbowen123/BundleTrack
- BundleSDF and noncommercial license: https://github.com/NVlabs/BundleSDF/blob/master/LICENSE.txt
- SAM 2: https://github.com/facebookresearch/sam2
- Open3D TSDF prerequisites: https://www.open3d.org/html/tutorial/t_reconstruction_system/integration.html
- ViSP: https://github.com/lagadic/visp
- BOP datasets: https://bop.felk.cvut.cz/datasets/

## Follow-up: stereo-verified rigid pose and live preview smoke

A follow-up synthetic *stereo 6DoF* benchmark, unlike the earlier planar
feature-correspondence comparison, enrolls an object from both cameras and
tests four **held-out** motions (closer, farther, 25° yaw, 45° yaw) with
known metric pose. It compares SIFT, AKAZE and ORB over richly textured,
sparse-dot and low-contrast synthetic planes at 640×480. Extraction,
matching, triangulation and pose fitting are included in the reported
per-motion times. The third-party XFeat ONNX export was also tested
separately and did not yield a valid stereo seed in these scenes.

**Crucial negative control:** a straightforward two-camera reprojection-only
PnP selector accepted a wrong near-planar pose: SIFT's 25° test yielded
**46.23°** angular error and its 45° test yielded **87.75°**.
The 2D correspondence counts alone did not reveal the mistake.

The experimental module `tracking_pose_consistency.py` independently
triangulates landmarks *shared* between the cameras, generates a robust
3D-to-3D rigid hypothesis using Kabsch+RANSAC, and checks a refined pose
against this 3D evidence. This is an added constraint, **not** an excuse
to accept poorly synchronized camera frames or an improperly scaled map.
With this constraint the same SIFT cases recovered **0.16° / 0.44°**
angular error. The positive results are synthetic; the tests cover
deliberate incorrect rotations and an invalid stereo correspondence set.

| Texture | SIFT (correct/4) | AKAZE | ORB |
|---|---:|---:|---:|
| Rich texture | **4/4** | **4/4** | **4/4** |
| Sparse dots | 2/4 | 1/4 | **3/4** |
| Very low contrast | 0/4 | 0/4 | 0/4 |

Acceptance: truth position error below 15 mm **and** rotation error below
6°; absent/noisy pose estimates count as failures. Numbers refer to
one deterministic synthetic fixture, not an accuracy estimate for actual
objects. ORB achieved useful sparse enrollment, but shape/segmentation
remains essential for near-textureless parts.

Run:

```sh
.local-models/venv/bin/python tracking_stereo_pose_experiment.py
.local-models/venv/bin/python -m unittest test_tracking_pose_consistency -v
```

Aggregated measurements are committed in
`research-results/stereo-pose-verified-synthetic.json`. The optional
`--xfeat` flag uses the separately downloaded third-party ONNX export,
which is not shipped with the repository.

**GUI integration observation:** an existing local (as yet separately
uncommitted) `stereo_object_async.py` preview worker already separates
object inference from the UI. The unmodified eight-second offscreen
hardware smoke captured 458 rendered frames; no worker errors/restarts
or camera stalls, maximum observed UI loop gap **23.3 ms**. There
was no enrolled object in the smoke, so these are *idle preview*
measurements, **not** proof that enrollment/pose work cannot stall the UI.
The local `stereo_object_pose.py` was also experimentally wired to the
3D consistency module and existing synthetic tests pass. Keep that runtime
integration separate from this reproducible research commit until it is
validated on a physical object and incorporated with all runtime
dependencies.
