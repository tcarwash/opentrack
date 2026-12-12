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

## Standalone spatial preview

Run from research/opticaltrack:
```sh
OPENBLAS_NUM_THREADS=1 .local-models/venv/bin/python preview.py --cameras 4
```
Open http://127.0.0.1:8769 on the same computer. The read-only local preview includes orbitable metric skeleton, raw/temporally tracked layer selection, joint labels, freeze/resume display, four rendered camera views with landmark overlays, matched/excluded camera status, processing time, observed/predicted counts and calibration fingerprint. Camera images are synthetic color targets, not real video. Simulated capture clock steps at 30 Hz while publication may be slower; displayed processing time includes rendering, detection, reconstruction and JPEG encoding. Freeze pauses the browser display, not the source. No camera or VR output.

Replay the existing session with:
```sh
.local-models/venv/bin/python preview.py --calibration .local-models/standalone-demo-01/calibration.json --recording .local-models/standalone-demo-01/session.jsonl
```
The replay is one pass, at recorded cadence, with latest snapshot polling; it is not frame-accurate scrubbing. Use viewer.py for seekable replay. Existing metric recordings do not contain camera images or matched frame group metadata; preview labels these unavailable. Calibration fingerprint identifies parameters, not physical validation. Server binds IPv4 loopback only, checks Host, serves fixed read-only routes and publishes atomic snapshots; no remote access, authentication or camera configuration UI. Stop with Ctrl-C. Do not expose it to untrusted networks.

Validation: HTTP route tests, replay and synthetic snapshot tests, publisher error/end state, JavaScript syntax check and twelve successive four-camera HTTP snapshots. Chromium headless launch failed in the remote environment due to snap-confine capability restrictions; visual/browser interaction tests remain pending. See preview-baseline.json.

## Local video input

`preview.py --video /path/to/clip.mp4` processes an explicit local regular file using the pinned ZooPose model. Verified mode is default. Experimental `--video-mode async --video-rate 0.25` allows slower offline playback while preserving nominal capture timestamps. Video preview is 2D, not calibrated metric reconstruction. Constant-frame-rate 10–60 FPS assumed; frames downscaled to fit 640x480. No URLs or implicit camera devices.

Decoded transformed-photo benchmark (60 frames each): verified smooth/stress 59/54 frames with landmarks; async full-rate 24/37, quarter-rate 58/49. Host CPU load affects timings and async coverage. Real articulated video and browser interaction validation remain pending. See video-preview-baseline.json.

## Camera selection and synchronized multi-video input

List Linux camera nodes without opening them: `preview.py --list-cameras`. To explicitly select a webcam, use `preview.py --webcam /dev/videoN`; this is a single-camera 2D preview with host-arrival timestamps, not a metric or synchronized source. Physical webcam capture is not yet tested. The CLI currently selects one device at startup, not a live device-switching UI.

`preview.py --multi-video manifest.json` accepts 2–8 independently synchronized CFR recordings of one person, at native calibrated dimensions and equal FPS. Manifest example:
```json
{"calibration":"calibration.json","anchor":"cam0","clock_kind":"independently_synchronized_cfr","videos":{"cam0":{"path":"cam0.avi","offset_s":0,"uncertainty_s":0.001},"cam1":{"path":"cam1.avi","offset_s":0,"uncertainty_s":0.001}}}
```
Offsets/uncertainty must be externally established; the manifest is a declaration, not synchronization proof. Same-index grouping only, no automatic offset correction for whole-frame differences. Each frame is detected sequentially; calibrated pairwise compatibility selects the largest mutually compatible group containing the anchor, abstaining on tied alternatives. This is single-subject geometry gating, not true multi-person identity association. No flow-derived landmarks or inferred monocular depth are accepted as metric observations here.

Encoded synthetic color-target test: 12 three-camera frames, four injected incompatible camera-2 groups correctly rejected in both codecs. Lossless FFV1: 168 limb positions, P95 3.11 mm. Lossy MJPEG: 151 positions, P95 119.71 mm; fails accuracy target due to color-centroid fixture corruption (not a neural model benchmark). See multi-video-baseline.json. Real multiview neural reconstruction, identity tracking and hardware timing remain unverified.

## Guided calibration, separate anatomy and inferred body layers

Create a local survey template:
```sh
.local-models/venv/bin/python calibration_wizard.py template survey.json
```
Follow the printed steps; supply measured marker centers, unit right/up axes, actual black-square side lengths, known intrinsics/distortion and one saved image per camera. Use distinct noncoplanar fit and holdout marker groups. Then:
```sh
.local-models/venv/bin/python calibration_wizard.py fit survey.json --output room-cal.json --report room-report.json
```
A calibration is created only if every camera passes holdout validation; missing targets are reported and erroneous holdout geometry is rejected. CLI-guided workflow, not a graphical wizard or intrinsic-calibration estimator. Physical survey, lens intrinsics and hardware exposure timing still require independent validation.

Add `--anatomy` to synthetic, metric replay or calibrated multi-video preview. The optional layer collects 30 sufficiently corroborated frames, freezes personalized segment priors, and displays soft constraints separately in purple. Never feeds adjustments back into raw observations, temporal history, metric replay or external transport. Fewer than three cameras cannot calibrate these priors. A session needs one person and stable calibration; no automatic identity-change reset. Inferred body-relative layer is available in verified single-video/webcam mode only, when a current-frame neural result is corroborated. Root centered on hip midpoint, displayed with image-aligned Y-up convention, not a room-calibrated position; units and accuracy not independently validated. Flow frames and asynchronous mode do not fabricate missing body-relative depth.

## Opt-in recording controls

Create an existing local directory and launch with `--record-dir /path/to/directory`. Start/stop diagnostic recording from the preview toolbar. The default remains recording disabled. Files are exclusive-created with generated names; maximum 18,000 frames or 128 MiB per session. Diagnostic JSONL preserves source mode, calibration, timing, camera landmark coordinates, raw observations, predictions, inferred and constrained layers. JPEG image payloads are removed. This is a diagnostic format, not the metric-only replay schema; no direct diagnostic replay importer yet. Data stays local; the output directory may contain sensitive body tracking information. Loopback HTTP checks Host, same Origin and per-server token for controls, and does not permit arbitrary client file paths. No authentication for untrusted users on the same host; do not proxy publicly. Source completion and shutdown stop active recordings.

Integrated offline acceptance test (`integration_experiment.py`): 33 diagnostic frames recorded, incorrect control token rejected, no raw image payloads, 18 segment priors and 17 separately constrained/raw joints. Real neural detector on a 12-frame encoded transformed photograph produced four current-frame body-relative poses, up to 17 landmarks, zero metric observations. See integration-baseline.json. No physical webcam opened; GUI rendering/interactions in Chromium remain unverified due to remote Snap restrictions. HTTP controls and JavaScript syntax are verified.

## Concurrent cameras and frame-local multi-person prototype

For recorded calibrated input, add `--parallel-cameras` to `--multi-video manifest.json` to assign one model/executor to each camera. Only one inference per camera is submitted per frame group; the group waits for all results. This is a bounded offline batch barrier, not a deadline-aware live metric tracker. Model memory and CPU load increase with camera count. Default remains sequential.

Add `--max-people 2` (up to four) to enable experimental frame-local multi-person reconstruction. Unique reciprocal geometric compatibility is required for each accepted camera view, followed by mutually compatible view selection and full pairwise timing checks. Ambiguous matches are omitted. The output uses frame-local anchor detection indices, not persistent track IDs. Temporal tracking and anatomy are intentionally disabled in this mode. The preview displays raw reconstructed joints only. Identity during crossings and real multiperson neural detection are not validated; the two-copy photo detector smoke test returned zero detections.

`multi_person_experiment.py` verifies the concurrent multi-person path with four frames from three lossless synthetic videos, two colored-target skeletons and reordered detector output in one camera: two reconstructed subjects in all four frames, 104 limb observations, 2.86 mm P95 error. This uses a deterministic color detector, not actual neural multi-person recognition. `concurrent_experiment.py` compares two CPU model evaluations per group using the same sample photograph: five groups, sequential median 139.92 ms, parallel median 99.08 ms; P95 238.83 vs 104.45 ms. Host-dependent, no camera decoding or geometry in timed section. Both reports are committed.

Repeat explicit webcam arguments for independent concurrent previews, e.g. `preview.py --webcam /dev/video0 --webcam /dev/video2`. Up to eight distinct nodes, one worker and one latest snapshot per camera, stale/ended/error states shown. No physical camera tests; native camera reads may block shutdown until the backend returns. No exposure synchronization, metric fusion, or external output from this mode. Source selection remains at launch, not a hot-swap manager.

## Graphical room survey editor

Open survey_editor.html directly in a local browser. It provides form fields for fit/holdout marker IDs, surveyed centers, axes, measured square size, camera IDs, image paths, intrinsics and distortion. Import an existing survey JSON or export a new one, then run the existing calibration_wizard.py fit command to perform holdout validation. No server, uploads, or physical device access from the editor. This is a graphical survey-entry interface, not a full graphical intrinsic/extrinsic solve workflow. JavaScript syntax checked; browser interactions still not visually verified because of Chromium Snap restrictions in the remote environment.

## Rigid marker fixture and registered depth

rigid_tracking.py estimates object-to-world translation/rotation from known noncoplanar ArUco constellations, requires all visible marker corners to pass the pose fit, and rejects inconsistent independent camera solutions or capture skew. Fusion uses the average position and projected rotation mean, not calibrated covariance. A single camera may estimate a noncoplanar fixture; a single marker or planar constellation is deliberately rejected. The generic example fixture is not measured headset/controller geometry. rigid_experiment.py rendered 36 noisy two-camera fixture frames: 36/36 accepted, 2.56 mm P95 position error and 0.671 degree P95 rotation error. No actual headset or controller tests, occlusion robustness beyond the conservative rejection rules, or rigid pose wire protocol integration. Existing external tracking protocol remains position-only.

See KINECT.md for the new registered-depth sampling, point-cloud, calibration-linked replay and experimental depth preference modules. These are offline adapter components, not native Kinect drivers or an integrated live preview yet.

## Spatial preview and rigid-pose shadow transport

Run `preview.py --rigid-demo` for a rendered two-camera noncoplanar marker fixture, or `preview.py --rgbd-demo` for a synthetic registered-depth surface. The rigid view displays three object axes and reprojection residuals; loss of two-camera corroboration clears the pose. The depth view displays at most 4,000 sampled colored world points and clears them on excessive RGB/depth skew. `preview.py --rgbd-replay manifest.json` reads trusted local registered RGB-D archives; the preview requires globally increasing RGB timestamps and does not perform synchronized depth-camera fusion. These are offline sources, not measured HMD/controller geometry or native Kinect acquisition. Diagnostic recordings can include spatial point-cloud coordinates and colors when explicitly enabled; treat these as potentially sensitive local tracking data.

rigid_wire.py defines a separate opticaltrack.external-rigid v1 JSON schema with position in metres, object-to-world quaternion xyzw, object/model/calibration/session IDs, mapped host-monotonic capture time, sequence, camera support and residual. Two independent cameras are required; synthetic data is rejected by default, as are stale, future, duplicate, malformed or mismatched packets. This is a trusted local process shadow protocol, not an authenticated network protocol or a VR fusion interface. No calibrated covariance included. rigid_shadow_demo.py hashes the generic fixture geometry, renders 36 frames, injects two insufficient-support frames, then replays accepted measurements via local UDP: 34 accepted, two unavailable, max datagram 653 bytes, P95 send/receive/validation 0.187 ms. An initial replay rejected stale data during lazy import of scipy; moving the import outside the timed path resolved that run without widening the freshness gate. Timing is host-dependent and excludes rendering, pose solving and encoding. No Oculus or SteamVR connection. Browser rendering remains unverified; source-level tests and JavaScript syntax pass.

## Optical clock bounds and known-texture rigid pose

optical_sync.py brackets confidently observed optical transitions, including an exposure half-duration allowance, and solves affine clock feasibility and time-dependent bounds by linear programming. Complete, externally identified transitions and independently measured reference time intervals are required; missing/mismatched edges, inconsistent constraints and extrapolation outside the calibrated interval are rejected. These are conditional interval bounds, not statistical confidence intervals. Monitor scanout, rolling shutter, auto exposure, missed multiple transitions, host arrival delays and actual light-emission timing are not measured by the algorithm. Do not substitute browser drawing timestamps for measured optical events. No screen flashing tool or hardware synchronization is implemented.

optical_sync_experiment.py simulates 48 irregular transitions with 4 ms exposures, independent clock offset/drift and luminance noise. At 30/60/120 FPS, worst observed midpoint error across both cameras was 1.205/1.162/0.798 ms and sum of worst interval half-widths was 12.369/12.342/9.305 ms. All tested ground truth times fell in the bounds. At 30 and 60 FPS the worst pair uncertainty alone exceeds the current 12 ms matching budget; the simulation does not demonstrate universal usable synchronization. Exact event identity, reference intervals and affine clocks are assumptions. Physical timing and rolling-shutter tests remain necessary.

feature_rigid.py adds a known-texture object pose candidate: build SIFT descriptors from calibrated object-local planar texture references, use ratio and reciprocal feature matching, robust PnP and require at least 12 inliers including at least four from each of two surfaces plus noncoplanar support. This is marker-free reference-texture tracking, not generic object detection. feature_rigid_experiment.py rendered two distinct textured surfaces at different depths, with 24 smooth and 24 stress frames (lighting, image noise, blur and occlusion). Smooth: 24/24 accepted, P95 0.189 mm / 0.078 degrees, median 146.6 ms. Stress: 22/24 accepted, P95 0.466 mm / 0.158 degrees, median 142.8 ms; both single-surface frames withheld. The fixture uses the exact reference textures, ideal intrinsics, limited viewpoints and a plain background. These are highly favorable synthetic errors, not a headset tracking performance claim. Real-world low-texture, reflections, clutter, symmetry, false matches, viewpoint changes and reference surveying remain unvalidated. Neither candidate changes default preview, external protocol or Rift S fusion. Next evaluate feature flow/keyframe refresh and independently surveyed reference images.

## Hybrid rigid feature tracking and display reference

hybrid_rigid.py retains a bounded, surface-balanced set of 3D reference-feature correspondences from successful SIFT/PnP fits, propagates them with checked optical flow, solves a new pose on each frame, and periodically refreshes recognition. Refresh disagreement, missing support, and time gaps cause abstention or reacquisition. Outputs distinguish texture_detection from texture_flow, and include anchor age. Flow observations are not independently recognized features or eligible for the existing marker-only shadow protocol. Reacquisition is a direct texture fit, not a two-frame identity confirmation. Default preview and fusion are unchanged.

hybrid_rigid_experiment.py compares direct recognition with refresh interval four on paired 18-frame smooth and stress synthetic textured fixtures. Smooth: 18/18 poses for both, direct/hybrid median 326.06/55.78 ms, P95 position error 0.173/0.969 mm, P95 rotation error 0.078/0.131 degrees. Stress: 17/18 both, direct/hybrid median 218.42/43.11 ms, mean 228.19/116.65 ms, P95 processing 332.98/377.52 ms, P95 position error 0.494/1.363 mm and rotation 0.143/0.220 degrees. Hybrid used 5/6 recognitions instead of 18 and withheld the single-surface stress frame. The longer 48-frame run exceeded the remote execution limit; reproduce with --frames 48 --intervals 1 3 5. CPU timing is host/load dependent; refresh spikes and median times remain unsuitable for direct 30 Hz VR operation. No physical texture or headset validation; same synthetic fixture as earlier work. See hybrid-rigid-baseline.json.

display_reference.html is a local, manually advanced optical sequence display, with 16-bit event IDs, CRC-8 and asymmetric black/white border. No automatic flashing. display_code.py rectifies an independently registered ordered quadrilateral, tests contrast and cell ambiguity, checks border and CRC, then returns sequence identity. Rendered perspective tests recognize five IDs and reject bit corruption, ambiguous cells and blank images. The code is not a precision clock, CRC is not proof of correct identity, and mixed frames can still form valid codewords. Browser logs explicitly describe draw-request timestamps rather than actual emission time. Measure displayed dimensions and register its corners separately for geometry; measure optical transitions separately for absolute clock alignment. No automatic corner detection, rolling-shutter compensation, screen scanout measurement or physical monitor validation. JavaScript syntax checked, browser rendering not verified.
