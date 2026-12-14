# Multi-camera landmark depth preview

Experimental Linux webcam tracking of hands and face in a common metric
coordinate system. No VR, joystick, mouse or simulator output is enabled
by this preview. It is not dense stereo depth or full-body tracking yet.

## Setup

Use the local model setup described in [STANDALONE.md](STANDALONE.md)
and [MODEL_ADAPTERS.md](MODEL_ADAPTERS.md). The preview requires NumPy,
SciPy, OpenCV with ArUco and DNN support (OpenCV 4.11 tested), and the
hash-verified palm/hand and YuNet model assets under .local-models.
Use two stable V4L2 webcams viewing the same workspace. Mount them
rigidly with an overlapping field of view and a moderate inward angle.
Keep camera focus and zoom fixed across calibration and tracking.

The HD-6000/HD-5001 pair has default roles. Other rigs must provide
explicit front/side devices in the same order for both commands:

```sh
.local-models/venv/bin/python stereo_preview.py --mode both --devices /dev/video2 /dev/video4
```

Use actual device paths or stable /dev/v4l/by-id links. Both must resolve
to non-headset video-index0 webcams. Without a calibration, tracking
remains 2D.

## Phone calibration (recommended)

```sh
.local-models/venv/bin/python phone_calibration_server.py --bind YOUR_LAN_IP --port 8770
```

Open the address on your phone on the same trusted LAN. The small server
serves only the target UI and generated patterns, not project files or
camera footage. Stop it after use. Match the displayed rectangle to a
standard bank card (85.60 mm wide) or measure it with a ruler; save the
screen scale once. CSS screen dimensions and device pixel ratio alone
are not physical measurements. Keep browser zoom at 100%.

Choose Automatic sequence, open the target in landscape and send its
size to the desktop. Run:

```sh
.local-models/venv/bin/python stereo_calibrate.py --phone-session --output stereo-web.json
```

Add --devices FRONT SIDE if needed. The sequence changes between three
sets of disjoint marker IDs with identical 5x3 board geometry. The phone
changes pattern after the desktop saves each pose. Do not change display
zoom, physical target size, focus or camera mounting during a session.

Hold the board still in both views until the pose count increases.
Then change position, distance and tilt. Capture at least 16 distinct
poses (24+ recommended). F fits; Q quits; A toggles automatic capture;
Space captures in manual mode. M toggles cosmetic mirror preview.
The calibration saves poses atomically to a .poses.json checkpoint.
Use --resume with the same output and unchanged physical rig/target
to continue; a new phone session must send the same measured dimensions.

## Static boards

Print stereo-board.svg at 100% or display stereo-board.png. Measure
the actual square width, not the nominal printed value. The alternative
5x3 stereo-phone-board.png has larger markers for easier phone detection.

```sh
.local-models/venv/bin/python stereo_calibrate.py --square-mm 25
.local-models/venv/bin/python stereo_calibrate.py --phone-board --board-width-inch MEASURED_WIDTH
```

The board width excludes the white margin. Use separate --output paths
for incompatible target sizes. J records a bounded local 15-second
debug clip; --record-seconds 30 records on startup. Raw images and
corner observations remain in debug/stereo. Do not publish recordings,
pose checkpoints or personal rig calibration files.

## Preview and validation

```sh
.local-models/venv/bin/python stereo_preview.py --mode both --calibration stereo-web.json
```

The 5x3 board uses constrained joint intrinsics/extrinsics optimization.
Every fourth pose is held out; tests require positive depth, adequate
coverage/tilt, plausible lens parameters, low stereo reprojection and
consistent metric board geometry. Monocular cross-view pose prediction
is diagnostic for this small planar target, not a stereo acceptance
gate. The 7x5 board retains its original cross-view test. Verify the
estimated lens-to-lens baseline against an independent physical
measurement; the board-relative fit cannot detect a uniform scale
mistake. The .rig.json metadata binds camera identity, focus, reflection
and calibration digest. Do not reuse after moving the cameras.

Live camera capture and inference are independent. A bounded subprocess
watchdog restarts stalled inference; no queued backlog. --full-search
restores the exhaustive hand search when recall matters more than speed.
The tracking insets show the exact inference frame. Presentation-only
holds retain observations for up to 1.5 seconds with age/HELD labels;
nothing held is reused as a fresh metric observation. Face and hands
have independent display holds.

3D is limited to pairs with <=30 ms host-arrival skew, fresh results,
positive depth, minimum ray angle and reprojection checks, and reciprocal
unambiguous hand matching. Looser pairs can produce independent 2D
detections only. Host arrival is not exposure synchronization; motion
can cause false depth even for closely arriving frames. All live 3D
remains provisional. Camera timing, persistent association, smoothing
and external-runtime validation are next research priorities.

## Tests

```sh
.local-models/venv/bin/python -m unittest test_stereo_tracking test_stereo_phone_fit test_stereo_display test_phone_calibration_server test_camera_choice
```

## Relative camera timing diagnostic

This is a separate experiment, not a runtime clock correction. Open the
phone server's /timing page. No physical scale measurement is needed.

```sh
.local-models/venv/bin/python stereo_timing_capture.py --seconds 75
```

Prepare the marker on the phone and ensure marker 0 is decoded in both
views. Start the sequence on the phone and hold the screen stationary in
the shared view until completion. Q finishes the desktop diagnostic.
Keep other ArUco targets out of view. Each of 72 unique IDs is displayed
once with a slow, irregular dwell. The test samples both camera queues
independently, matches only adjacent IDs, and compares edge arrival
brackets. It reports relative lag, bracket uncertainty, held-out support,
and variability; incomplete or inconsistent measurements are rejected.
No browser timestamps are used as physical transition timestamps, and
USB arrival delay is not an exposure timestamp. The result is only a
candidate relative arrival-lag estimate. No timing compensation is
enabled in the tracking pipeline. Local reports contain marker IDs and
arrival times, not raw images, and are saved under ignored debug/stereo.

### Native Linux capture timestamp experiment

Build the optional MJPEG backend using a C compiler and Linux V4L2
headers (no additional Python package required):

```sh
sh native/build_v4l2.sh
.local-models/venv/bin/python stereo_timing_capture.py --backend native --seconds 90
```

Use the same phone timing page. The native backend preserves each
driver buffer's timestamp, flags and sequence number, and separately
records host monotonic time at dequeue before JPEG decoding. It uses
four requested mmap buffers, bounded polling and copies compressed
images before returning the buffer to the driver. The native library
is built locally under ignored .local-models. It does not replace the
default OpenCV preview or calibration backend.

The diagnostic reports separate optical transition comparisons for
arrival and monotonic SOE timestamps. Unsupported timestamp sources
are not used as SOE observations. The SOE label is a driver claim,
not independent proof of exposure timing. Use optical measurements
to check relative consistency before enabling any capture-time
correction. A zero-marker hardware smoke test verifies capture and
timestamp plumbing only, not optical synchronization.
