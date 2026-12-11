# Biomechanically informed OpticalTrack

Goal: separate image observations, subject-specific morphology, articulated state, temporal priors, and optional wearable constraints. Maintain an unconstrained baseline and raw observations. The research engine is not a clinical instrument.

## Evidence and implementation decisions

- Wu et al., 2002 and 2005, ISB joint coordinate system recommendations: https://pubmed.ncbi.nlm.nih.gov/11934426/ and https://pubmed.ncbi.nlm.nih.gov/15844264/. Use anatomical segment frames and document mapping from detector landmarks. Joint center pairs cannot determine axial rotation; additional landmarks or IMUs are needed. Do not label current unsigned included angles ISB angles.
- Rajagopal et al., 2016, full-body musculoskeletal model: https://pubmed.ncbi.nlm.nih.gov/27392337/. OpenSim reference models offer articulated joint structure and personalized scaling, not a universal fit for every person. Initial OpticalTrack model is much simpler; investigate weighted inverse kinematics as a separate candidate.
- Uhlrich et al., 2023, OpenCap: https://pubmed.ncbi.nlm.nih.gov/37856442/. Pagnon et al., 2021, Pose2Sim: https://pmc.ncbi.nlm.nih.gov/articles/PMC8512754/. Demonstrate multiview camera reconstruction and biomechanical modeling; reported accuracy does not transfer automatically to OpticalTrack.
- Flash and Hogan, 1985: https://pubmed.ncbi.nlm.nih.gov/4020415/. Minimum-jerk hand trajectories were supported for particular voluntary reaching tasks. Evaluate as a soft motion-profile candidate, not a hard rule for arbitrary motion, gait, impact or fast VR gestures.
- de Leva, 1996: https://pubmed.ncbi.nlm.nih.gov/8872282/. Segment inertia estimates are population-specific; do not impose fixed body proportions or estimate individual mass from camera images. Learn per-side segment lengths, offsets and uncertainty from trusted observations, with opt-in calibration and support for different bodies and mobility.
- AMASS: https://amass.is.tue.mpg.de/license.html. Candidate held-out motion dataset only subject to explicit license review; noncommercial research restrictions mean do not redistribute data or assume trained weights can be released. No data acquired here.
- Dense anatomical landmarks can better constrain segment orientation: https://pmc.ncbi.nlm.nih.gov/articles/PMC13419581/. Explore additional surface landmark detectors; clothing, soft tissue and camera geometry create systematic offsets.

## Current implemented research

biomechanics.py provides a configurable asymmetric fixed-length articulated synthetic skeleton, three simplified movement families, unsigned geometric joint angles, and a scalar rest-to-rest minimum-jerk progress function. Defaults and motion amplitudes are engineering examples, NOT anthropometric reference norms. There is no foot-ground contact solver, dynamics, anatomical coordinate frame implementation, or fitted human motion. The reach generator uses a minimum-jerk-shaped progress parameter; it is not a claim that its Cartesian hand path is minimum jerk. Unit tests check fixed lengths across motion families, asymmetry, and basic geometric primitives.

## Next experiments

1. Add multi-family and multi-morphology synthetic observation sessions; hold out entire morphologies and motion families, not random frames. Introduce realistic landmark offsets, self-occlusion and clothing effects.
2. Compare robust weighted inverse kinematics and soft segment-length/angle priors with unconstrained estimates; do not hard-reject unusual anatomy or movement. Report position and angle errors, jerk, contact drift, recovery, latency and lost coverage.
3. Fit per-person morphology only from well-supported observations; separate calibration and evaluation. Preserve genuine asymmetry, assistive devices and atypical poses.
4. Evaluate segment orientation observability, extra landmarks and IMU fusion; keep estimated rotations distinct from measured rigid headset poses.
5. Compare motion-profile adapters (constant velocity, acceleration, minimum jerk, learned switching) under unpredictable motion and fast direction changes. No forces or muscle activation claims from unvalidated data.
6. Validate on appropriately licensed real motion capture and later synchronized camera recordings. Keep raw, inferred, predicted and constrained outputs independently accessible.

## Personalized soft fitting milestone

`kinematic_fit.py` estimates independent segment priors from a separate calibration sequence (three-plus camera triangulations only), with median/MAD robustness. A bounded IRLS Gauss-Newton solver adjusts available joint positions using segment length residuals and heuristic observation weights. It does not fill missing joints, estimate anatomical frames, or recover axial twist. Outputs are marked constrained, not independent measurements. Corrections are capped at 15 cm by default; severe outliers remain. No clinical claims.

`articulated_experiment.py` evaluates three randomized asymmetric morphologies (seeds 101, 202, 303), independent clean four-camera calibration and noisy three-camera RGB-D test sequences (60 frames per body/family). All 18 edge priors learned for each morphology. Reaching/stepping/squatting position P95 2.92/2.91/2.90 cm raw vs 2.60/2.65/2.59 cm fitted. Bone length P95 2.68/2.58/2.57 cm raw vs 0.65/0.63/0.64 cm fitted. Gross errors >10 cm total 85 raw vs 72 fitted. Unsigned elbow/knee included angles improve modestly; maximum errors remain large. Median solver time 1.98–2.17 ms, excludes reconstruction and detection. The simulation uses perfectly rigid segments and the same synthetic model family for calibration/evaluation; actual landmark offsets, soft-tissue motion and diverse anatomy are not modeled. Noise sequences are paired across families. Keep this opt-in until real validation. See articulated-baseline.json.

## Occlusion prediction refinement

`occlusion.py` softly projects existing, short-horizon predicted positions toward calibrated segment lengths using one or two fresh triangulated neighboring joints. One anchor constrains a sphere; two constrain a circle of possible positions, with direction selected from the temporal prediction. Incompatible/ambiguous geometry, uncertain priors, stale or non-triangulated anchors and excessive corrections are rejected. No new joints are fabricated beyond the temporal horizon; no recursive use of inferred anchors. Output is explicitly constrained_prediction with unchanged last observation time. This is not a full inverse kinematics or calibrated uncertainty solver.

`occlusion_experiment.py` evaluates three fresh synthetic morphologies, three movement families, noisy four-camera RGB-D observations and explicit short limb occlusions, using separate clean calibration. Across 1,245 predictions, P95 error 6.04 -> 5.64 cm; median 1.83 -> 1.60 cm; >10 cm errors 29 -> 28. Among 857 adjusted predictions, P95 6.74 -> 6.34 cm; median 1.85 -> 1.49 cm. 494 one-anchor and 363 two-anchor adjustments. Small positive result, no coverage gain and large residual errors remain. Same simulator family; no real motion capture or clinical validation. Keep optional. See occlusion-baseline.json.

## Geometric orientation observability

`segment_frames.py` separates direction-only axes (twist_observable=False), geometric torso frames built from shoulder and hip landmarks, and bend-plane proxies from three landmarks. Reject near-collinear vectors; output right-handed local-to-world rotation matrices. The axis angular_sigma_rad is a first-order heuristic assuming independent equal isotropic position errors, not calibrated uncertainty. No ISB anatomical rotations, bone twist, or rigid HMD orientation inferred. Rotation equivariance, degeneracy and right-handedness tested.

`orientation_experiment.py` uses three additional synthetic body seeds (1501–1503), reach/step/squat, three-camera RGB-D noisy observations, 405 frames. Median/P95 angular errors and coverage: torso 2.20/5.96 degrees, 43.95%; upper-arm axis 2.66/9.69 degrees, 66.05%; bend-plane proxy 7.53/37.21 degrees, 53.58%. Missing/degenerate estimates omitted. No physical anatomical ground truth. Bend-plane noise sensitivity and low coverage argue against sending these as reliable avatar or headset rotations without more work. See orientation-baseline.json.

## Floor-contact stabilization

`floor_contact.py` implements a calibrated plane and optional per-landmark near-floor stationary-contact proxy. Uses hysteresis, a short confirmation window, bounded soft corrections and resets on missing/unsupported samples or timestamp gaps. Input must be time-aligned real observations; callers must explicitly reject unsupported predictions. Landmark offset above the floor is configurable; toe and ankle landmarks are not ground-contact points. No physical force, center-of-mass or whole-body balance estimates.

`floor_experiment.py` tests known synthetic planted, swing and slide trajectories with independent 12 mm per-axis noise and missing observations. Ordinary seeds 1601–1603: median planted inter-frame displacement 2.70 -> 0.59 cm, median planted positional error 1.88 -> 0.85 cm, P95 3.41 -> 2.44 cm. Contact precision 70.93%, recall 83.62%. Slow-slide seeds 1701–1703: precision 65.72%, recall 82.83%. Slow intentional motion can be mistakenly constrained. Test uses a single landmark trajectory, not articulated gait or true floor calibration. Keep optional; next investigate multi-landmark foot geometry, contact confidence and movement-specific release. See floor-baseline.json.
