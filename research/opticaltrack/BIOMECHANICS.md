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
