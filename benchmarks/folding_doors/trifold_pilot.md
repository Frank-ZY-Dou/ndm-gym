# Guided three-panel opening pilot

| Goal | Configuration | Result |
| --- | --- | --- |
| Hold 90% of the calibrated 34.05 cm clear width (unrounded geometry) for 0.5 s within 10 s | MuJoCo 3.15.0, CPU training and inference, one settled grasp | Both methods and their imitation baselines succeeded in all nine episodes each |

Each group contains three training seeds × three rail settings from one start.

| Measure | SuperTrack | SuperMimic | Imitation (shared) |
| --- | --- | --- | --- |
| Episodes that opened the door | 9/9 | 9/9 | 9/9 |
| Episodes with two-finger contact at every sample | 6/9 | 4/9 | 6/9 |
| Control samples without two-finger contact | 16 of 1,357 (1.18%) | 9 of 1,365 (0.66%) | 3 of 1,355 (0.22%) |
| Tracking RMSE (cm), mean (range) | 0.783 (0.160–1.898) | 0.227 (0.116–0.308) | 0.124 (0.073–0.245) |
| Simulated time to success (s), mean (range) | 3.02 (3.00–3.02) | 3.03 (3.02–3.04) | 3.01 (3.00–3.02) |

With three seeds and three settings each from one start, differences between the methods are not established.

Each run uses one 200-transition demonstration, 300 model updates, 1,600 imitation updates
and 100 imagined policy updates. Both checkpoints are reloaded from disk without selection.
Imitation already reached the goal in every case. These offline runs cannot establish online sample efficiency.
With this fixed budget, the final policies have higher tracking RMSE than the imitation policy they start from. This
holds in 18 of 18 episodes here and in 36 of 36 over both pilots.

[Reproduce both tables](README.md#reproduce-both-pilots) · [Episode data](episodes.csv)

## Results by seed

Cells show simulated seconds to success / final opening (cm) / tracking RMSE (cm) / two-finger contact (%).
A dagger marks at least one 50 Hz sample without both fingers on the handle.
The imitation checkpoints agree across methods at every setting and are shown once.

| Seed | Rail damping (N·s/m) | SuperTrack | SuperMimic | Imitation |
| --- | --- | --- | --- | --- |
| 0 | 1 | 3.00 / 33.65 / 0.169 / 100.0% | 3.02 / 33.55 / 0.116 / 100.0% | 3.00 / 33.66 / 0.075 / 100.0% |
| 0 | 2 | 3.00 / 33.65 / 0.166 / 100.0% | 3.02 / 33.55 / 0.116 / 100.0% | 3.00 / 33.66 / 0.074 / 100.0% |
| 0 | 4 | 3.02 / 33.69 / 0.160 / 100.0% | 3.02 / 33.55 / 0.116 / 100.0% | 3.02 / 33.70 / 0.073 / 100.0% |
| 1 | 1 | 3.02 / 33.73 / 0.295 / 100.0% | 3.04 / 33.46 / 0.263 / 98.7% † | 3.02 / 33.62 / 0.079 / 100.0% |
| 1 | 2 | 3.02 / 33.73 / 0.293 / 100.0% | 3.04 / 33.46 / 0.263 / 98.7% † | 3.02 / 33.66 / 0.077 / 100.0% |
| 1 | 4 | 3.02 / 33.68 / 0.288 / 100.0% | 3.04 / 33.45 / 0.263 / 98.7% † | 3.02 / 33.68 / 0.074 / 100.0% |
| 2 | 1 | 3.02 / 33.54 / 1.886 / 96.0% † | 3.04 / 33.40 / 0.308 / 98.7% † | 3.00 / 33.61 / 0.205 / 99.3% † |
| 2 | 2 | 3.02 / 33.54 / 1.898 / 95.4% † | 3.04 / 33.41 / 0.308 / 100.0% | 3.00 / 33.58 / 0.216 / 99.3% † |
| 2 | 4 | 3.02 / 33.59 / 1.892 / 98.0% † | 3.04 / 33.39 / 0.288 / 99.3% † | 3.02 / 33.56 / 0.245 / 99.3% † |

## Nominal action change

Mean absolute change between consecutive 50 Hz commands, averaged over seven arm joints and
then over seeds for policies. The script's 200 samples include its 0.8 s dwell. Policy episodes stop
on success. The imitation row is therefore the baseline for the final policies. The gripper is
measured separately in native command units.

| Source | Samples per episode | Arm (mrad/step) | Gripper (units/step) |
| --- | --- | --- | --- |
| Script | 200 | 1.85 | 0.00 |
| SuperTrack | 150–151 | 2.49 | 0.00 |
| SuperMimic | 151–152 | 2.49 | 0.00 |
| Imitation | 150–151 | 2.47 | 0.00 |

## Physical model

Measured width is the widest gap between panel footprints, excluding the arm.
The second and fourth joint command scales are 1.30 rad.

The general MJCF world model does not implement pin constraints. For imagined rollouts only, use
nine Panda coordinates and rail displacement with their velocities. The model learns the effect of
the folded panels from full-physics transitions. It cannot predict independent hinge motion or pin
error. The policy tracks arm pose and a differentiable ideal clearance derived from rail travel and
the synchronized Z geometry. Physical evaluation uses the full model.
