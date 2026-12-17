# Guided three-panel opening pilot

| Goal | Configuration | Result |
| --- | --- | --- |
| Hold at least 90% of the calibrated opening for 0.5 s | NVIDIA H20, seeds 0, 1, 2 and rail damping 1, 2, 4 N·s/m | SuperTrack 9/9, SuperMimic 9/9 |
| Retain both finger contacts at every control sample | Same nine episodes per method | SuperTrack 8/9, SuperMimic 2/9 |

Imitation alone opened the door in all nine cases for each method. Neither final policy improved mean
clear-width tracking RMSE at nominal damping over its imitation baseline.

## Physical evaluation

The Panda starts in the same settled grasp for each evaluation. MuJoCo 4.1.0 steps the full fixture on CPU.
The policy runs on one NVIDIA H20. At each 2 ms physics step the three panel footprints determine the
widest gap. The target is 90% of 34.05 cm (using the unrounded stop geometry) continuously for 0.5 s
within 10 s. The arm is excluded from clearance. A lost contact means at least one 50 Hz sample lacked
active contact between the handle and both fingers. This need not mean the handle was permanently dropped.

Each final cell gives simulated seconds to success, final clear width in cm and clear-width RMSE in cm.
The imitation column gives RMSE in cm before the model-based updates for both methods. A dagger marks
loss of contact. These are the last checkpoints, with no selection. All conditions share a single start.

| Seed | Damping (N·s/m) | SuperTrack | SuperMimic | Imitation |
| --- | --- | --- | --- | --- |
| 0 | 1 | 3.00 / 33.67 / 0.189 | 3.02 / 33.59 / 0.087 | 0.075 |
| 0 | 2 | 3.00 / 33.67 / 0.187 | 3.04 / 33.60 / 0.103 | 0.074 |
| 0 | 4 | 3.00 / 33.67 / 0.181 | 3.04 / 33.57 / 0.110 † | 0.074 |
| 1 | 1 | 3.00 / 33.73 / 0.236 | 3.02 / 33.58 / 0.332 † | 0.078 |
| 1 | 2 | 3.00 / 33.73 / 0.234 | 3.02 / 33.58 / 0.331 † | 0.074 |
| 1 | 4 | 3.00 / 33.72 / 0.230 | 3.02 / 33.58 / 0.331 † | 0.075 |
| 2 | 1 | 3.00 / 33.66 / 0.430 | 3.08 / 33.14 / 1.564 † | 0.227 |
| 2 | 2 | 3.00 / 33.62 / 0.485 † | 3.06 / 33.38 / 0.866 † | 0.246 † |
| 2 | 4 | 3.02 / 33.64 / 0.503 | 3.06 / 33.40 / 0.932 † | 0.272 |

CPU replay of all six final policies preserved all 18 successes and completion times. One contact flag
changed. SuperTrack seed 2 at 1 N·s/m lost contact on CPU replay and retained it with H20 inference.

## World model and budget

The shared reference is the opening half of the scripted cycle (200 physical transitions including
the dwell). It is generated once at 2 N·s/m. Each run uses 300 model updates, 1,600 imitation updates
and 100 policy updates with the [drawer training settings](README.md#drawer-training-pilot).
The second and fourth joint command scales are 1.30 rad to accommodate the longer pull. The control
prior remains zero. The next reference pose stays at the final target after the clip ends.

The general MJCF world model does not implement pin constraints. For imagined rollouts only, use
nine Panda coordinates and rail displacement with their velocities. The model learns the effect of
the folded panels from full-physics transitions. It cannot predict independent hinge motion or pin
error. The policy tracks arm pose and a differentiable ideal clearance derived from rail travel and
the synchronized Z geometry. The maximum difference from measured clearance on the demonstration was
0.003 mm. This check covers the reference trajectory only. Evaluation always uses measured panel geometry.

This fixed-budget offline pilot does not measure how many online transitions are needed to reach
90% validation success.
