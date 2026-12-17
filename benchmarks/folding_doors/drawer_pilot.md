# Drawer tracking pilot

| Goal | Configuration | Result |
| --- | --- | --- |
| Open and hold | MuJoCo 4.1.0 on CPU, NVIDIA H20 policy inference, seeds 0, 1, 2 and rail friction losses 0.5, 1 and 2 N | SuperTrack 9/9, SuperMimic 9/9 |
| Retain both finger contacts at 50 Hz | Same nine episodes per method | SuperTrack 7/9, SuperMimic 9/9 |

At 1 N, imitation alone opened the drawer for all three seeds and had lower tracking error than either final policy.

## Scope

One fixed start and a single 113-transition demonstration per run. Each method used 300 world-model updates,
1,600 imitation updates and 100 policy updates. There was no online collection after the demonstration.
Training used one NVIDIA H20. The table below uses the last update, with no checkpoint selection.
See [training commands](README.md#drawer-training-pilot) and use `--device cuda` for both training and inference.
The pilot evaluated the imitation policy in memory. The current runner also saves it separately.

## Results by seed

Each cell gives simulated seconds to success and drawer tracking RMSE in cm over that episode. A dagger
marks a loss of two-finger contact at one or more control samples. Success requires at least 18 cm
for 0.5 s within 10 s. Contact loss is recorded independently.

| Seed | Rail friction loss | SuperTrack (s / cm) | SuperMimic (s / cm) |
| --- | --- | --- | --- |
| 0 | 0.5 N | 2.24 / 0.256 | 2.24 / 0.149 |
| 0 | 1 N | 2.24 / 0.252 | 2.24 / 0.147 |
| 0 | 2 N | 2.24 / 0.244 | 2.24 / 0.144 |
| 1 | 0.5 N | 2.28 / 0.240 | 2.24 / 0.263 |
| 1 | 1 N | 2.28 / 0.229 | 2.24 / 0.260 |
| 1 | 2 N | 2.28 / 0.205 | 2.24 / 0.255 |
| 2 | 0.5 N | 2.22 / 0.735 † | 2.24 / 0.322 |
| 2 | 1 N | 2.44 / 1.333 † | 2.24 / 0.319 |
| 2 | 2 N | 2.26 / 0.575 | 2.24 / 0.312 |

At 1 N, both zero-output policies timed out for every seed. Both imitation policies reached the
target in 2.28 s with RMSE of 0.062, 0.070 and 0.080 cm for seeds 0, 1 and 2 respectively.

Replaying the six H20 checkpoints with CPU inference on the merged fixture preserved all 18 successes.
One contact outcome changed. At seed 2 and 1 N, SuperTrack reached the target in 2.24 s with both fingers
in contact and 0.672 cm RMSE. The H20 run used the pre-merge fixture, which checked the hold at control
boundaries. The merged fixture also remembers a hold completed between control boundaries. The source of
the trajectory difference has not been isolated.
