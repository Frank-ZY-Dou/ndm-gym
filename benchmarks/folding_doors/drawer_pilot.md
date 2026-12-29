# Drawer tracking pilot

| Goal | Configuration | Result |
| --- | --- | --- |
| Hold 18 cm of drawer travel for 0.5 s within 10 s | MuJoCo 3.15.0, CPU training and inference, one settled grasp | Both methods and their imitation baselines succeeded in all nine episodes each |

Each group contains three training seeds × three rail settings from one start.

| Measure | SuperTrack | SuperMimic | Imitation (shared) |
| --- | --- | --- | --- |
| Episodes that opened the drawer | 9/9 | 9/9 | 9/9 |
| Episodes with two-finger contact at every sample | 9/9 | 9/9 | 9/9 |
| Control samples without two-finger contact | 0 of 1,010 (0.00%) | 0 of 996 (0.00%) | 0 of 1,026 (0.00%) |
| Tracking RMSE (cm), mean (range) | 0.329 (0.236–0.416) | 0.332 (0.228–0.529) | 0.075 (0.069–0.084) |
| Simulated time to success (s), mean (range) | 2.24 (2.22–2.26) | 2.21 (2.18–2.24) | 2.28 (2.28–2.28) |

With three seeds and three settings each from one start, differences between the methods are not established.

Each run uses one 113-transition demonstration, 300 model updates, 1,600 imitation updates
and 100 imagined policy updates. Both checkpoints are reloaded from disk without selection.
Imitation already reached the goal in every case. These offline runs cannot establish online sample efficiency.
With this fixed budget, the final policies have higher tracking RMSE than the imitation policy they start from. This
holds in 18 of 18 episodes here and in 36 of 36 over both pilots.

[Reproduce both tables](README.md#reproduce-both-pilots) · [Episode data](episodes.csv)

## Results by seed

Cells show simulated seconds to success / final opening (cm) / tracking RMSE (cm) / two-finger contact (%).
A dagger marks at least one 50 Hz sample without both fingers on the handle.
The imitation checkpoints agree across methods at every setting and are shown once.

| Seed | Rail friction loss (N) | SuperTrack | SuperMimic | Imitation |
| --- | --- | --- | --- | --- |
| 0 | 0.5 | 2.22 / 19.97 / 0.348 / 100.0% | 2.22 / 19.89 / 0.248 / 100.0% | 2.28 / 19.58 / 0.069 / 100.0% |
| 0 | 1 | 2.22 / 19.97 / 0.344 / 100.0% | 2.22 / 19.88 / 0.245 / 100.0% | 2.28 / 19.58 / 0.072 / 100.0% |
| 0 | 2 | 2.22 / 19.96 / 0.336 / 100.0% | 2.22 / 19.87 / 0.239 / 100.0% | 2.28 / 19.57 / 0.078 / 100.0% |
| 1 | 0.5 | 2.26 / 19.70 / 0.242 / 100.0% | 2.24 / 19.78 / 0.235 / 100.0% | 2.28 / 19.60 / 0.071 / 100.0% |
| 1 | 1 | 2.26 / 19.69 / 0.240 / 100.0% | 2.24 / 19.78 / 0.232 / 100.0% | 2.28 / 19.60 / 0.072 / 100.0% |
| 1 | 2 | 2.26 / 19.68 / 0.236 / 100.0% | 2.24 / 19.77 / 0.228 / 100.0% | 2.28 / 19.59 / 0.075 / 100.0% |
| 2 | 0.5 | 2.24 / 19.69 / 0.416 / 100.0% | 2.18 / 20.00 / 0.529 / 100.0% | 2.28 / 19.66 / 0.078 / 100.0% |
| 2 | 1 | 2.26 / 19.70 / 0.408 / 100.0% | 2.18 / 19.99 / 0.522 / 100.0% | 2.28 / 19.65 / 0.079 / 100.0% |
| 2 | 2 | 2.26 / 19.69 / 0.395 / 100.0% | 2.18 / 19.98 / 0.509 / 100.0% | 2.28 / 19.64 / 0.084 / 100.0% |

## Nominal action change

Mean absolute change between consecutive 50 Hz commands, averaged over seven arm joints and
then over seeds for policies. The script and the policies all stop on success. The imitation row is
the baseline for the final policies. The gripper is measured separately in native command units.

| Source | Samples per episode | Arm (mrad/step) | Gripper (units/step) |
| --- | --- | --- | --- |
| Script | 113 | 1.87 | 0.00 |
| SuperTrack | 111–113 | 1.89 | 0.00 |
| SuperMimic | 109–112 | 1.96 | 0.00 |
| Imitation | 114 | 1.84 | 0.00 |
