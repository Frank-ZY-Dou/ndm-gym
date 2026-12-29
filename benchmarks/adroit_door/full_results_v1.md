# Full-budget Adroit Door tracking results

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

The hand follows a 226-control clip. Both methods use the same 256 starts, one nominal and 255 with hand and root
perturbations. These are the contributed L40S measurements. [A100 results](results_a100.md) also cover a door and
latch offset.

| goal | configuration | result |
|---|---|---|
| most accurate, demonstration start | `train_door_full --method supertrack` and `--method supermimic`, 20,000 iterations | return 9.02324 ± 0.01019 and 8.92959 ± 0.05251 (seeds 0–2, L40S) |

All 1,536 policy episodes open the door. The untrained reference controls also open every start and give a higher return of 9.03533.

The [Door configurations](README.md) adapt `hand-supertrack-accurate` and `hand-supermimic-accurate`
at `69b818e2f7eae33828b8de0f434409d72394555e` to joint states and residual controls in native MuJoCo.
Each run collects 65,536 warmup transitions and trains for 40,960,000 transitions in 2,048 worlds.

## Final tracking

Each trained entry is the **mean ± sample standard deviation over three training seeds**, after averaging each seed over all 256 starts. The control column is the mean over the same starts without training; it has no training-seed standard deviation. Higher return and opening are better; lower errors are better.

| Metric | Deployed reference-control prior | SuperTrack | SuperMimic |
| --- | ---: | ---: | ---: |
| Tracking return ↑ | 9.03533 | 9.02324 ± 0.01019 | 8.92959 ± 0.05251 |
| Root translation RMSE ↓ (mm) | 0.5789 | 0.5647 ± 0.0335 | 1.0705 ± 0.1822 |
| Hand RMSE ↓ (rad) | 0.00387 | 0.02183 ± 0.00731 | 0.04931 ± 0.00570 |
| Door RMSE ↓ (rad) | 0.00420 | 0.00492 ± 0.00235 | 0.01662 ± 0.01081 |
| Latch RMSE ↓ (rad) | 0.00251 | 0.00365 ± 0.00147 | 0.02470 ± 0.01057 |
| Final opening ↑ (%) | 100.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

SuperTrack slightly reduces root translation error, but worsens hand, door and latch errors and total return. SuperMimic worsens all four mean tracking errors and return. The control prior physically replays an already successful demonstration, so these small initial perturbations provide a strong control baseline and limited room for improvement. Opening alone conceals these tracking regressions.

The control uses the same float32 rounding as the deployed policy. Replaying in float64 changes the mean return by
less than 3e-9. [Full results](full_results_v1.json) · [Control precision](control_precision_comparison_v1.json)

## Every final seed

| Method | Seed | Return | Root (mm) | Hand (rad) | Door (rad) | Latch (rad) | Opening | Train (min) | Eval (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| supertrack | 0 | 9.01148 | 0.5921 | 0.03027 | 0.00742 | 0.00529 | 256/256 | 87.48 | 5.73 |
| supertrack | 1 | 9.02927 | 0.5746 | 0.01765 | 0.00275 | 0.00318 | 256/256 | 88.66 | 5.75 |
| supertrack | 2 | 9.02898 | 0.5273 | 0.01757 | 0.00459 | 0.00247 | 256/256 | 86.68 | 5.78 |
| supermimic | 0 | 8.97498 | 0.8695 | 0.04286 | 0.01068 | 0.01700 | 256/256 | 90.55 | 5.72 |
| supermimic | 1 | 8.94171 | 1.1174 | 0.05366 | 0.01008 | 0.02034 | 256/256 | 92.76 | 5.71 |
| supermimic | 2 | 8.87208 | 1.2247 | 0.05140 | 0.02909 | 0.03675 | 256/256 | 88.02 | 5.69 |

## Training and evaluation cost

Each run uses an L40S and eight physical cores. Three seeds can run concurrently on a shared host.
Training takes 87.61 ± 1.00 min per SuperTrack seed and 90.44 ± 2.37 min per SuperMimic seed.
The clock starts after loading the reference and model. Evaluation includes writing the results.

The six runs span 183.27 min and 8.9949 GPU-hours of allocated time including warmup, startup, training and evaluation.
A separate launch ended before training and accounts for another 20.80 s and 0.0172 allocated GPU-hours.
The [CPU measurements](collector_speed_v1.json) cover collection alone.

## Policy preview

[Normalized tracking RMSE](presentation_plan_v1.json) over all seeds and starts is 0.042896 for SuperTrack
and 0.114529 for SuperMimic. The preview uses seed 0 and the nominal start of the lower-error configuration.

![SuperTrack final policy in the native Adroit scene](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/adroit_door/policy.webp)

*SuperTrack at 20,000 iterations, seed 0, episode 0. Every second frame from 0 through 225 at native speed.*

[Camera and frame range](preview_v1.json) · [DAPG and Gymnasium-Robotics credits](../../NOTICE) ·
[Preparation, training and rendering](../../docs/tasks/adroit_door.md)

The [preparation check](preparation_equivalence_v1.json) reproduces the position, velocity and action arrays exactly.
Repeating evaluation from all six saved checkpoints reproduces the physical arrays and per-episode metrics
for all 1,536 episodes.
