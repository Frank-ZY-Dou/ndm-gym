# Adroit Door replay and supervised control

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

The native hand replays the demonstration without assistance forces or door actuators.
[World-model training results](results_a100.md) cover both tracking methods.

Source: DAPG `9a1de23df6574e1b94e1da742e3326eb1f61c013`,
`dapg/demonstrations/door-v0_demos.pickle`, SHA256
`d6ec9a090261f901e5c9bf10082799e30c8d34c3f28aef4026e492a1aefc96c3`.
[Primary source](https://github.com/aravindr93/hand_dapg/tree/9a1de23df6574e1b94e1da742e3326eb1f61c013).
DAPG repository Apache-2.0; no data or model assets are redistributed here.
Gymnasium-Robotics separately supplies native Adroit assets with its own notices.

Eight of the 25 demonstrations reached 1.35 rad. Clip 23 opened the door with less penetration than clip 11.
The replay and training measurements therefore cover a selected demonstration.

Verified physics: Gymnasium-Robotics 1.3.1, MuJoCo 3.1.6, Python 3.9.6,
2 ms physics / five substeps per control (100 Hz). Clip 23: 226 controls,
final door angle 1.536375553 rad, maximum 1.582222727 rad;
maximum latch angle 1.676481657 rad. Two substep runs had zero qpos discrepancy.
520 of 1130 substeps had contacts. Native soft constraints allow measured joint
limit excess 0.048877443 (ARRy, rad) and penetration 4.406944 mm. These are
measurements under the original controller and model parameters.

Historical observations are not synchronized complete states: the initial state
and first hand observation differ, and per-frame qpos[0]/qvel are absent.
Door observation RMSE is 0.037483721 rad (max 0.169990095); latch RMSE
0.020168960 rad (max 0.052608175). Exported references are explicitly
**replay-derived**, including full initial and post-control qpos/qvel.

Supported-runtime comparison: Python 3.12.3 / MuJoCo 3.15.0, CPU only,
same restored state and 226 native controls on the exported original model.
All states remained finite; final door 1.539469218 rad, maximum 1.580814108 rad,
latch maximum 1.676828541 rad. Door RMSE relative to 3.1.6 is 0.002534777 rad;
maximum qpos difference is 0.067876976. This establishes opening under the
new engine, not engine equivalence or a validated training integration.
Obsolete XML capacity attributes were removed for the new loader; physical
parameters, controls and force arrays were unchanged.

## Supervised residual control

On CPU with MuJoCo 3.15.0, the policy fits 1,500 minibatches of 128 targets per seed.
The joint feedback gain is 0.3, with training offsets of ±0.005 and ±0.01 rad on ARRz.
Evaluation uses all 226 controls at 0, ±0.0075 and ±0.015 rad on the same clip.
All three final checkpoints open 5/5 starts. Reloading the checkpoints reproduces the states and actions exactly.
Training alone takes 2.0202, 1.9705 and 1.9643 s for seeds 29301, 29302 and 29303, respectively.

| Seed | Hand RMSE (rad) | Door RMSE (rad) | Latch RMSE (rad) |
|---|---:|---:|---:|
| 29301 | .00377011 | .00416773 | .00196904 |
| 29302 | .00513703 | .00138272 | .00384658 |
| 29303 | .00384766 | .00526962 | .00448036 |
| Mean ± sample SD | .00425160 ± .00076778 | .00360669 ± .00200327 | .00343199 ± .00130598 |

The zero-residual baseline also opens 5/5 starts. Its hand, door and latch RMSE values are 0.00278775,
0.00417984 and 0.00228456 rad. The supervised correction lowers mean door error and raises hand and latch error.
