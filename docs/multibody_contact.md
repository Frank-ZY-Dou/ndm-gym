# Multi-body contact dynamics and closed-loop planning

A world model predicts how rigid objects move through contact in three MuJoCo scenes:

- `domino_cascade`: a curved chain of toppling dominoes.
- `rigid_pile`: boxes, cylinders and spheres dropping into a walled arena.
- `clutter_push_mpc`: a force-limited pusher moving a target block to a goal among other blocks.

Accuracy is the open-loop position RMSE after 8, 16 or 32 frames on held-out episodes. In the pushing scene, a CEM planner
chooses the pusher's moves on the model and MuJoCo executes them. Two models are compared: a Transformer-based network
structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)) and an MLP. Objects enter both
models in a fixed order: along the chain, by layer, or by starting position.

| goal | configuration | result |
|---|---|---|
| most accurate (8 dominoes / 8 pile objects / 6 blocks) | `MultiBodyRigidFormer`, 0.55 m contact cutoff | 32-frame RMSE 28.517 ± 2.150 / 59.932 ± 28.459 / 50.586 ± 7.528 mm; `MultiBodyMLP` 76.989 ± 3.825 / 75.853 ± 2.027 / 118.650 ± 5.535 mm. On the pile 2 of 5 seeds are above the MLP. 4.50 / 4.37 / 4.41× the MLP's time per training step (time to the target, not engineered). Seeds 0–4, one A100 40GB SXM4 per run |
| most accurate with more objects than in training | `MultiBodyRigidFormer` trained on 8 / 8 / 6, run on 32 / 32 / 20 | 28.728 ± 3.600 / 133.027 ± 42.237 / 46.223 ± 3.835 mm; `MultiBodyMLP` trained on 32 / 32 / 20, 81.418 ± 0.733 / 188.236 ± 2.983 / 90.046 ± 1.890 mm. Seeds 0–4, A100 40GB SXM4 |
| most accurate, planning success (10 blocks) | CEM MPC on `MultiBodyRigidFormer` trained on 10 blocks | 66.67 ± 6.12 % of 60 episodes; on `MultiBodyMLP` trained on 10, 0.33 ± 0.75 %. CEM on MuJoCo 98.33 %, a scripted heuristic 20.00 % (CPU). Seeds 0–4, A100 40GB SXM4 |
| time to the target, not engineered | `MultiBodyMLP` and `MultiBodyRigidFormer`; target: the MLP's final 16-frame validation error on the same seed | `MultiBodyMLP` gets there first on 12 of 15 seeds, after 95.5–195.5 / 31.1–89.1 / 34.9–99.5 s; `MultiBodyRigidFormer` reaches it on 5 / 3 / 5 of 5 seeds, after 114.1–212.9 / 18.0–105.1 / 50.2–154.6 s, then goes lower. The MLP never reaches the Transformer's final error, except on 2 pile seeds (7.8 and 20.0 s). Seeds 0–4, A100 40GB SXM4 |

After training, the Transformer's 32-frame error is below the MLP's on every seed for dominoes and pushing and on three of
five seeds for the pile, at about 4.4 times the MLP's time per training step, with the MLP first to its own final error on
12 of 15 seeds (time to the target, not engineered).

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/multibody/grid.webp" alt="Top: 32 toppling dominoes in MuJoCo and as predicted open loop by the Transformer trained on 8 and by the MLP trained on 32. Bottom: one start among 10 blocks, the pusher's moves planned by CEM on MuJoCo, on the Transformer and on the MLP, both trained on 10, and executed in MuJoCo; the disc marks the goal" width="100%"/></p>
<p align="center"><sub>Top: 32 dominoes, one 32-frame window from the true state. Bottom: 10 blocks, each plan executed in MuJoCo.<br>Each model at its seed with the median 32-frame error, on the first test and planning episodes, at half speed.</sub></p>

## Why one model fits any number of objects

- **One token per object, shared weights.** Every object is a token, and every token goes through the same weights.
  No input belongs to "object 3", so the model runs unchanged on 6, 14 or 32 objects. Reordering the objects reorders
  the predictions.
- **Pairwise geometry.** Attention between two objects reads their relative position and velocity. The model gets no
  absolute horizontal position; the MLP does.
- **A distance cutoff keeps interactions local.** Objects farther apart than 0.55 m do not attend to each other; the
  weight falls smoothly to zero at the cutoff. Information still passes along chains of nearer neighbours.
- **The flat MLP** concatenates all objects into one input vector. It is trained again for each object count.

The model follows [Dou et al., 2026](https://arxiv.org/abs/2605.09196) ([project page](https://frank-zy-dou.github.io/projects/RigidFormer/)).

## The cutoff keeps zero-shot error flat on dominoes

The same model without the cutoff, with the same settings and stopping rule, shows what the cutoff does.
32-frame RMSE (mm), mean ± sd over seeds 0–4; both were trained on the first count of each scene.

| scene | objects | with cutoff | without cutoff | seeds lower with the cutoff |
|---|---|---|---|---|
| `domino_cascade` | 8 (training) | 28.517 ± 2.150 | 27.861 ± 2.296 | 2 of 5 |
| | 14 | 28.246 ± 2.835 | 34.791 ± 2.831 | 5 of 5 |
| | 20 | 29.153 ± 3.273 | 44.667 ± 6.437 | 5 of 5 |
| | 32 | 28.728 ± 3.600 | 63.389 ± 14.763 | 5 of 5 |
| `rigid_pile` | 8 (training) | 59.932 ± 28.459 | 56.267 ± 31.686 | 4 of 5 |
| | 14 | 89.727 ± 28.677 | 83.065 ± 26.661 | 3 of 5 |
| | 20 | 103.913 ± 31.584 | 94.708 ± 25.340 | 4 of 5 |
| | 32 | 133.027 ± 42.237 | 119.603 ± 28.522 | 4 of 5 |
| `clutter_push_mpc` | 6 (training) | 50.586 ± 7.528 | 45.267 ± 2.169 | 2 of 5 |
| | 10 | 49.664 ± 3.381 | 47.187 ± 2.148 | 1 of 5 |
| | 14 | 45.402 ± 2.989 | 42.227 ± 1.711 | 2 of 5 |
| | 20 | 46.223 ± 3.835 | 41.294 ± 1.390 | 1 of 5 |

- **Dominoes.** Without the cutoff, error grows from 27.861 to 63.389 mm as the chain grows from 8 to 32. With it, error
  stays at 28.246–29.153 mm. In a long chain most dominoes are far from any given one, and the cutoff keeps them out of
  its attention.
- **Pile.** No consistent effect. The means are lower without the cutoff because seed 4 with it settled at a poor
  solution (87.707 against 41.519 mm at 8 objects).
- **Pushing.** The 32-frame error is lower without the cutoff at every count; at 8 frames the means differ by at most
  0.377 mm. In planning on 14 blocks the cutoff gives the higher success on all five seeds (36.00 ± 6.93 % against 27.67
  ± 4.50 %), but no single seed's paired test is below 0.05 (p 0.078354–0.823803).

    At 6 and 10 blocks the success rates are close (55.33 ± 13.46 against 52.33 ± 6.08 %, 46.33 ± 10.63 against 44.33 ±
    1.90 %).

- **Cost.** The cutoff makes each training step 1.19–1.20 times as long (as implemented; time to the target, not engineered).

Only the cutoff was removed. The shares of the shared weights, the pairwise geometry and the missing absolute position
are not measured.

## Accuracy at the training count

32-frame RMSE (mm) on held-out episodes, every seed.

| scene (objects) | model | mean ± sd, s0–s4 | s1–s4 |
| --- | --- | --- | --- |
| `domino_cascade` (8) | `MultiBodyRigidFormer` | 28.517 ± 2.150 | 28.623 ± 2.467 |
|  | `MultiBodyMLP` | 76.989 ± 3.825 | 76.161 ± 3.864 |
| `rigid_pile` (8) | `MultiBodyRigidFormer` | 59.932 ± 28.459 | 64.725 ± 30.442 |
|  | `MultiBodyMLP` | 75.853 ± 2.027 | 75.793 ± 2.336 |
| `clutter_push_mpc` (6) | `MultiBodyRigidFormer` | 50.586 ± 7.528 | 52.276 ± 7.519 |
|  | `MultiBodyMLP` | 118.650 ± 5.535 | 119.437 ± 6.060 |

Seed by seed:

| scene (objects) | model | s0 | s1 | s2 | s3 | s4 |
| --- | --- | --- | --- | --- | --- | --- |
| `domino_cascade` (8) | `MultiBodyRigidFormer` | 28.090 | 30.021 | 28.616 | 25.159 | 30.698 |
|  | `MultiBodyMLP` | 80.303 | 78.838 | 76.640 | 78.608 | 70.557 |
| `rigid_pile` (8) | `MultiBodyRigidFormer` | 40.761 | 40.510 | 94.193 | 36.488 | 87.707 |
|  | `MultiBodyMLP` | 76.091 | 74.070 | 73.861 | 78.842 | 76.399 |
| `clutter_push_mpc` (6) | `MultiBodyRigidFormer` | 43.827 | 50.306 | 51.001 | 62.810 | 44.987 |
|  | `MultiBodyMLP` | 115.503 | 117.237 | 128.239 | 117.877 | 114.394 |

At 16 and 8 frames, mean ± sd over seeds 0–4 (each seed in the [per-seed results](../benchmarks/multibody_contact/results.md)):

| scene | model | 16 frames | 8 frames |
|---|---|---|---|
| `domino_cascade` | `MultiBodyRigidFormer` | 17.404 ± 1.375 | 10.318 ± 0.868 |
| | `MultiBodyMLP` | 35.251 ± 1.426 | 17.203 ± 0.585 |
| `rigid_pile` | `MultiBodyRigidFormer` | 28.962 ± 9.321 | 14.951 ± 3.706 |
| | `MultiBodyMLP` | 36.793 ± 0.975 | 18.063 ± 0.551 |
| `clutter_push_mpc` | `MultiBodyRigidFormer` | 21.781 ± 3.099 | 9.700 ± 0.925 |
| | `MultiBodyMLP` | 53.879 ± 0.981 | 22.549 ± 0.771 |

On the pile, seeds 2 and 4 of the Transformer reached their best validation error early (steps 300 and 1,100).
They stopped at the earliest point the rule allows, 3,000 steps. Both are above the MLP on the same seed at 8, 16 and 32 frames.

Training, mean ± sd over seeds 0–4. Wall time includes the evaluations; time to the target, not engineered.

| scene | model | rule fired at step | steps run | best step |
| --- | --- | --- | --- | --- |
| `domino_cascade` | `MultiBodyRigidFormer` | 3,420 ± 396 | 4,420 ± 396 | 4,200 ± 640 |
|  | `MultiBodyMLP` | 2,580 ± 864 | 3,580 ± 864 | 3,580 ± 864 |
| `rigid_pile` | `MultiBodyRigidFormer` | 2,300 ± 424 | 3,300 ± 424 | 1,760 ± 1,048 |
|  | `MultiBodyMLP` | 2,140 ± 195 | 3,140 ± 195 | 1,420 ± 576 |
| `clutter_push_mpc` | `MultiBodyRigidFormer` | 3,440 ± 677 | 4,440 ± 677 | 3,780 ± 370 |
|  | `MultiBodyMLP` | 2,020 ± 45 | 3,020 ± 45 | 1,380 ± 753 |

The final anneal and the time:

| scene | model | anneal gain | ms per step | run, s |
| --- | --- | --- | --- | --- |
| `domino_cascade` | `MultiBodyRigidFormer` | 14.350 ± 9.057 % | 163.868 ± 2.925 | 723.67 ± 57.53 |
|  | `MultiBodyMLP` | 17.127 ± 2.515 % | 36.435 ± 3.169 | 131.26 ± 37.94 |
| `rigid_pile` | `MultiBodyRigidFormer` | 0.288 ± 0.441 % | 173.752 ± 4.193 | 572.80 ± 68.46 |
|  | `MultiBodyMLP` | 0.000 ± 0.000 % | 39.780 ± 0.808 | 125.02 ± 10.03 |
| `clutter_push_mpc` | `MultiBodyRigidFormer` | 6.196 ± 7.860 % | 170.242 ± 2.287 | 754.93 ± 107.26 |
|  | `MultiBodyMLP` | 0.197 ± 0.441 % | 38.595 ± 0.859 | 116.53 ± 1.10 |

The anneal gain is how much the final anneal lowered the best validation error, in %. On dominoes, 9 of the 10 runs still
gained more than 1 % over their last 500 steps, all inside the anneal (Transformer seeds 0–3, MLP seeds 0–4).

## Equal steps and equal wall-clock

32-frame RMSE (mm) of each model's validation-selected checkpoint had it stopped there, with that checkpoint's step.

| scene | seed | Transformer at the MLP's wall time | MLP, finished | at step 2,000: Transformer / MLP |
|---|---|---|---|---|
| `domino_cascade` | s0 | 64.774 (500) | 80.303 (3,100) | 50.322 / 100.357 |
| | s1 | 86.534 (700) | 78.838 (3,300) | 53.132 / 100.040 |
| | s2 | 71.302 (600) | 76.640 (3,400) | 39.544 / 95.446 |
| | s3 | 68.867 (600) | 78.608 (3,000) | 41.447 / 97.031 |
| | s4 | 44.057 (1,200) | 70.557 (5,100) | 43.190 / 96.355 |
| `rigid_pile` | s0 | 57.884 (700) | 76.091 (1,800) | 42.196 / 76.091 |
| | s1 | 63.276 (600) | 74.070 (800) | 41.324 / 74.070 |
| | s2 | 94.193 (300) | 73.861 (1,300) | 94.193 / 73.861 |
| | s3 | 41.732 (700) | 78.842 (2,200) | 36.906 / 78.884 |
| | s4 | 86.763 (200) | 76.399 (1,000) | 87.707 / 76.399 |
| `clutter_push_mpc` | s0 | 95.460 (400) | 115.503 (1,200) | 55.031 / 115.503 |
| | s1 | 100.179 (300) | 117.237 (900) | 68.843 / 117.237 |
| | s2 | 85.024 (600) | 128.239 (2,700) | 58.172 / 121.054 |
| | s3 | 103.947 (600) | 117.877 (1,200) | 84.745 / 117.877 |
| | s4 | 75.518 (500) | 114.394 (900) | 54.787 / 114.394 |

At the MLP's whole training time (time to the target, not engineered), the Transformer has been evaluated through step
500–1,200. Its selected checkpoint is from step 200–1,200:

- `domino_cascade`: its error is lower on 4 of 5 seeds; seed 1 is higher (86.534 against 78.838 mm).
- `rigid_pile`: lower on 3 of 5 seeds; seeds 2 and 4 are higher (94.193 and 86.763 against 73.861 and 76.399 mm).
- `clutter_push_mpc`: lower on 5 of 5 seeds (75.518–103.947 against 114.394–128.239 mm).

At step 2,000 both models select from the same evaluation points. The Transformer is lower on 5, 3 and 5 of 5 seeds.
The training-only clock (wall time without the evaluations) gives the same counts.

## Time to the target, not engineered

Two targets per seed: each model's final 16-frame validation error, and when each model first reached it. Wall seconds;
the training-only clock is in the [per-seed results](../benchmarks/multibody_contact/results.md#time-to-the-target-not-engineered).

| scene | seed | MLP's final error, mm | MLP reaches it, s | Transformer reaches it, s |
| --- | --- | --- | --- | --- |
| `domino_cascade` | s0 | 35.030 | 95.5 | 145.6 |
|  | s1 | 35.701 | 123.5 | 212.9 |
|  | s2 | 35.369 | 127.1 | 150.6 |
|  | s3 | 35.553 | 114.6 | 115.8 |
|  | s4 | 33.423 | 195.5 | 114.1 |
| `rigid_pile` | s0 | 34.494 | 73.0 | 105.1 |
|  | s1 | 34.238 | 31.1 | 67.8 |
|  | s2 | 33.310 | 52.1 | never |
|  | s3 | 34.890 | 89.1 | 18.0 |
|  | s4 | 34.180 | 39.0 | never |
| `clutter_push_mpc` | s0 | 51.142 | 47.1 | 120.5 |
|  | s1 | 49.916 | 35.1 | 50.2 |
|  | s2 | 50.269 | 99.5 | 51.1 |
|  | s3 | 49.649 | 47.0 | 154.6 |
|  | s4 | 49.604 | 34.9 | 85.2 |

The Transformer's final error, and when each first reaches it:

| scene | seed | Transformer's final error, mm | Transformer reaches it, s | MLP reaches it, s |
| --- | --- | --- | --- | --- |
| `domino_cascade` | s0 | 16.417 | 726.4 | never |
|  | s1 | 16.682 | 793.9 | never |
|  | s2 | 15.794 | 636.9 | never |
|  | s3 | 15.089 | 749.0 | never |
|  | s4 | 17.906 | 535.3 | never |
| `rigid_pile` | s0 | 21.992 | 511.9 | never |
|  | s1 | 21.676 | 405.6 | never |
|  | s2 | 37.406 | 52.4 | 20.0 |
|  | s3 | 20.131 | 373.8 | never |
|  | s4 | 38.074 | 187.6 | 7.8 |
| `clutter_push_mpc` | s0 | 22.815 | 637.0 | never |
|  | s1 | 21.610 | 599.6 | never |
|  | s2 | 21.009 | 563.8 | never |
|  | s3 | 23.888 | 707.8 | never |
|  | s4 | 20.621 | 713.0 | never |

- **The MLP's target.** The MLP gets there first on 12 of 15 seeds. The Transformer gets there first on three
  (`domino_cascade` seed 4, `rigid_pile` seed 3, `clutter_push_mpc` seed 2) and never on pile seeds 2 and 4.
- **The Transformer's target.** The MLP never reaches it, except on pile seeds 2 and 4, where it does so first.
- **Two metrics.** These targets use the 16-frame validation error, the selection metric. The wall-clock table above uses
  the 32-frame test error, where the MLP's error grows more over the longer rollout.

## More objects than in training

32 / 8-frame RMSE (mm), mean ± sd over seeds 0–4. Each scene's first row is the training count on its test episodes;
the other rows use the same 24 episodes at each count.

| scene | objects | `MultiBodyRigidFormer` trained on 8 (6 blocks) | `MultiBodyRigidFormer` trained on 14 (10 blocks) | `MultiBodyMLP` trained on this count |
|---|---|---|---|---|
| `domino_cascade` | 8 | 28.517 ± 2.150 / 10.318 ± 0.868 | — | 76.989 ± 3.825 / 17.203 ± 0.585 |
| | 14 | 28.246 ± 2.835 / 7.835 ± 0.642 | 25.247 ± 3.027 / 7.376 ± 0.503 | 96.726 ± 4.320 / 18.165 ± 0.526 |
| | 20 | 29.153 ± 3.273 / 6.771 ± 0.515 | — | 95.977 ± 1.396 / 17.371 ± 0.311 |
| | 32 | 28.728 ± 3.600 / 5.607 ± 0.408 | — | 81.418 ± 0.733 / 15.257 ± 0.133 |
| `rigid_pile` | 8 | 59.932 ± 28.459 / 14.951 ± 3.706 | — | 75.853 ± 2.027 / 18.063 ± 0.551 |
| | 14 | 89.727 ± 28.677 / 29.991 ± 3.462 | 66.334 ± 1.601 / 21.263 ± 0.299 | 109.160 ± 0.928 / 31.070 ± 0.301 |
| | 20 | 103.913 ± 31.584 / 37.899 ± 4.158 | — | 133.197 ± 0.800 / 38.637 ± 0.290 |
| | 32 | 133.027 ± 42.237 / 54.738 ± 10.094 | — | 188.236 ± 2.983 / 56.445 ± 0.345 |
| `clutter_push_mpc` | 6 | 50.586 ± 7.528 / 9.700 ± 0.925 | — | 118.650 ± 5.535 / 22.549 ± 0.771 |
| | 10 | 49.664 ± 3.381 / 11.354 ± 0.686 | 40.523 ± 1.647 / 9.621 ± 0.500 | 99.512 ± 2.285 / 21.212 ± 0.441 |
| | 14 | 45.402 ± 2.989 / 11.087 ± 0.419 | — | 92.592 ± 2.384 / 18.437 ± 0.183 |
| | 20 | 46.223 ± 3.835 / 12.075 ± 0.524 | — | 90.046 ± 1.890 / 18.625 ± 0.250 |

*Above the training count, the first data column runs zero-shot: no further training.*

- **Dominoes and pushing.** Zero-shot error is lower than the MLP's on every seed at every count. At 32 dominoes part of
  the chain has not fallen when an episode ends, so the per-domino error mixes falling and standing dominoes.
- **Pile.** Zero-shot error varies widely across seeds (sd 28.677–42.237 mm at 32 frames). Seed 4 is above the MLP
  trained at 14, 20 and 32 objects, and seed 2 at 14.
- **Pile, 8 frames.** Zero-shot error is about level with the MLP trained at each count: lower on 4, 2 and 3 of 5 seeds
  at 14, 20 and 32 objects.
- **Trained at the larger count.** The Transformer is lower than the MLP on every seed in all three scenes. Its training
  step took 4.39 / 4.59 / 4.33 times the MLP's there (166.455 / 177.018 / 169.909 against 37.951 / 38.607 / 39.257 ms;
  time to the target, not engineered).

## Closed-loop planning

CEM replans the pusher's moves at every control step on the model; MuJoCo executes them. CEM optimizes four control
knots over a 16-step horizon with 64 candidates and three iterations, for at most 65 control steps. An episode succeeds
when the target block ends within 80 mm of its goal in the horizontal plane. Every row at one block count runs the same
60 episodes.

Successes per seed with the 95% Wilson interval of the success fraction:

| blocks | planner's model | success fraction, mean ± sd (s0–s4) | s1–s4 |
| --- | --- | --- | --- |
| 6 | `MultiBodyRigidFormer` trained on 6 | 0.5533 ± 0.1346 | 0.5417 ± 0.1525 |
|  | `MultiBodyMLP` trained on 6 | 0.0100 ± 0.0091 | 0.0125 ± 0.0083 |
| 10 | `MultiBodyRigidFormer` trained on 10 | 0.6667 ± 0.0612 | 0.6583 ± 0.0674 |
|  | `MultiBodyRigidFormer` trained on 6 | 0.4633 ± 0.1063 | 0.4458 ± 0.1142 |
|  | `MultiBodyMLP` trained on 10 | 0.0033 ± 0.0075 | 0.0042 ± 0.0083 |
| 14 | `MultiBodyRigidFormer` trained on 6 | 0.3600 ± 0.0693 | 0.3583 ± 0.0799 |
|  | `MultiBodyMLP` trained on 14 | 0.0300 ± 0.0342 | 0.0333 ± 0.0385 |

Seed by seed:

| blocks | planner's model | s0 | s1 | s2 | s3 | s4 |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | `MultiBodyRigidFormer` trained on 6 | 36/60 [0.4737, 0.7143] | 27/60 [0.3309, 0.5751] | 37/60 [0.4902, 0.7291] | 23/60 [0.2709, 0.5098] | 43/60 [0.5923, 0.8149] |
|  | `MultiBodyMLP` trained on 6 | 0/60 [0.0000, 0.0602] | 1/60 [0.0029, 0.0886] | 1/60 [0.0029, 0.0886] | 0/60 [0.0000, 0.0602] | 1/60 [0.0029, 0.0886] |
| 10 | `MultiBodyRigidFormer` trained on 10 | 42/60 [0.5749, 0.8010] | 34/60 [0.4410, 0.6843] | 43/60 [0.5923, 0.8149] | 42/60 [0.5749, 0.8010] | 39/60 [0.5236, 0.7583] |
|  | `MultiBodyRigidFormer` trained on 6 | 32/60 [0.4089, 0.6537] | 33/60 [0.4249, 0.6691] | 28/60 [0.3463, 0.5911] | 17/60 [0.1851, 0.4077] | 29/60 [0.3618, 0.6069] |
|  | `MultiBodyMLP` trained on 10 | 0/60 [0.0000, 0.0602] | 1/60 [0.0029, 0.0886] | 0/60 [0.0000, 0.0602] | 0/60 [0.0000, 0.0602] | 0/60 [0.0000, 0.0602] |
| 14 | `MultiBodyRigidFormer` trained on 6 | 22/60 [0.2562, 0.4932] | 21/60 [0.2417, 0.4764] | 24/60 [0.2857, 0.5263] | 15/60 [0.1578, 0.3723] | 26/60 [0.3157, 0.5590] |
|  | `MultiBodyMLP` trained on 14 | 1/60 [0.0029, 0.0886] | 0/60 [0.0000, 0.0602] | 0/60 [0.0000, 0.0602] | 4/60 [0.0262, 0.1593] | 4/60 [0.0262, 0.1593] |

The two references on the same episodes, on CPU and without a seed:

| blocks | scripted heuristic | CEM on MuJoCo |
|---|---|---|
| 6 | 12/60 [0.1183, 0.3178], final distance 332.99 mm | 57/60 [0.8630, 0.9829], 86.76 mm |
| 10 | 12/60 [0.1183, 0.3178], 317.85 mm | 59/60 [0.9114, 0.9971], 77.07 mm |
| 14 | 3/60 [0.0171, 0.1370], 296.44 mm | 59/60 [0.9114, 0.9971], 73.78 mm |

Paired per seed on the same 60 episodes: n10 / n01 (n10 = the former succeeds where the latter fails, n01 the reverse)
and the exact two-sided McNemar p, to six decimals.

| blocks | former / latter | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|
| 6 | Transformer / MLP, both trained on 6 | 36/0, 0.000000 | 26/0, 0.000000 | 36/0, 0.000000 | 23/0, 0.000000 | 42/0, 0.000000 |
| 6 | Transformer / heuristic | 28/4, 0.000019 | 20/5, 0.004077 | 26/1, 0.000000 | 14/3, 0.012726 | 34/3, 0.000000 |
| 6 | Transformer / CEM on MuJoCo | 1/22, 0.000006 | 0/30, 0.000000 | 0/20, 0.000002 | 0/34, 0.000000 | 0/14, 0.000122 |
| 6 | MLP / heuristic | 0/12, 0.000488 | 1/12, 0.003418 | 1/12, 0.003418 | 0/12, 0.000488 | 1/12, 0.003418 |
| 10 | Transformer / MLP, both trained on 10 | 42/0, 0.000000 | 33/0, 0.000000 | 43/0, 0.000000 | 42/0, 0.000000 | 39/0, 0.000000 |
| 10 | Transformer trained on 6 / MLP trained on 10 | 32/0, 0.000000 | 32/0, 0.000000 | 28/0, 0.000000 | 17/0, 0.000015 | 29/0, 0.000000 |
| 10 | Transformer trained on 6 / heuristic | 24/4, 0.000180 | 24/3, 0.000049 | 17/1, 0.000145 | 11/6, 0.332306 | 19/2, 0.000221 |
| 10 | Transformer trained on 6 / CEM on MuJoCo | 1/28, 0.000000 | 0/26, 0.000000 | 0/31, 0.000000 | 0/42, 0.000000 | 0/30, 0.000000 |
| 10 | MLP trained on 10 / heuristic | 0/12, 0.000488 | 0/11, 0.000977 | 0/12, 0.000488 | 0/12, 0.000488 | 0/12, 0.000488 |
| 14 | Transformer trained on 6 / MLP trained on 14 | 22/1, 0.000006 | 21/0, 0.000001 | 24/0, 0.000000 | 13/2, 0.007385 | 23/1, 0.000003 |
| 14 | Transformer trained on 6 / heuristic | 21/2, 0.000066 | 19/1, 0.000040 | 23/2, 0.000019 | 15/3, 0.007538 | 26/3, 0.000015 |
| 14 | Transformer trained on 6 / CEM on MuJoCo | 0/37, 0.000000 | 0/38, 0.000000 | 0/35, 0.000000 | 0/44, 0.000000 | 0/33, 0.000000 |
| 14 | MLP trained on 14 / heuristic | 1/3, 0.625000 | 0/3, 0.250000 | 0/3, 0.250000 | 4/3, 1.000000 | 4/3, 1.000000 |

- **The Transformer and the MLP.** Planning on the Transformer succeeds in 13–43 episodes per seed where planning on
  the MLP fails; the reverse happens at most twice.
- **CEM on MuJoCo is ahead** of the Transformer on every paired seed and count (n01 14–44, n10 at most 1).
- **The heuristic.** The Transformer is ahead of it with p below 0.05 on every seed but one (trained on 6, at 10 blocks,
  seed 3: 11/6, p 0.332306). The MLP is behind it on every seed at 6 and 10 blocks and level at 14 (p 0.250000–1.000000).
- **Not reported.** The Transformer trained on 10 has no paired tests against the references, and planning time is not
  measured. Final distances and each seed's 60 outcomes are in the
  [per-seed results](../benchmarks/multibody_contact/results.md#closed-loop-planning).

## Limits

| where | what the results show |
|---|---|
| cost per training step | 4.37–4.50 times the MLP's; mean runs of 572.80–754.93 s against 116.53–131.26 s (time to the target, not engineered) |
| time to the MLP's final error | the MLP gets there first on 12 of 15 seeds |
| `rigid_pile`, 8 objects | seeds 2 and 4 settled early at a poor solution and are above the MLP at 8, 16 and 32 frames |
| `rigid_pile`, more objects | zero-shot sd 28.677–42.237 mm at 32 frames; seed 4 above the MLP trained at 14, 20 and 32, seed 2 at 14 |
| `rigid_pile`, 8 frames | zero-shot about level with the MLP trained at each count (29.991 ± 3.462 against 31.070 ± 0.301 mm at 14) |
| planning | CEM on MuJoCo succeeds more often on every seed at 6, 10 and 14 blocks |
| the cutoff | lowers zero-shot error on dominoes only; on the pile and in pushing open loop it does not |

## How both models were trained

- **Same data and inputs.** Both see the same 96 training episodes, floor and wall proximity features, multi-step
  rollout loss (12 frames) and minibatches of 64. Only the MLP gets absolute horizontal positions.
- **Own settings.** Each model's settings come from its own validation grid, picked on seed 0 at the training count
  ([grid](../benchmarks/multibody_contact/README.md#settings-for-the-reported-runs)). Models trained at the larger counts
  use the same settings, with no re-tuning for either model. Means over seeds 1–4 are given beside those over 0–4.
- **One stopping rule.** Both train at a constant learning rate until their 16-frame validation error stops falling.
  From step 2,000 on, a run stops when the best of its last 5 validation errors (every 100 steps) is not 1 % below the
  best before them, at most 20,000 steps.

    A 1,000-step cosine anneal to 0.05 × the rate follows, and the checkpoint with the lowest validation error is kept.
    Every run stopped by this rule; none reached the cap.

- **Hardware.** One NVIDIA A100-SXM4-40GB per run; the reference controllers ran on CPU.

| scene | `MultiBodyRigidFormer`: width, learning rate | `MultiBodyMLP`: hidden layers, learning rate |
|---|---|---|
| `domino_cascade` | 96, `2e-3` | 768 × 3, `1e-3` |
| `rigid_pile` | 128, `1e-3` | 512 × 3, `1e-3` |
| `clutter_push_mpc` | 96, `4e-3` | 512 × 3, `1e-3` |

All three Transformer models use the 0.55 m cutoff. Every seed and every compared cell:
[per-seed results](../benchmarks/multibody_contact/results.md). Code and the commands for every run:
[`benchmarks/multibody_contact`](../benchmarks/multibody_contact/README.md#reproducing-the-published-numbers); model:
`ndm_gym/worldmodels/multibody_rf.py`; tests: `tests/test_multibody_rf.py`, `tests/test_multibody_contact_options.py`.
