# Multi-body contact dynamics and closed-loop planning

A world model predicts how dominoes fall, how a pile settles and how a pusher moves a block through clutter in MuJoCo.
The planner uses the model to choose actions and executes them in MuJoCo. Ordered inputs keep the same object slots.
Permuted inputs shuffle the slots once per episode.

| goal | configuration | result |
|---|---|---|
| `domino_cascade` (N=8): most accurate at 2,000 updates | `MultiBodyRigidFormer` (`dim=96`, ordered; `dim=128`, permuted) | 32-frame open-loop position RMSE (32f) **37.1 ± 1.6 mm** ordered, **37.7 ± 5.4 mm** permuted (MLP: 80.1 and 99.1 mm); 3 seeds, 1× A100 40GB |
| `rigid_pile` (N=8): most accurate at 2,000 updates | `MultiBodyRigidFormer` (`dim=128`, ordered and permuted) | 32f **60.2 ± 31.5 mm** ordered†, **41.4 ± 1.6 mm** permuted (MLP: 77.0 and 81.8 mm); 3 seeds, 1× A100 40GB |
| `clutter_push_mpc` (N=6): most accurate at 2,000 updates | `MultiBodyRigidFormer` (`dim=96`, ordered and permuted) | 32f **55.9 ± 1.5 mm** ordered / **56.0 ± 5.1 mm** permuted; CEM MPC **31.7%** / **21.7%** success (MLP: 116.8 / 117.3 mm, 1.7% / 1.7%); 3 seeds, 1× A100 40GB |
| `clutter_push_mpc` (N=10, in-distribution): most accurate at 2,000 updates | `MultiBodyRigidFormer` (`dim=96`, ordered and permuted) | 32f **50.7 ± 1.4 mm** ordered / **52.1 ± 1.4 mm** permuted; CEM MPC **46.7%** / **40.0%** success (MLP: 99.9 / 105.5 mm, 1.7% / 0.0%); 3 seeds, 1× A100 40GB |

RigidFormer has lower mean position error after 32 frames in all six comparisons at the smaller object counts.
It takes 3.1–4.2 times as long per training update as the MLP.

## Models and evaluation

| scene | description | trained N | larger N | closed-loop planning |
|---|---|---|---|---|
| `domino_cascade` | Curved chain of toppling dominoes | 8 | 14 | — |
| `rigid_pile` | Heterogeneous pile of boxes, cylinders, and spheres in an arena | 8 | 14 | — |
| `clutter_push_mpc` | Force-limited pusher pushing a target block to a goal among movable blocks | 6 + pusher | 10 + pusher | 20-episode CEM MPC per seed |

The [RigidFormer](https://arxiv.org/abs/2605.09196) model shares weights across object tokens. Reordering the objects
reorders the predictions. The model represents relative displacements and can take more tokens at evaluation.
The flat MLP concatenates states into a fixed input and needs a new fit when the object count changes.

Both models use the same episodes, floor and wall proximity features, rollout loss (12 frames), minibatches of 64
and 2,000 training updates. Only the MLP receives absolute horizontal coordinates. Each model has its own grid of
12 configurations for each scene and slot order. Each model uses the setting with the lowest 16-frame validation
error for seed 0. The [settings and commands](../benchmarks/multibody_contact/README.md#settings-for-the-reported-runs)
give the widths and learning rates.
We report all three training seeds (0–2) and the two outside selection (1–2). Checkpoints are selected on validation
error. The results measure a fixed training budget. Some runs were still improving.

The reported fits and evaluations used one A100-SXM4-40GB. The two reference controllers ran on CPU.
Training time (time to the target, not engineered) includes validation. The twelve three-seed means per model
range from 218 to 274 ms/update for RigidFormer (436–548 s) and 57 to 77 ms/update for the MLP (115–154 s).
Individual runs span 208–277 and 47–80 ms/update, respectively. Other workloads shared the host.

*† On the ordered pile, all runs completed 2,000 updates. Seed 0's best validation checkpoint was at update 300.
Its test error was 96.566 mm at 8 objects and 124.973 mm on transfer from 8 to 14 objects.
At 8 objects the two other seeds reached 42.782 and 41.111 mm.*

### Open-loop rollout error (32-frame and 16-frame RMSE, mm)

Each row reports all three seeds (`s0 / s1 / s2`), `mean ± sample std` across all 3 seeds (`s0–s2`), and across the 2 seeds
outside configuration selection (`s1–s2`), on 24 held-out test episodes.

| scene (N) | slot order | architecture | params | 32f s0 / s1 / s2 (mm) | 32f (s0–s2, mm) | 32f (s1–s2, mm) | 16f (s0–s2, mm) |
|---|---|---|---:|---|---:|---:|---:|
| `domino_cascade` (N=8) | permuted ⚑ | RigidFormer | 631,565 | 32.418 / 37.392 / 43.288 | **37.70 ± 5.44** | **40.34 ± 4.17** | **23.44 ± 2.82** |
| `domino_cascade` (N=8) | permuted ⚑ | MLP | 1,395,528 | 98.489 / 98.806 / 100.069 | 99.12 ± 0.84 | 99.44 ± 0.89 | 56.29 ± 0.31 |
| `domino_cascade` (N=8) | ordered ⚑ | RigidFormer | 359,293 | 35.280 / 38.055 / 38.028 | **37.12 ± 1.59** | **38.04 ± 0.02** | **22.77 ± 0.96** |
| `domino_cascade` (N=8) | ordered ⚑ | MLP | 1,395,528 | 78.260 / 78.431 / 83.725 | 80.14 ± 3.11 | 81.08 ± 3.74 | 38.54 ± 1.66 |
| `rigid_pile` (N=8) | permuted ⚑ | RigidFormer | 632,461 | 40.629 / 43.216 / 40.263 | **41.37 ± 1.61** | **41.74 ± 2.09** | **23.11 ± 1.01** |
| `rigid_pile` (N=8) | permuted ⚑ | MLP | 1,438,536 | 75.512 / 79.823 / 89.962 | 81.77 ± 7.42 | 84.89 ± 7.17 | 39.00 ± 2.55 |
| `rigid_pile` (N=8) | ordered | RigidFormer | 632,461 | 96.566† / 42.782 / 41.111 | **60.15 ± 31.55**† | **41.95 ± 1.18** | **28.95 ± 9.71** |
| `rigid_pile` (N=8) | ordered | MLP | 696,904 | 77.323 / 78.556 / 75.114 | 77.00 ± 1.74 | 76.84 ± 2.43 | 37.35 ± 0.86 |
| `clutter_push_mpc` (N=6) | permuted ⚑ | RigidFormer | 359,965 | 50.111 / 58.145 / 59.612 | **55.96 ± 5.11** | **58.88 ± 1.04** | **25.85 ± 2.64** |
| `clutter_push_mpc` (N=6) | permuted ⚑ | MLP | 939,583 | 118.261 / 116.524 / 117.045 | 117.28 ± 0.89 | 116.78 ± 0.37 | 53.65 ± 0.41 |
| `clutter_push_mpc` (N=6) | ordered ⚑ | RigidFormer | 359,965 | 54.550 / 55.516 / 57.513 | **55.86 ± 1.51** | **56.51 ± 1.41** | **25.00 ± 0.80** |
| `clutter_push_mpc` (N=6) | ordered ⚑ | MLP | 675,903 | 115.561 / 113.552 / 121.214 | 116.78 ± 3.97 | 117.38 ± 5.42 | 55.20 ± 0.83 |

*⚑ In this group, at least one run's best validation checkpoint came at step 1,900 or later, after a gain of more than 1%
over the last 500 of 2,000 steps.*

### Transfer to larger scenes

A RigidFormer trained at N=8 (or N=6) is evaluated directly at N=14 (or N=10) without retraining, beside both
RigidFormer and MLP trained directly on the larger scenes (24 held-out episodes).

| scene (larger N) | slot order | regime / model | 32f s0 / s1 / s2 (mm) | 32f (s0–s2, mm) | 32f (s1–s2, mm) |
|---|---|---|---|---:|---:|
| `domino_cascade` (N=14) | permuted ⚑ | RigidFormer zero-shot | 29.946 / 40.791 / 42.665 | **37.80 ± 6.87** | **41.73 ± 1.33** |
| `domino_cascade` (N=14) | permuted ⚑ | RigidFormer in-dist | 31.143 / 183.740‡ / 35.178 | 83.35 ± 86.96‡ | 109.46 ± 105.05 |
| `domino_cascade` (N=14) | permuted ⚑ | MLP in-dist | 123.642 / 122.552 / 122.234 | 122.81 ± 0.74 | 122.39 ± 0.22 |
| `domino_cascade` (N=14) | ordered ⚑ | RigidFormer zero-shot | 32.432 / 40.107 / 38.786 | 37.11 ± 4.10 | 39.45 ± 0.93 |
| `domino_cascade` (N=14) | ordered ⚑ | RigidFormer in-dist | 35.564 / 35.535 / 38.788 | **36.63 ± 1.87** | **37.16 ± 2.30** |
| `domino_cascade` (N=14) | ordered ⚑ | MLP in-dist | 95.500 / 94.446 / 90.956 | 93.63 ± 2.38 | 92.70 ± 2.47 |
| `rigid_pile` (N=14) | permuted ⚑ | RigidFormer zero-shot | 69.898 / 72.830 / 70.041 | 70.92 ± 1.65 | 71.44 ± 1.97 |
| `rigid_pile` (N=14) | permuted | RigidFormer in-dist | 66.433 / 68.562 / 67.664 | **67.55 ± 1.07** | **68.11 ± 0.63** |
| `rigid_pile` (N=14) | permuted | MLP in-dist | 111.049 / 110.512 / 112.383 | 111.31 ± 0.96 | 111.45 ± 1.32 |
| `rigid_pile` (N=14) | ordered | RigidFormer zero-shot | 124.973† / 71.184 / 70.088 | 88.75 ± 31.38† | 70.64 ± 0.77 |
| `rigid_pile` (N=14) | ordered ⚑ | RigidFormer in-dist | 66.505 / 68.420 / 67.604 | **67.51 ± 0.96** | **68.01 ± 0.58** |
| `rigid_pile` (N=14) | ordered ⚑ | MLP in-dist | 109.613 / 115.643 / 121.861 | 115.71 ± 6.12 | 118.75 ± 4.40 |
| `clutter_push_mpc` (N=10) | permuted ⚑ | RigidFormer zero-shot | 55.997 / 60.657 / 60.246 | 58.97 ± 2.58 | 60.45 ± 0.29 |
| `clutter_push_mpc` (N=10) | permuted ⚑ | RigidFormer in-dist | 50.881 / 51.914 / 53.569 | **52.12 ± 1.36** | **52.74 ± 1.17** |
| `clutter_push_mpc` (N=10) | permuted ⚑ | MLP in-dist | 105.490 / 105.824 / 105.285 | 105.53 ± 0.27 | 105.55 ± 0.38 |
| `clutter_push_mpc` (N=10) | ordered ⚑ | RigidFormer zero-shot | 55.971 / 57.855 / 58.174 | 57.33 ± 1.19 | 58.01 ± 0.23 |
| `clutter_push_mpc` (N=10) | ordered ⚑ | RigidFormer in-dist | 52.158 / 49.337 / 50.572 | **50.69 ± 1.41** | **49.95 ± 0.87** |
| `clutter_push_mpc` (N=10) | ordered ⚑ | MLP in-dist | 99.433 / 98.352 / 102.001 | 99.93 ± 1.87 | 100.18 ± 2.58 |

*The ⚑ refers to the corresponding training runs, including the smaller training size for zero-shot rows. ‡ On the 14 permuted dominoes, the best validation checkpoint for
RigidFormer trained directly on 14 dominoes with seed 1 was at update 100
(`183.740 mm`); seeds `s0` and `s2` reached `31.143` and `35.178 mm`.*

On `clutter_push_mpc`, RigidFormer trained at N=6 transfers zero-shot to N=10 with 32f RMSE `57.33 ± 1.19 mm`
(ordered) and `58.97 ± 2.58 mm` (permuted). Its closed-loop CEM MPC success is `26.7%` in both slot orders (`26.7 ± 5.8%`
permuted, `26.7 ± 17.6%` ordered), beside the heuristic's `25.0%`. Paired McNemar tests on the same 20 episodes give
`p = 0.25–1.0` across the two orders and three seeds. The MLP trained at N=10 reaches `0.0–1.7%`.

### Closed-loop CEM MPC (`clutter_push_mpc`, 20 episodes per seed)

As in the transfer table, ⚑ marks a group with late validation gains during training.
The cross-entropy method (CEM) optimizes four control knots over a 16-step horizon, using 64 candidates and
three iterations. The controller replans at each of 65 steps.
Success requires the target block to finish within 80 mm of the goal in the horizontal plane.
Success rates are shown per seed with individual 95% Wilson intervals (intervals are not pooled across seeds because all
seeds evaluate the same 20 episodes). Reference controllers on the same 20 episodes: scripted `heuristic` reaches `3/20`
(`15.0%`, mean final distance `372.3 mm`) at N=6 and `5/20` (`25.0%`, mean final distance `281.5 mm`) at N=10;
CEM with MuJoCo dynamics (`true_sim`) reaches `18/20` (`90.0%`, mean final distance `104.9 mm`) at N=6 and `19/20`
(`95.0%`, mean final distance `87.7 mm`) at N=10.

| scene size | slot order | model | s0 (95% Wilson) | s1 (95% Wilson) | s2 (95% Wilson) | success, mean ± std (s0–s2) | final distance, mean ± std over 3 seeds (mm) |
|---|---|---|---|---|---|---:|---:|
| N=6 | permuted ⚑ | RigidFormer | 6/20 `[0.1455, 0.5190]` | 3/20 `[0.0524, 0.3604]` | 4/20 `[0.0807, 0.4160]` | **21.7 ± 7.6%** | **222.7 ± 35.5** |
| N=6 | permuted ⚑ | MLP | 1/20 `[0.0089, 0.2361]` | 0/20 `[0.0000, 0.1611]` | 0/20 `[0.0000, 0.1611]` | 1.7 ± 2.9% | 424.4 ± 8.6 |
| N=6 | ordered ⚑ | RigidFormer | 9/20 `[0.2582, 0.6579]` | 8/20 `[0.2188, 0.6134]` | 2/20 `[0.0279, 0.3010]` | **31.7 ± 18.9%** | **207.8 ± 39.3** |
| N=6 | ordered ⚑ | MLP | 0/20 `[0.0000, 0.1611]` | 1/20 `[0.0089, 0.2361]` | 0/20 `[0.0000, 0.1611]` | 1.7 ± 2.9% | 414.3 ± 25.6 |
| N=10 (zero-shot) | permuted ⚑ | RigidFormer | 4/20 `[0.0807, 0.4160]` | 6/20 `[0.1455, 0.5190]` | 6/20 `[0.1455, 0.5190]` | 26.7 ± 5.8% | 223.9 ± 37.8 |
| N=10 (in-dist) | permuted ⚑ | RigidFormer | 12/20 `[0.3866, 0.7812]` | 8/20 `[0.2188, 0.6134]` | 4/20 `[0.0807, 0.4160]` | **40.0 ± 20.0%** | **181.4 ± 38.5** |
| N=10 (in-dist) | permuted ⚑ | MLP | 0/20 `[0.0000, 0.1611]` | 0/20 `[0.0000, 0.1611]` | 0/20 `[0.0000, 0.1611]` | 0.0 ± 0.0% | 367.6 ± 4.3 |
| N=10 (zero-shot) | ordered ⚑ | RigidFormer | 9/20 `[0.2582, 0.6579]` | 5/20 `[0.1119, 0.4687]` | 2/20 `[0.0279, 0.3010]` | 26.7 ± 17.6% | 233.6 ± 66.1 |
| N=10 (in-dist) | ordered ⚑ | RigidFormer | 9/20 `[0.2582, 0.6579]` | 9/20 `[0.2582, 0.6579]` | 10/20 `[0.2993, 0.7007]` | **46.7 ± 2.9%** | **175.8 ± 20.9** |
| N=10 (in-dist) | ordered ⚑ | MLP | 0/20 `[0.0000, 0.1611]` | 0/20 `[0.0000, 0.1611]` | 1/20 `[0.0089, 0.2361]` | 1.7 ± 2.9% | 361.7 ± 19.9 |

## What slot order changes

- On dominoes, fixing the slot order brings MLP error from 99.12 to 80.14 mm. RigidFormer's corresponding errors
  are 37.70 and 37.12 mm.
- On the pile, RigidFormer's mean is 41.37 mm with shuffled slots and 60.15 mm with fixed slots. For seeds 1–2
  the means are 41.74 mm with shuffled slots and 41.95 mm with fixed slots.
- With ordered slots at the three smaller sizes, MLP error is 1.28–2.16 times RigidFormer's. In the pushing task,
  the ordered MLP succeeds on 0 or 1 of 20 episodes per seed at both sizes.

All RigidFormer runs use the full model with a contact cutoff of 0.55 m selected on validation.
No component ablation separates the contributions of the cutoff, the input features or the architecture.

Code and commands: [`benchmarks/multibody_contact`](../benchmarks/multibody_contact/README.md); model:
`ndm_gym/worldmodels/multibody_rf.py`; tests: `tests/test_multibody_rf.py`.
