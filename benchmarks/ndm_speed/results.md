# Neural dynamics models as simulators: HDMI's scenes, and the G1 against differentiable simulators

HDMI's scenes: one otherwise idle H100 80GB. Env-steps per second use 20 ms control steps: HDMI's four 5 ms physics
substeps in one
Isaac Lab 3 / Newton/MuJoCo-Warp call, without task terms. Values are medians of three repeats of 200 steps after 20
warm-up steps. Scenes start at the clip's first frame, without contacts between props. Scripts: `run_speed.sh`,
`run_speed_rf.sh` (throughput), `run_fits.sh`, `run_score_rf.sh` (accuracy).

The speed tables' numbers for HDMI's scenes and for two G1s are from an A100:
[both algorithms beside the simulator](#both-algorithms-beside-the-simulator).

## Physics, all 13 tasks (N = 4096)

| task | env-steps/s |
|---|---|
| carry_and_place_bread_box | 312,269 |
| carry_box_over_shoulder | 395,549 |
| move_foam | 383,658 |
| move_stool-climb | 290,208 |
| move_suitcase | 354,683 |
| open_door-feet | 443,236 |
| open_foldchair-sit | 438,576 |
| push_box | 332,151 |
| push_door-hand | 440,205 |
| roll_ball-hand | 379,027 |
| topple_wood_board_and_cross | 282,865 |
| traverse_door | 441,302 |
| truman | 358,328 |

## NDM against physics on three tasks

RF: a Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)) of
size RF-S, (a) as trained, (b) bf16 inference copy with Triton step kernels, (c) fused Triton blocks (the kernels'
earlier version; the current one computes the same up to float rounding and has not been measured here). MLP: bf16
inference copy (accuracy not scored). Both timed networks predict accelerations (SuperTrack's parameterization); the
increment models (SuperMimic's), fitted for the accuracy tables below, were not timed on this GPU. The simulator has one
contact point for a pair of convex shapes. M = million env-steps per second;
parentheses show the ratio to physics. Physics runs out of memory beyond N = 16384.

**move_suitcase**

| N | physics | RF (a) | RF (b) | RF (c) | MLP copy |
|---|---|---|---|---|---|
| 256 | 0.05 M | 0.38 M (7.3x) | 0.70 M (13.7x) | 0.90 M (17.5x) | 2.04 M (39.7x) |
| 1024 | 0.16 M | 0.85 M (5.3x) | 1.30 M (8.1x) | 1.69 M (10.5x) | 7.54 M (47.0x) |
| 4096 | 0.35 M | 1.23 M (3.5x) | 1.65 M (4.6x) | 2.30 M (6.5x) | 16.28 M (45.9x) |
| 16384 | 0.48 M | 1.43 M (3.0x) | 1.85 M (3.9x) | 2.63 M (5.5x) | 20.65 M (43.5x) |
| 65536 | - | 1.45 M | 1.90 M | 2.71 M | 21.15 M |

**open_door-feet**

| N | physics | RF (a) | RF (b) | RF (c) | MLP copy |
|---|---|---|---|---|---|
| 256 | 0.06 M | 0.39 M (5.9x) | 0.72 M (11.0x) | 0.90 M (13.9x) | 2.29 M (35.4x) |
| 1024 | 0.20 M | 0.86 M (4.2x) | 1.30 M (6.4x) | 1.69 M (8.3x) | 7.96 M (38.9x) |
| 4096 | 0.44 M | 1.23 M (2.8x) | 1.66 M (3.8x) | 2.31 M (5.2x) | 16.47 M (37.1x) |
| 16384 | 0.61 M | 1.44 M (2.4x) | 1.86 M (3.1x) | 2.64 M (4.3x) | 21.09 M (34.8x) |
| 65536 | - | 1.46 M | 1.90 M | 2.71 M | 20.96 M |

**truman**

| N | physics | RF (a) | RF (b) | RF (c) | MLP copy |
|---|---|---|---|---|---|
| 256 | 0.05 M | 0.38 M (7.3x) | 0.70 M (13.5x) | 0.88 M (17.0x) | 2.11 M (40.6x) |
| 1024 | 0.16 M | 0.84 M (5.2x) | 1.29 M (8.0x) | 1.68 M (10.4x) | 7.65 M (47.1x) |
| 4096 | 0.36 M | 1.23 M (3.4x) | 1.65 M (4.6x) | 2.30 M (6.4x) | 16.21 M (45.3x) |
| 16384 | 0.48 M | 1.43 M (3.0x) | 1.85 M (3.9x) | 2.63 M (5.5x) | 20.97 M (43.7x) |
| 65536 | - | 1.45 M | 1.90 M | 2.71 M | 21.14 M |

## Both algorithms beside the simulator

These are the speed tables' numbers for two G1s and for HDMI's scenes. One A100-SXM4-40GB (driver 565.57.01), 2026-12-26, 4,096
worlds. The simulator is Isaac Lab with MuJoCo Warp.

Million robot-steps per second; in parentheses, times the simulator:

| scene | simulator | SuperTrack, MLP | SuperMimic, MLP | SuperTrack, Transformer | SuperMimic, Transformer |
|---|---|---|---|---|---|
| two G1s | 0.308 | 22.95 (74.5x) | 22.12 (71.8x) | 5.09 (16.5x) | 5.08 (16.5x) |
| move_suitcase | 0.226 | 6.67 (29.5x) | 6.77 (30.0x) | 1.44 (6.4x) | 1.43 (6.4x) |
| open_door-feet | 0.286 | 6.97 (24.4x) | 6.96 (24.3x) | 1.44 (5.0x) | 1.44 (5.0x) |
| truman | 0.228 | 6.65 (29.1x) | 6.75 (29.6x) | 1.44 (6.3x) | 1.43 (6.3x) |
| HDMI's three scenes, median (least to most) | | 29.1x (24.4 to 29.5) | 29.6x (24.3 to 30.0) | 6.3x (5.0 to 6.4) | 6.3x (5.0 to 6.4) |

- **Why the speed tables' numbers changed.** They had 27.0 for two G1s and 45.3 for HDMI's scenes, both for SuperTrack's MLP only. For two
  G1s the network is now the smaller one that `two-g1-supertrack` trains, with 2.28 M parameters in place of 8.75 M. For HDMI's scenes the
  GPU is now an A100 in place of an H100, and the simulator has the contact setting of training.
- **How much each change does.** For two G1s, SuperTrack's step takes 0.36 ms. With the larger network it took 0.97 ms on
  [an A100 80GB](../g1_boxing/results.md#speed), where the simulator made 0.312 M steps per second. For HDMI's scenes, with one contact
  point on both cards, the H100 of the tables above runs the MLP 2.4 times as fast as this A100, but the simulator only 1.5 to 1.6 times.
  So the multiple is larger there. The contact setting of training raises the medians by 0.7 %.
- **Networks.** SuperTrack's predict accelerations, SuperMimic's increments; SuperMimic's MLP for two G1s is semi-implicit.
- **Sizes.** Two G1s: the MLPs of `two-g1-supertrack` and `two-g1-supermimic` (2.28 M and 2.31 M parameters) and the Transformers of
  `two-g1-supertrack-rf` and `two-g1-supermimic-rf` (0.67 M each). HDMI's scenes: MLPs of the size that `hoi-supertrack` and
  `hoi-supermimic` train (9.07 to 9.10 M and 9.15 to 9.18 M) and Transformers of size RF-S (0.89 M and 0.89 to 0.90 M). The weights are
  untrained: a step's time depends on the sizes only.
- **Paths,** the same for both algorithms: the MLP as a bf16 copy with the fused step, the Transformer as one Triton kernel. The parts of a
  step were not timed one by one, so the speed tables mark both rows as not yet optimized (†).
- **Timing.** Every number comes from the mean time of two passes, the second in the reverse order. In a pass each entry is a process of
  its own: 20 warm-up steps, another second of warm-up, then the median of three runs of 200 steps. Two passes differ by at most 0.5 %.
  The H100's runs had the 20 warm-up steps only.
- **Other programs** ran on other cores of the machine during 8 of the 30 runs for HDMI's scenes. The two passes of these entries differ
  by less than 0.1 %.
- **Contacts.** HDMI's simulator has several contact points for a pair of convex shapes, as in training. It was timed twice on the same card,
  within 20 minutes of the models. With one contact point, as in the H100's tables, the same model runs give:

| one contact point | simulator | SuperTrack, MLP | SuperMimic, MLP | SuperTrack, Transformer | SuperMimic, Transformer |
|---|---|---|---|---|---|
| move_suitcase | 0.229 | 29.1x | 29.5x | 6.3x | 6.2x |
| open_door-feet | 0.286 | 24.4x | 24.3x | 5.0x | 5.0x |
| truman | 0.230 | 28.9x | 29.4x | 6.3x | 6.2x |
| median (least to most) | | 28.9x (24.4 to 29.1) | 29.4x (24.3 to 29.5) | 6.3x (5.0 to 6.3) | 6.2x (5.0 to 6.2) |

The commands of one pass, a process for each number. [The two G1s' clip](../../docs/tasks/two_g1s.md#commands) and
[HDMI's clips](../../docs/tasks/hoi.md#commands) are converted first:

```bash
COUNT="--num_envs 4096 --warmup 20 --warm_seconds 1 --steps 200 --repeats 3"
MLP="--mode ndm --compile reduce-overhead --inference_copy bf16 --fused"
TRANSFORMER="--mode ndm --compile reduce-overhead --inference_copy amp --fused --rf_kernels whole"

# two G1s: the simulator, then the models that the named configurations train
PAIR="python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz $COUNT --out pair.csv"
$PAIR --mode physics
for name in two-g1-supertrack two-g1-supermimic; do
  $PAIR $MLP --wm_args="--config $name"
  $PAIR $TRANSFORMER --wm_args="--config $name-rf"
done

# HDMI's scenes: the simulator with the contact setting of training, with one contact point, then the models
for task in move_suitcase open_door-feet truman; do
  SCENE="python -m ndm_gym.wmbench.speed_hoi --task $task $COUNT --out hoi.csv"
  $SCENE --mode physics --sim_contact_manifold
  $SCENE --mode physics
  for kind in accel increment; do    # SuperTrack's accelerations, SuperMimic's increments
    $SCENE $MLP --kind $kind --backbone mlp --hidden 2048 2048 2048
    $SCENE $TRANSFORMER --kind $kind --backbone rigidformer \
      --rf_dim 128 --rf_layers 3 --rf_heads 4 --rf_registers 2
  done
done
```

The Transformer's commands need a GPU of compute capability 8.0 or later (bf16 tensor cores), for example an A100. On an H100 its single
kernel is refused; `--rf_kernels blocks` runs its blocks as kernels there.

<a name="accuracy-of-rigidformers-inference-paths"></a>

## Accuracy of the Transformer's inference paths

Keypoint error (mm) after k open-loop steps on held-out data, and each path's largest relative difference from the eager
bf16 model over all metrics (keypoints, joints, object, contact forces). "fp32 → bf16" is bf16's own difference.

| task | k | eager fp32 | eager bf16 | (a) compiled | (b) bf16 copy | (c) fused blocks | fp32 → bf16, largest | (a) largest | (b) largest | (c) largest |
|---|---|---|---|---|---|---|---|---|---|---|
| move_suitcase | 8 | 13.45 | 13.46 | 13.46 | 13.47 | 13.46 | 0.09% | 0.27% | 0.31% | 0.20% |
| move_suitcase | 32 | 66.77 | 66.56 | 66.54 | 66.25 | 66.58 | 0.53% | 0.20% | 0.92% | 0.06% |
| open_door-feet | 8 | 11.55 | 11.56 | 11.56 | 11.53 | 11.55 | 0.60% | 0.29% | 1.03% | 0.24% |
| open_door-feet | 32 | 63.58 | 63.80 | 63.83 | 63.73 | 63.75 | 0.52% | 0.26% | 1.50% | 0.31% |
| truman | 8 | 18.88 | 18.90 | 18.90 | 18.89 | 18.88 | 0.15% | 0.32% | 0.38% | 0.11% |
| truman | 32 | 92.49 | 92.48 | 92.50 | 92.70 | 92.34 | 0.49% | 0.18% | 0.55% | 0.34% |

Largest differences from eager bf16: 1.5% for path (b) on open_door-feet at 32 steps; 0.32% for compiled kernels alone
(path (a), the same network).

## Accuracy of the NDMs on the 13 tasks

Each NDM uses 20000 offline updates on 4096 environments x 400 steps (seed 0), scored on held-out data (seed 1).
The collection policy follows reference joints plus noise. One fit per model; differences of a few percent are within
fit-to-fit noise (about ±5% on LAFAN1's offline benchmark). topple_wood_board_and_cross's data exclude contacts between props.

Keypoint error (mm) after 8 / 32 open-loop steps:

| task | MLP accel | MLP increment | RF accel | RF increment |
|---|---|---|---|---|
| carry_and_place_bread_box | 13.1 / 68.3 | 14.0 / 68.0 | 11.8 / 61.7 | 12.0 / 63.6 |
| carry_box_over_shoulder | 11.4 / 55.7 | 12.6 / 59.6 | 10.7 / 59.0 | 10.6 / 54.3 |
| move_foam | 12.2 / 59.6 | 13.2 / 58.7 | 10.5 / 50.8 | 11.4 / 55.4 |
| move_stool-climb | 16.5 / 84.4 | 17.5 / 88.6 | 14.9 / 76.8 | 15.8 / 76.3 |
| move_suitcase | 14.9 / 70.0 | 15.5 / 64.3 | 13.5 / 66.6 | 14.3 / 67.3 |
| open_door-feet | 12.8 / 81.3 | 13.6 / 75.5 | 11.6 / 63.8 | 12.4 / 78.9 |
| open_foldchair-sit | 12.9 / 62.5 | 12.9 / 57.4 | 10.2 / 45.7 | 10.5 / 46.7 |
| push_box | 9.2 / 45.9 | 9.2 / 38.9 | 8.3 / 42.2 | 8.4 / 39.4 |
| push_door-hand | 11.1 / 66.6 | 12.0 / 55.7 | 9.8 / 51.7 | 10.1 / 58.4 |
| roll_ball-hand | 13.4 / 79.9 | 14.6 / 80.7 | 12.2 / 72.2 | 12.6 / 72.8 |
| topple_wood_board_and_cross | 20.3 / 118.7 | 21.4 / 117.4 | 18.5 / 96.1 | 19.0 / 103.3 |
| traverse_door | 12.7 / 63.0 | 13.5 / 66.5 | 11.0 / 56.4 | 11.4 / 61.0 |
| truman | 20.8 / 102.0 | 21.2 / 94.4 | 18.9 / 92.5 | 18.9 / 94.4 |

Object error after 32 steps: position (mm), or hinge angle (mrad) for doors and the folding chair:

| task | MLP accel | MLP increment | RF accel | RF increment |
|---|---|---|---|---|
| carry_and_place_bread_box | 39.8 | 37.3 | 30.1 | 28.1 |
| carry_box_over_shoulder | 43.5 | 42.7 | 35.9 | 36.3 |
| move_foam | 53.1 | 50.7 | 39.6 | 36.4 |
| move_stool-climb | 50.1 | 47.2 | 43.9 | 43.5 |
| move_suitcase | 46.7 | 44.3 | 41.5 | 40.5 |
| open_door-feet | 20.2 mrad | 17.2 mrad | 13.9 mrad | 13.9 mrad |
| open_foldchair-sit | 17.1 mrad | 15.6 mrad | 11.7 mrad | 11.5 mrad |
| push_box | 12.7 | 12.2 | 11.5 | 11.1 |
| push_door-hand | 28.8 mrad | 25.9 mrad | 17.4 mrad | 20.5 mrad |
| roll_ball-hand | 81.6 | 79.9 | 66.6 | 67.0 |
| topple_wood_board_and_cross | 91.2 | 78.5 | 74.9 | 71.2 |
| traverse_door | 31.0 mrad | 29.9 mrad | 15.1 mrad | 17.5 mrad |
| truman | 5.2 | 3.0 | 2.5 | 2.1 |

Transformer / MLP error ratios with the same parameterization (median over tasks):

| | keypoints, 8 steps | keypoints, 32 steps | object, 32 steps | hand-object force, 8 steps | feet force, 8 steps |
|---|---|---|---|---|---|
| accel | 0.90 (13 of 13) | 0.90 (12 of 13) | 0.76 (13 of 13) | 0.74 (13 of 13) | 0.90 (13 of 13) |
| increment | 0.86 (13 of 13) | 0.93 (8 of 13) | 0.81 (13 of 13) | 0.74 (13 of 13) | 0.90 (13 of 13) |

## Differentiable simulators and the G1 world models

One otherwise idle A100-SXM4-40GB (driver 565.57.01), 2026-11-12. The G1 with primitive colliders (the mjlab model
NablaEngine bundles); a control step is 20 ms of four 5 ms substeps with PD position targets; float32. The simulators start
from standing states with smooth random targets near the default pose. Forward: control steps per second over 200 steps
(four segments of 50, each from the standing states), the median of three repeats after a warm-up, compilation excluded.
Gradient: the forward and reverse-mode gradient of a 32-step rollout's loss with respect to its 32 target vectors, ms per
control step and peak GPU memory. The world model is SuperTrack's MLP from the LAFAN1 study, the seed-7 run of
its tuning rounds' configuration with the speed options, 3 h
(its last checkpoint): its step from the clip's frame-0 reference states, as trained (bf16, compiled) and on its fastest
inference
path, and the gradient through the model as trained, the call one CUDA graph. Scripts: [`diffsim/`](diffsim/README.md) for
the simulators, `ndm_gym.wmbench.speed_pair` for the world model (`--grad_horizon 32`: the gradient).

The speed tables' numbers beside NablaEngine are newer. They are from 2026-12-30, with today's networks and NablaEngine 1.1.0:
[NablaEngine beside the three world models](#nablaengine-beside-the-three-world-models-on-the-g1).

Forward, control steps per second (all worlds):

| | N = 1,024 | N = 4,096 | N = 16,384 |
|---|---|---|---|
| NablaEngine, as published (10 iterations) | 0.95 M | 1.16 M | 1.28 M |
| NablaEngine, tuned (5) | 0.98 M | 1.17 M | 1.29 M |
| MuJoCo Warp + PR 1535, as published (10, line search 20) | 0.16 M | 0.30 M | 0.38 M |
| MuJoCo Warp + PR 1535, tuned (5, 8) | 0.16 M | 0.31 M | 0.39 M |
| MJX, as published (every contact pair padded) | 0.016 M | 0.018 M | 0.019 M |
| MJX, tuned (capacities calibrated on MuJoCo C) | 0.046 M | 0.074 M | 0.079 M |
| MLP world model, as trained | 3.00 M | 5.74 M | 7.70 M |
| MLP, bf16 copy with the fused step | 3.40 M | 7.22 M | 9.18 M |

Gradient of a 32-step rollout's loss with respect to its 32 target vectors, ms per control step (peak GPU memory):

| | N = 1,024 | N = 4,096 | N = 16,384 |
|---|---|---|---|
| NablaEngine, as published | 1.64 (0.8 GiB) | 5.48 (3.1 GiB) | 20.06 (12.5 GiB) |
| NablaEngine, tuned | 2.02 (0.8 GiB) | 5.44 (3.1 GiB) | 19.92 (12.5 GiB) |
| MuJoCo Warp + PR 1535, as published | 25.32 (0.5 GiB) | 56.35 (2.0 GiB) | 184.59 (8.0 GiB) |
| MuJoCo Warp + PR 1535, tuned | 22.76 (0.5 GiB) | 50.84 (1.8 GiB) | 168.23 (7.3 GiB) |
| MJX, as published | out of memory | out of memory | out of memory |
| MJX, tuned, its solver as a fixed scan of 5 iterations | 113.45 (3.5 GiB) | 290.45 (13.1 GiB) | out of memory on the 40 GB card |
| MLP world model | 0.69 (1.0 GiB) | 1.59 (2.3 GiB) | 4.84 (7.3 GiB) |

Ratios at equal N (forward: the MLP's bf16 copy with the fused step; gradient: as trained), against each simulator's
faster setting:

| | N = 1,024 | N = 4,096 | N = 16,384 |
|---|---|---|---|
| MLP forward / NablaEngine | 3.5x | 6.2x | 7.1x |
| MLP forward / MuJoCo Warp | 20.9x | 23.2x | 23.4x |
| MLP gradient / NablaEngine | 2.37x | 3.42x | 4.11x |
| MLP gradient / MuJoCo Warp | 32.9x | 32.0x | 34.7x |
| MLP forward / MJX | 74x | 98x | 116x |
| MLP gradient / MJX | 164x | 183x | - |

- The two simulators simulate the same thing: the 32-step loss agrees to five digits at every N (3.34579 / 3.34578,
  3.33408 / 3.33408, 3.34197 / 3.34197). No world fell or overflowed a capacity. MuJoCo Warp reached its line-search cap in
  some substep in every world, in both settings. With 5 Newton iterations, 80-83% of MuJoCo Warp's worlds and 10% of
  NablaEngine's world-steps reached the iteration cap (with 10: none, and 0.001-0.002%).
- Tuning: NablaEngine's published setting already runs a control step as one compiled call, and 5 iterations change its
  times by 3% at most (its gradient at 1,024 worlds is 23% slower). MuJoCo Warp's tuned setting is 4% faster forward and
  10-11% faster in the gradient.
- The simulators are exact and the world models are not: on the LAFAN1 study's offline benchmark an MLP fitted offline
  (not the timed checkpoint) has a body-position error of 59.2 mm after 32 open-loop steps on the SuperTrack policy's
  held-out set
  ([ablations](../g1_lafan1_tracking/ablations.md)).
- NablaEngine's own timing kit on the same GPU (its scripts unmodified; `diffsim/run_paper_bench.sh`), 4,096 worlds, ms per control
  step: NablaEngine forward 3.17, forward with its tape plus the adjoint 4.90; MuJoCo Warp 3.17.0 forward 12.8; with pull
  request 1535 forward 13.7 and adjoint 39.3; MJX forward 372.8 (no reverse mode natively); Genesis 1.4.5 forward 27.6
  (performance mode); MuJoCo C on 16 CPU threads 74.1.
- MJX (mujoco-mjx 3.17.0, jax 0.12.0.1): stock MJX differentiates its solver only with one iteration
  ([issue #2259](https://github.com/google-deepmind/mujoco/issues/2259)); with one, the rollout's loss is not finite on this
  model (40.47, 103.45 and 381.41 ms per control step), so the gradient row replaces the solver's outer loop by a fixed scan
  of its 5 iterations, which gives its forward loss (3.34473 and 3.33268 at 1,024 and 4,096 worlds, against its forward
  3.34477 and 3.33267; NablaEngine and MuJoCo Warp read 3.34579 and 3.33408). Its as-published setting pads every contact pair and
  runs out of memory in reverse mode at every N; the tuned one sizes the capacities from MuJoCo C on 256 worlds.

## NablaEngine beside the three world models on the G1

These are the speed tables' numbers beside NablaEngine. One A100-SXM4-40GB (driver 565.57.01) with an Intel Xeon Platinum 8357B,
2026-12-30, 4,096 worlds, everything in one session. The G1, its scene and the simulator's work are those of the section above.

How many times faster than NablaEngine:

| | SuperTrack | SuperMimic | RWM |
|---|---|---|---|
| one step | 11.2 | 11.2 | 2.51 |
| gradient of a 32-step rollout | 9.09 | 9.11 | not applicable |

Every process, ms a control step of all worlds:

| | step | gradient |
|---|---|---|
| NablaEngine 1.1.0, its default engine | 3.319 / 3.320 | 5.360 / 5.363 |
| NablaEngine 1.1.0, its engine for one free tree | 3.526 / 3.526 | 5.411 / 5.411 |
| NablaEngine 0.2.0 | 3.520 / 3.520 | 5.404 / 5.403 |
| SuperTrack's model | 0.2962 / 0.2968 | 0.5898 / 0.5897 |
| SuperMimic's model | 0.2958 / 0.2958 | 0.5887 / 0.5882 |
| RWM's model | 1.336 / 1.271 / 1.347 / 1.329 | |
| RWM's model, horizontal position and heading moved too | 2.303 / 2.300 / 2.289 / 2.312 | |

- **The simulator** was timed in three forms: NablaEngine 1.1.0 (`9263880e`) with its default engine, the same version with its
  engine for one free tree of bodies (`DK_ENGINE=tree`), and 0.2.0 (`be48f148`). The first is the fastest in both rows, and the
  tables divide its time. Its solver takes at most 5 iterations, the value in the robot's model file.
- **SuperTrack's and SuperMimic's models** are the networks of `lafan1-supertrack-accurate` (2.28 M parameters) and
  `lafan1-supermimic-accurate` (2.31 M), with new weights. The step runs on the path engineered for speed: a bf16 copy with
  fused kernels, compiled. The gradient is that of training: 32 steps and the backward pass in bf16, compiled and replayed as
  one CUDA graph.
- **RWM's model** is its authors' code, [leggedrobotics/rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm) at `5d968889`,
  unmodified, with new weights: float32, nothing compiled by us. Its state holds height and tilt, but no horizontal position or
  heading. With these moved too, its step is 1.44 times faster than NablaEngine's. Its authors call this step without gradients,
  so the second row has no number.
- **Timing.** A process compiles, warms up, goes on for another second and then times three repeats; their median is its number.
  A repeat is 200 steps, or for the gradient 5 rollouts of the simulator and 20 of a model. Each entry ran in two processes, the
  second in the opposite order. RWM's program times one repeat, so it ran in four. The two processes of an entry differ by at
  most 0.2 %, RWM's four by 6.0 %. The multiples are of the unrounded means.
- **Speed, not motion.** The world models learn the G1 from another simulator. Those timed here have new weights.
- **Why SuperTrack's numbers changed.** The tables had 6.2 and 3.42. Those belong to a network of 8.75 M parameters (0.567 ms a
  step, 1.591 ms for the gradient) and to NablaEngine 0.2.0.
- **Another session.** Beside Steel, with trained weights and recorded start states, SuperTrack's model took 0.2755 ms a step
  and SuperMimic's 0.2913 ms. Here they took 7.6 % and 1.6 % more. The cause was not measured. The two models' times here are
  0.2 % apart, less than such a change, so the rows give no order between them.

**NablaEngine's own timing.** Its authors publish a program that times it (`scripts/paper_bench/ours.py`). It ran in the same
session, unmodified. It begins every step from 4,096 stored states of the same G1 under random setpoints and pushes, and it
takes the gradient of a single step. NablaEngine takes less time there than in the rows above. ms a control step:

| NablaEngine | the rows above, at most 5 iterations | the same, at most 10 | its authors' program, at most 10 |
|---|---|---|---|
| step: 1.1.0, its default engine | 3.319 | 3.334 | 2.943 |
| step: 1.1.0, its engine for one free tree | 3.526 | 3.560 | 3.176 |
| step: 0.2.0 | 3.520 | 3.554 | 3.173 |
| gradient: 1.1.0, its default engine | 5.361 | 5.374 | 4.827 |
| gradient: 1.1.0, its engine for one free tree | 5.411 | 5.453 | 4.872 |
| gradient: 0.2.0 | 5.404 | 5.447 | 4.870 |

Times faster than NablaEngine's fastest form in its authors' program:

| | SuperTrack | SuperMimic | RWM |
|---|---|---|---|
| one step | 9.92 | 9.95 | 2.23 |
| gradient | 8.19 | 8.20 | not applicable |

The program times two variants of the gradient. The numbers here are of the one that the rows use (`interface`). In its authors'
main one (`exact`) the fastest form took 4.836 ms.

The commands of one pass, a process for each number. The simulator runs in [its own environment](diffsim/README.md), the models
in this library's; [the clip](../../docs/tasks/two_g1s.md#commands), which gives the start states, is converted first:

```bash
# NablaEngine; DK_ENGINE=tree before a command picks its engine for one free tree
NABLA="python benchmarks/ndm_speed/diffsim/bench_nablaengine.py --tuned --nworld 4096 --warm_seconds 1 --csv nabla.csv"
$NABLA --measure forward
$NABLA --measure grad --grad_calls 5

# SuperTrack's and SuperMimic's models: the step, then the gradient
MODEL="python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz --single --mode ndm --num_envs 4096 --warm_seconds 1 --out models.csv"
for name in lafan1-supertrack-accurate lafan1-supermimic-accurate; do
  $MODEL --wm_args="--config $name" --inference_copy bf16 --fused --steps 200
  $MODEL --wm_args="--config $name" --grad_horizon 32 --combo_kernels --warmup 5 --steps 20
done
```

New weights end in a layer of zeros, so the last command computes a gradient that is zero. For the times above that layer was
drawn. RWM's command stands in [docs/speed.md](../../docs/speed.md#rwms-step).

## RWM's world model beside Steel on the G1

One A100-SXM4-40GB (driver 565.57.01) with an Intel Xeon Platinum 8357B, 2026-12-28. A step takes every robot from its state and
action to the next state. Times are ms a step, the median of three processes of 200 steps each, with 4,096 robots unless a row says
otherwise. Every row replays the same recorded LAFAN1 windows: six segments of 32 steps and one of 8, the restarts between them not
timed. Before the first segment a process runs 20 steps and then steps for another second.

- **RWM** runs its authors' code,
  [leggedrobotics/rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm/tree/5d9688892099b10b30a2860e2179d5b74f867a8a) at commit
  `5d9688892` of 7 December 2026, unmodified: in float32 with PyTorch's defaults, nothing compiled or fused by us. The tag `rwm-v2.0` has
  moved to a newer commit since. [How to time it](../../docs/speed.md#rwms-step).
- **The other rows** are those of [the study with Steel](../steel/results.md), timed again beside it with the same command lines.
  "Recorded" is that study's time, on another machine with the same GPU model.

| | three processes | median | recorded | difference |
|---|---|---|---|---|
| Steel, fastest passing setting | 4.689 / 4.688 / 4.714 | 4.689 | 4.681 | +0.2 % |
| SuperTrack's model, fastest path | 0.2755 / 0.2755 / 0.2760 | 0.2755 | 0.2768 | -0.5 % |
| SuperMimic's model, fastest path | 0.2909 / 0.2913 / 0.2920 | 0.2913 | 0.2914 | 0.0 % |
| SuperTrack's model, as trained | 0.3057 / 0.3053 / 0.3064 | 0.3057 | 0.3076 | -0.6 % |
| SuperMimic's model, as trained | 0.3384 / 0.3386 / 0.3385 | 0.3385 | 0.3418 | -1.0 % |
| SuperTrack's model, as trained, 1,024 robots | 0.16955 / 0.16725 / 0.16703 | 0.16725 | 0.19896 | -15.9 % |
| SuperMimic's model, as trained, 1,024 robots | 0.18657 / 0.17843 / 0.17842 | 0.17843 | 0.20218 | -11.7 % |

| RWM's world model | three processes | median | times faster than Steel | PyTorch operations a step |
|---|---|---|---|---|
| the authors' step (the speed tables' number) | 1.2904 / 1.2732 / 1.2766 | 1.2766 | 3.67 | 94 |
| the robot's pose moved too | 2.3215 / 2.3114 / 2.3597 | 2.3215 | 2.02 | 214 |

- **Against Steel**, from this run alone: SuperTrack's model is 17.0 times faster, SuperMimic's 16.1 and RWM's 3.67. On the
  other machine the first two were 16.9 and 16.1.
- **Two rows for RWM.** The authors' state is seen from the robot: 68 numbers with the height and the tilt, but without the horizontal
  position and the heading. In the second row the predicted velocities move the robot's pose. It gives the horizontal position and the
  heading, and the height in place of the predicted one. Both rows start each segment with empty memory and an empty action history.
- **RWM's operations** include views. This library's are one of the 94, which takes the step's setpoint, and 121 of the 214.
- **Implementations, not methods.** The fastest paths of SuperTrack's and SuperMimic's models run the network in bf16, the input features
  and the integration fused into one kernel each, and the whole step as one CUDA graph.
- **At 1,024 robots** the time fell by 15.9 % for SuperTrack's model and by 11.7 % for SuperMimic's, against the record. At
  4,096 robots every time is within 1 % of the record.
- **RWM's network:** two GRU layers of 256 and heads of 128, five ensemble members, 1.25 M parameters. The range of the three processes,
  divided by the median, is 1.35 % for the authors' step and 2.08 % for the second row.

## RWM's world model on four more tasks

One A100-SXM4-40GB (driver 565.57.01) with an Intel Xeon Platinum 8357B, 2026-12-28. A step takes every world from its state and
action to the next state, with 16,384 worlds on the Adroit door and 4,096 on the other tasks. Times are ms a step.

- **RWM** runs the code of the section above at the sizes of our fits to these tasks, with random weights, start states and actions:
  three processes of 200 steps each. [What a step is](../../docs/speed.md#rwm-on-four-more-tasks).
- **The simulator** (MuJoCo Warp) and the other two models ran beside it in the tasks' own programs: the median of five runs in one
  process. In parentheses are the times recorded for [the door](../adroit_door/results_a100.md#the-world-model-as-the-simulator),
  [Transport](../robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator),
  [the stick insect](../mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator) and
  [the quadrotor](../quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator), on another machine with the same GPU
  model.

| | Adroit door | Transport | stick insect | racing quadrotor |
|---|---|---|---|---|
| simulator, timed beside SuperTrack's model | 41.31 (41.34) | 263.7 (269.5) | 12.17 (12.18) | 1.259 (1.256) |
| simulator, timed beside SuperMimic's model | 38.83 (38.82) | 263.2 (280.3) | 12.17 (12.18) | 1.256 (1.253) |
| SuperTrack's model | 0.5948 (0.5932) | 0.3583 (0.3522) | 0.2705 (0.2649) | 0.05502 (0.05513) |
| SuperMimic's model | 0.6049 (0.6037) | 0.3736 (0.3703) | 0.2685 (0.2645) | 0.05511 (0.05558) |
| RWM, the authors' step | 3.044 / 3.044 / 3.034 | 1.169 / 1.174 / 1.167 | 1.102 / 1.100 / 1.096 | 0.9630 / 0.9668 / 0.9620 |
| RWM, places or pose moved too | 3.107 / 3.105 / 3.110 | 1.321 / 1.306 / 1.325 | 1.887 / 1.885 / 1.898 | 1.868 / 1.886 / 1.877 |

- **RWM's numbers in the speed tables** divide the mean of the two recorded simulator times by the median of the authors' step: 13.2,
  235, 11.1 and 1.30. With the simulator's times of this run they are 13.2, 225, 11.1 and 1.31.
- **SuperTrack's and SuperMimic's numbers** there are the recorded ones. The times of this run are from 6.1 % below to 2.1 % above the
  recorded times.
- **Transport's models** here are from training seed 10, the recorded ones from seed 0: networks of the same sizes. **The quadrotor's**
  are from training seed 0; the recorded times are means over seeds 0 to 2.

## RWM's world model on two G1s, HDMI's scenes and the Transfer Cube

One A100-SXM4-40GB (driver 565.57.01) with an Intel Xeon Platinum 8357B, 2026-12-30. A step takes all 4,096 worlds from their
states and actions to the next states. Times are ms a step.

- **RWM** runs the code of the sections above at the sizes of these tasks, with random weights, start states and actions: three
  processes of 200 steps each. [What a step is](../../docs/speed.md#rwm-on-two-g1s-hdmis-scenes-and-the-transfer-cube).
- **The simulator and the other two models** ran beside it in the tasks' own programs, each in two processes; on the Transfer Cube
  the simulator and one of the models in one process, once for each model. In parentheses are the times recorded
  [above](#both-algorithms-beside-the-simulator) and for [the Transfer
  Cube](../aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator).

| | two G1s | `move_suitcase` | `open_door-feet` | `truman` |
|---|---|---|---|---|
| simulator | 26.57 / 26.57 (26.59) | 18.14 / 18.14 (18.16) | 14.27 / 14.27 (14.32) | 17.91 / 17.95 (17.95) |
| SuperTrack's model | 0.3576 / 0.3572 (0.3569) | 0.6154 / 0.6150 (0.6145) | 0.6258 / 0.6259 (0.5877) | 0.6151 / 0.6146 (0.6163) |
| SuperMimic's model | 0.3714 / 0.3714 (0.3703) | 0.6041 / 0.6049 (0.6054) | 0.5859 / 0.5862 (0.5884) | 0.6061 / 0.6052 (0.6066) |
| RWM, the authors' step | 1.253 / 1.246 / 1.247 | 1.094 / 1.092 / 1.094 | 1.082 / 1.077 / 1.080 | 1.084 / 1.094 / 1.082 |
| RWM, pose moved too | 2.306 / 2.278 / 2.251 | 2.284 / 2.242 / 2.284 | 1.875 / 1.877 / 1.870 | 2.288 / 2.296 / 2.266 |

| Transfer Cube | |
|---|---|
| simulator, timed beside SuperTrack's model | 27.27 (27.23) |
| simulator, timed beside SuperMimic's model | 29.14 (28.95) |
| SuperTrack's model | 0.2177 (0.2157) |
| SuperMimic's model | 0.2223 (0.2149) |
| RWM, the authors' step | 0.9680 / 0.9739 / 0.9530 |
| RWM, the cube's place moved too | 1.035 / 1.048 / 1.043 |

- **RWM's numbers in the speed tables** divide the recorded simulator time, for the Transfer Cube the mean of the two, by the
  median of the authors' step: 21.3 for two G1s, 16.6 for HDMI's scenes (the median of the three) and 29.0 for the Transfer Cube.
  With the simulator's times of this run they are 21.3, 16.5 and 29.1.
- **SuperTrack's and SuperMimic's numbers** there are the recorded ones. SuperTrack's model on `open_door-feet` took 6.5 % more
  time than recorded: with this run's times it is 22.8 times faster than the simulator, with the recorded ones 24.4. The cause was
  not looked for. The other times of this run are from 0.4 % below to 3.5 % above the recorded times.
- **Two G1s:** a step of RWM's model takes 4,096 pairs, one network reading both robots; a step of the other two models takes
  8,192 single robots.
