# Humanoid motion tracking on MuJoCo-Warp (H1): results

Contributed by [Jionghao Wang](https://github.com/shanemankiw) ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).

SuperTrack and SuperMimic, with the library's MLP world model of generalized coordinates, make a Unitree H1 track LAFAN1
clips retargeted to it ([the task](../../docs/tasks/humanoid.md), [the rules](README.md)).

| goal | configuration (`train_humanoid`) | result |
|---|---|---|
| one policy on 34 LAFAN1 clips, 16,000 iterations | `--config h1-supertrack` | return 0.540 ± 0.474 (by seed 0, 1, 2: -0.008, 0.818, 0.809), success 0.601 ± 0.521 (0.000, 0.924, 0.880), MPJPE about the pelvis 62.9 ± 72.8 mm (147.0, 21.4, 20.5 mm); 29.2 min of training (seeds 0-2, H200) |
| | `--config h1-supermimic` | return 0.863 ± 0.006 (0.859, 0.860, 0.870), success 0.853 ± 0.024 (0.841, 0.838, 0.881), MPJPE about the pelvis 28.0 ± 0.2 mm (28.2, 28.2, 27.8 mm); 22.7 min of training (seeds 0-2, H200) |

**In short:** on the 34 clips SuperTrack / SuperMimic reach a return of 0.540 ± 0.474 / 0.863 ± 0.006 and complete
60 % / 85 % of the rollouts of whole clips (2.2 to 4.6 minutes each; by seed 0 / 92 / 88 % and 84 / 84 / 88 %) after
29.2 / 22.7 min of training on an H200; SuperTrack's seed 0 completes no rollout.

## Setup

- **Reference:** the H1 retargets of LAFAN1 in the
  [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (`h1/`), 40 clips
  at 30 fps, played at 50 Hz. The selected configurations train on 34 of them: all but the six `fallAndGetUp` clips
  (131 minutes of motion; the clips are 2.2 to 4.6 minutes long). The data are downloaded by `tools/download_h1.sh` and
  are not in this repository.
- **Training:** `ndm_gym.train_humanoid`, 4,096 worlds, 16,000 iterations with the learning rate's decay over them, a
  checkpoint every 500 iterations (`--keep_ckpts`), each run a job with one H200 of its own. The budget is the same for
  both algorithms; the plateau check below and "Checkpoints" give the return over the run.
- **Evaluation:** `ndm_gym.evaluate_humanoid` on the last checkpoint: 64 rollouts per clip of the whole clip from
  perturbed starts (evaluation seed 0), without exploration noise and without resets. A rollout succeeds if it never
  terminates: the termination is the library G1's (the pelvis 0.25 m off the reference's height, or tilted by 0.8 from
  it). The library's G1 benchmark plays each clip once from its unperturbed first frame; the success rate here is over
  perturbed starts. The return counts nothing after a termination; errors are means over the frames before one. Clips
  with a failed rollout: the clips in which any of the 64 rollouts terminates. Pushes: the same rollouts with a
  horizontal velocity of 1 or 2 m/s added to the pelvis every 2 s in a random direction (no pushes in training).
- **Plateau check:** the return of the 4-rollout evaluation of the checkpoints at 14,000 and 16,000 iterations; a change
  below 0.01 counts as a plateau (two 4-rollout evaluations of one checkpoint differ by up to 0.006).
- **Training time:** the wall time of 16,000 iterations on the 34 clips (seeds 0-2 of each configuration), each run on
  its own H200 (a job with one GPU; the node's other GPUs and its CPUs serve other jobs); contributed runs, not re-verified
  on an A100. The clock starts at the first
  training iteration, after the simulator's setup and the warm-up collection. Not engineered: this path has no
  per-phase time table.
- Mean ± sample SD over three training seeds (0, 1, 2).

Configurations (`ndm_gym/configs.py`):

- **Both:** the Go2 task's selected options with the episodes of the library's G1 training (`--max_episode_steps 500
  --bin_starts --fail_reset 0.3`), the position targets' offsets bounded at 4 times the action scale in place of 1
  (`--action_bound 4`) and position targets outside the joints' ranges accepted (`--target_range free`), as the library
  G1's policy, which is unbounded; 16,000 iterations (`--iterations 16000 --lr_decay_iters 16000`). One shared option
  differs in its effect: the start sampling ranks its bins by returns discounted with the trainer's `--gamma` (as the
  library's G1 training), 0.99 with SuperTrack and 0.97 with SuperMimic.
- **SuperTrack** (`--config h1-supertrack`): the Go2's SuperTrack options; its tuning started from `--horizon 32`
  (the library G1's SuperTrack's imagined window; the Go2's is 16) and `--pi_batch 2048` (the Go2's is 4096) and
  selected five changes: `--horizon 48`, `--lr 8e-4` (from 4e-4), `--st_fail_w 1` (2), `--st_imag_noise 0.4` (0.2)
  and `--action_noise 0.2` (0.1).
- **SuperMimic** (`--config h1-supermimic`): the Go2's SuperMimic options with the one change its tuning round
  selected: `--gamma 0.97` (0.95).
- **Reference's targets, open loop:** the same rollouts with the reference's joint positions as the position targets
  and no policy.

```bash
benchmarks/h1_lafan1_tracking/run.sh selected <seed> logs/h1/h1-supertrack --config h1-supertrack   # the 34 clips
benchmarks/h1_lafan1_tracking/run.sh train <seed> logs/h1/h1-supermimic --config h1-supermimic      # subjects 1 to 4
benchmarks/h1_lafan1_tracking/run.sh all 0 logs/h1/h1-supermimic --config h1-supermimic             # all 40 clips
python -m ndm_gym.train_humanoid --config h1-supertrack --seed <seed> --log_dir logs/h1/time/h1-supertrack/seed_<seed>   # the training time
python benchmarks/h1_lafan1_tracking/summarize.py SuperTrack=logs/h1/h1-supertrack SuperMimic=logs/h1/h1-supermimic \
    --each selected --kinds selected --tipped selected --heldout --curve selected \
    --time SuperTrack=logs/h1/time/h1-supertrack SuperMimic=logs/h1/time/h1-supermimic
```

## 34 clips

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 34.0 | 177 mm | 90.2 mm | 195 mm | 3.36° | |
| SuperTrack | 0, 1, 2 | 0.540 ± 0.474 | 0.601 ± 0.521 | 15.7 ± 15.9 | 130 ± 45 mm | 62.9 ± 72.8 mm | 105 ± 15 mm | 8.68 ± 11.20° | 0.430 ± 0.375 / 0.070 ± 0.074 |
| SuperMimic | 0, 1, 2 | 0.863 ± 0.006 | 0.853 ± 0.024 | 8.3 ± 2.1 | 205 ± 15 mm | 28.0 ± 0.2 mm | 198 ± 15 mm | 3.82 ± 0.04° | 0.463 ± 0.092 / 0.050 ± 0.024 |

Every seed:

|  | seed | return | success | clips with a failed rollout | clips with no successful rollout |
|---|---|---|---|---|---|
| SuperTrack | 0 | -0.008 | 0.000 | 34 | all 34 |
| SuperTrack | 1 | 0.818 | 0.924 | 6 | `jumps1_subject2`, `walk3_subject4` |
| SuperTrack | 2 | 0.809 | 0.880 | 7 | `dance2_subject4`, `jumps1_subject2`, `walk3_subject4` |
| SuperMimic | 0 | 0.859 | 0.841 | 9 | `dance1_subject1`, `dance2_subject4`, `jumps1_subject2`, `walk3_subject1`, `walk3_subject4` |
| SuperMimic | 1 | 0.860 | 0.838 | 10 | `dance1_subject1`, `dance2_subject4`, `fight1_subject3`, `jumps1_subject2`, `walk3_subject4` |
| SuperMimic | 2 | 0.870 | 0.881 | 6 | `dance1_subject1`, `dance2_subject4`, `jumps1_subject2`, `walk3_subject4` |

|  | seed | MPJPE (pelvis) | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|
| SuperTrack | 0 | 147.0 mm | 21.62° | 0.000 / 0.000 |
| SuperTrack | 1 | 21.4 mm | 2.24° | 0.690 / 0.147 |
| SuperTrack | 2 | 20.5 mm | 2.19° | 0.599 / 0.062 |
| SuperMimic | 0 | 28.2 mm | 3.84° | 0.494 / 0.065 |
| SuperMimic | 1 | 28.2 mm | 3.84° | 0.359 / 0.023 |
| SuperMimic | 2 | 27.8 mm | 3.78° | 0.534 / 0.062 |

SuperTrack's seed 0: in its training the simulated reward turns negative near iteration 1,600 and the episodes shorten
to about 14 steps, and they stay so to the end (`train_log.csv`); the return of its kept checkpoints is at most 0.092
(iteration 2,000). Its errors are over the few frames before the termination.

Training time (each run on its own H200):

|  | seeds | training | iterations/s |
|---|---|---|---|
| SuperTrack | 0, 1, 2 | 29.2 ± 0.4 min | 9.11 ± 0.10 |
| SuperMimic | 0, 1, 2 | 22.7 ± 0.8 min | 11.73 ± 0.43 |

By the kind of motion:

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.514 ± 0.455 | 0.791 ± 0.001 | 0.624 ± 0.544 | 0.749 ± 0.001 |
| `fight` | 3 | 0.531 ± 0.466 | 0.870 ± 0.032 | 0.661 ± 0.573 | 0.889 ± 0.192 |
| `fightAndSports` | 2 | 0.532 ± 0.467 | 0.859 ± 0.003 | 0.659 ± 0.571 | 0.969 ± 0.021 |
| `jumps` | 3 | 0.526 ± 0.462 | 0.861 ± 0.017 | 0.444 ± 0.385 | 0.667 ± 0.000 |
| `run` | 4 | 0.524 ± 0.460 | 0.877 ± 0.001 | 0.667 ± 0.577 | 1.000 ± 0.000 |
| `sprint` | 2 | 0.517 ± 0.453 | 0.838 ± 0.008 | 0.667 ± 0.577 | 1.000 ± 0.000 |
| `walk` | 12 | 0.573 ± 0.503 | 0.910 ± 0.011 | 0.568 ± 0.493 | 0.867 ± 0.058 |

### Checkpoints

Every second kept checkpoint (every 1,000 iterations), 4 rollouts per clip, mean and sample SD over the three seeds:

| iteration | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|
| 1000 | 0.263 ± 0.266 | 0.376 ± 0.030 | 0.328 ± 0.285 | 0.235 ± 0.038 |
| 2000 | 0.434 ± 0.296 | 0.735 ± 0.026 | 0.527 ± 0.161 | 0.689 ± 0.011 |
| 3000 | 0.432 ± 0.387 | 0.798 ± 0.006 | 0.431 ± 0.381 | 0.733 ± 0.011 |
| 4000 | 0.355 ± 0.357 | 0.819 ± 0.002 | 0.297 ± 0.351 | 0.748 ± 0.011 |
| 5000 | 0.434 ± 0.378 | 0.816 ± 0.011 | 0.436 ± 0.378 | 0.733 ± 0.028 |
| 6000 | 0.463 ± 0.403 | 0.823 ± 0.016 | 0.463 ± 0.404 | 0.752 ± 0.017 |
| 7000 | 0.490 ± 0.427 | 0.845 ± 0.003 | 0.525 ± 0.454 | 0.819 ± 0.019 |
| 8000 | 0.510 ± 0.446 | 0.845 ± 0.015 | 0.561 ± 0.486 | 0.824 ± 0.034 |
| 9000 | 0.513 ± 0.448 | 0.853 ± 0.006 | 0.564 ± 0.488 | 0.833 ± 0.019 |
| 10000 | 0.505 ± 0.444 | 0.844 ± 0.001 | 0.542 ± 0.472 | 0.814 ± 0.011 |
| 11000 | 0.431 ± 0.409 | 0.851 ± 0.006 | 0.449 ± 0.441 | 0.816 ± 0.022 |
| 12000 | 0.503 ± 0.445 | 0.854 ± 0.010 | 0.564 ± 0.490 | 0.846 ± 0.019 |
| 13000 | 0.535 ± 0.471 | 0.861 ± 0.002 | 0.600 ± 0.520 | 0.860 ± 0.013 |
| 14000 | 0.539 ± 0.474 | 0.861 ± 0.005 | 0.610 ± 0.529 | 0.853 ± 0.025 |
| 15000 | 0.537 ± 0.472 | 0.862 ± 0.003 | 0.603 ± 0.522 | 0.850 ± 0.011 |
| 16000 | 0.541 ± 0.475 | 0.860 ± 0.009 | 0.605 ± 0.525 | 0.853 ± 0.019 |

The plateau check, every run (return at 16,000 iterations minus at 14,000, 4 rollouts per clip):

| clips | seed | SuperTrack | SuperMimic |
|---|---|---|---|
| 34 | 0 | +0.000 | -0.004 |
| 34 | 1 | +0.002 | -0.003 |
| 34 | 2 | +0.003 | +0.003 |
| subjects 1 to 4's 28 | 0 | +0.004 | +0.002 |
| subjects 1 to 4's 28 | 1 | +0.004 | -0.003 |
| subjects 1 to 4's 28 | 2 | +0.002 | +0.010 (0.0098) |
| all 40 | 0 | -0.002 | -0.009 |

## Clips not seen in training

LAFAN1's split: one policy trains on the clips of subjects 1 to 4 (28 of the 34) and is evaluated on subject 5's
(`dance2_subject5`, `fight1_subject5`, `jumps1_subject5`, `run1_subject5`, `walk1_subject5`, `walk3_subject5`), 64
rollouts per clip. Beside it, the same six clips by the policies that trained on all 34.

|  | clips | trained on | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|---|
| subject 5's | 6 | subjects 1 to 4 (not these clips) | 0.745 ± 0.010 | 0.644 ± 0.070 | 0.948 ± 0.009 | 0.562 ± 0.123 |
| subject 5's | 6 | all five subjects | 0.549 ± 0.482 | 0.899 ± 0.001 | 0.667 ± 0.577 | 1.000 ± 0.000 |
| subjects 1 to 4's | 28 | subjects 1 to 4 | 0.824 ± 0.006 | 0.854 ± 0.005 | 0.894 ± 0.001 | 0.820 ± 0.025 |

The policies on subjects 1 to 4's 28 clips, every seed (64 rollouts per clip):

|  | seed | return | success | clips with a failed rollout | MPJPE (pelvis) | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|
| SuperTrack | 0, 1, 2 | 0.818, 0.821, 0.831 | 0.895, 0.895, 0.893 | 4, 5, 3 | 21.5 ± 1.2 mm | 2.26 ± 0.05° | 0.605 ± 0.029 / 0.077 ± 0.047 |
| SuperMimic | 0, 1, 2 | 0.850, 0.852, 0.859 | 0.800, 0.812, 0.848 | 8, 9, 7 | 28.6 ± 0.3 mm | 3.86 ± 0.08° | 0.487 ± 0.039 / 0.089 ± 0.023 |

## All 40 clips

Seed 0, the selected configurations with `--clips '*'`, 64 rollouts per clip.

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 40.0 | 177 mm | 90.6 mm | 195 mm | 3.36° | |
| SuperTrack | 0 | 0.739 | 0.786 | 12.0 | 111 mm | 21.8 mm | 104 mm | 2.26° | 0.508 / 0.058 |
| SuperMimic | 0 | 0.765 | 0.743 | 15.0 | 576 mm | 31.9 mm | 569 mm | 4.15° | 0.411 / 0.082 |

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.744 | 0.767 | 0.871 | 0.732 |
| `fallAndGetUp` | 6 | 0.326 | 0.385 | 0.167 | 0.276 |
| `fight` | 3 | 0.808 | 0.826 | 1.000 | 0.708 |
| `fightAndSports` | 2 | 0.808 | 0.646 | 0.992 | 0.742 |
| `jumps` | 3 | 0.812 | 0.839 | 0.667 | 0.667 |
| `run` | 4 | 0.793 | 0.855 | 1.000 | 1.000 |
| `sprint` | 2 | 0.772 | 0.826 | 1.000 | 1.000 |
| `walk` | 12 | 0.871 | 0.900 | 0.875 | 0.882 |

SuperTrack / SuperMimic complete 17 % / 28 % of the rollouts of the six `fallAndGetUp` clips (`fallAndGetUp3_subject1`:
100 % / 100 %, `fallAndGetUp1_subject5`: 0 % / 66 %, the other four clips: 0 % / 0 %). On the other 34 clips these
policies reach a return of 0.812 / 0.832 and a success of 0.896 / 0.825; seed 0 trained on the 34 clips reaches
-0.008 / 0.859 and 0.000 / 0.841.

The six `fallAndGetUp` clips are left out of the selected configurations by name: with the starting configurations
(seed 0, all 40 clips, "Beside the starting point") no rollout of them completes, for either algorithm. Other humanoid
tracking work removes motions its robot cannot perform: H2O (He et al., 2024) trains a privileged policy on its motions
and removes those it fails; GMT (Chen et al., 2025) filters motions by the root's roll, pitch and height (crawling,
fallen states), then by a first policy's failures.

## The clips that fail

A split of the 34 clips by their reference, which changes neither the clips nor any other number: in 7 of them the
reference's pelvis tips past the horizontal in some frame (the z component of its z axis below 0: cartwheels, rolls,
lying on the floor), as it does in all six `fallAndGetUp` clips and in no other clip.

| clips |  | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| 7 | the pelvis tips past the horizontal: `dance1_subject1`, `dance2_subject4`, `fight1_subject3`, `jumps1_subject2`, `walk2_subject3`, `walk3_subject1`, `walk3_subject4` | 0.504 ± 0.445 | 0.733 ± 0.027 | 0.420 ± 0.372 | 0.315 ± 0.100 |
| 27 | the others | 0.549 ± 0.482 | 0.897 ± 0.001 | 0.649 ± 0.562 | 0.993 ± 0.007 |

## Findings

SuperTrack / SuperMimic, the selected configurations, 16,000 iterations, seeds 0-2 (mean ± sample SD), each run on its
own H200.

- **Tracking, 34 clips:** return 0.540 ± 0.474 / 0.863 ± 0.006, success 0.601 ± 0.521 / 0.853 ± 0.024, with 15.7 ±
  15.9 / 8.3 ± 2.1 clips of 34 in which a rollout fails. By seed the return is -0.008, 0.818, 0.809 / 0.859, 0.860,
  0.870 and the success 0.000, 0.924, 0.880 / 0.841, 0.838, 0.881. Before a termination the tracked bodies are within
  62.9 / 28.0 mm of the reference's about the pelvis (by seed 147.0, 21.4, 20.5 / 28.2, 28.2, 27.8 mm) and the joints
  within 8.68 / 3.82°; the pelvis is 105 / 198 mm from the reference's. The reference's own joint positions as the
  targets, open loop, complete no rollout.
- **SuperTrack's seed 0** on the 34 clips: its training reward turns negative near iteration 1,600 and stays so, and at
  the end it completes no rollout. The other runs of the selected configurations (seeds 0-2 on the 34 clips and on
  subjects 1 to 4's, seed 0 on all 40) end at a return of 0.739 to 0.831 (SuperTrack's six) and 0.765 to 0.870
  (SuperMimic's seven).
- **Where the rollouts end:** in the 7 clips whose reference tips past the horizontal the success is 0.420 ± 0.372 /
  0.315 ± 0.100; in the other 27 clips it is 0.649 ± 0.562 / 0.993 ± 0.007.
- **Subjects 1 to 4, and subject 5 held out:** on the 28 training clips the return is 0.824 ± 0.006 / 0.854 ± 0.005 and
  the success 0.894 ± 0.001 / 0.820 ± 0.025; on subject 5's six clips, not seen in training, the return is 0.745 ± 0.010
  / 0.644 ± 0.070 and the success 0.948 ± 0.009 / 0.562 ± 0.123.
- **All 40 clips, seed 0:** return 0.739 / 0.765, success 0.786 / 0.743; on the six `fallAndGetUp` clips the success
  is 0.167 / 0.276.
- **Pushes,** none in training: on the 34 clips at 1 m/s every 2 s the success is 0.430 ± 0.375 / 0.463 ± 0.092, at
  2 m/s 0.070 ± 0.074 / 0.050 ± 0.024; on subjects 1 to 4's clips 0.605 ± 0.029 / 0.487 ± 0.039 and 0.077 ± 0.047 /
  0.089 ± 0.023.
- **Training time:** the 16,000 iterations take 29.2 ± 0.4 / 22.7 ± 0.8 min on an H200 (9.11 /
  11.73 iterations/s; the imagined window is 48 / 16 steps), not engineered. At 8,000 iterations the return is 0.510 ± 0.446 / 0.845 ± 0.015.
- **The budget:** between 14,000 and 16,000 iterations every run's return changes by less than 0.01 (at most 0.0098),
  the plateau check.
- **Tuning:** each algorithm's round of eleven runs on seed 0 (8,000 iterations, an RTX 6000 Ada) selected five changes
  for SuperTrack and one for SuperMimic ("Beside the starting point").

## Beside the starting point

All runs of this section: an RTX 6000 Ada, seed 0 and the last checkpoint with 4 rollouts per clip unless stated;
SuperTrack / SuperMimic.

**From the Go2's options to the selected ones** (all 40 clips):

| configuration | iterations | return | success |
|---|---|---|---|
| the Go2's selected options (SuperTrack with `--horizon 32 --pi_batch 2048`): actions bounded at 1, episodes to the clip's end from uniform starts, the termination also at 1 m from the reference; 256 rollouts per clip | 10,000 | 0.199 / 0.178 | 0.074 / 0.067 |
| the library G1's episodes and termination, `--action_bound 4` | 8,000 | 0.623 / 0.651 | 0.631 / 0.625 |
| the same with `--target_range free` | 8,000 | 0.615 / 0.652 | 0.606 / 0.619 |
| the same, trained and evaluated on the 34 clips | 8,000 | 0.712 / 0.780 | 0.721 / 0.757 |
| the selected configurations (each with its round's changes, below), 34 clips | 8,000 | 0.804 / 0.820 | 0.831 / 0.757 |
| the same, seeds 0-2, 64 rollouts per clip | 8,000 | 0.786 ± 0.011 / 0.827 ± 0.008 | 0.820 ± 0.037 / 0.771 ± 0.016 |
| the same, 64 rollouts per clip | 16,000 | 0.830 / 0.854 | 0.909 / 0.818 |

- The options of the second row are the library G1 training's (`ndm_gym/train.py`); with the bound of 1 an offset's
  corrective torque is at most a quarter of the motor's effort.
- `--target_range free` changes the H1's numbers by less than the difference between two seeds; it is selected because
  the library G1's servos accept such targets.
- In every run on all 40 clips of this section (both tables) no rollout of a `fallAndGetUp` clip completes, for either
  algorithm. The policies of the third row, evaluated on the 34 other clips: 0.714 / 0.756 (success 0.71 / 0.73), against 0.712 / 0.780 trained on the 34 only.

**Changes of the robot's model and of the episodes, none selected** (all 40 clips, 8,000 iterations; against the second
row above, 0.623 / 0.651 and 0.631 / 0.625, or the third where stated):

| change | return | success |
|---|---|---|
| `--foot menagerie`: MuJoCo Menagerie's foot capsules | 0.632 / 0.619 | 0.637 / 0.481 |
| `--fail_reset 0`: no starts before failures | 0.633 / 0.646 | 0.619 / 0.619 |
| `--kd_scale 3`: three times the servos' damping | 0.604 / 0.637 | 0.600 / 0.625 |
| `--kd_scale 8` | 0.535 / 0.449 | 0.588 / 0.306 |
| `--target_range effort` | 0.632 / 0.660 | 0.644 / 0.631 |
| `--gains tracking` (with `--target_range free`): the gains of HumanoidVerse and ProtoMotions | 0.610 / 0.646 | 0.619 / 0.606 |
| `--ref_ground clip` (with `--target_range free`), scored against the retarget's own heights | 0.632 / 0.661 | 0.631 / 0.625 |
| `--ref_ground stance` (with `--target_range free`), scored against the retarget's own heights | 0.606 / 0.671 | 0.588 / 0.650 |
| `--ankle_effort_scale 2`: twice the ankle motors' 40 N m, for diagnosis, not the robot's | 0.644 / 0.655 | 0.637 / 0.619 |
| `--ankle_effort_scale 2 --target_range effort`, for diagnosis | 0.655 / 0.661 | 0.637 / 0.550 |

**Each algorithm's own options: one round of eleven runs each** (34 clips, 8,000 iterations, 4 rollouts per clip). The
rule, fixed before each round: a change is adopted if it raises the return by at least 0.02 over the starting
configuration's (the fourth row above) and does not lower the success by more than 0.02; with several such changes,
one run of all of them, adopted if its return is at least the best single change's.

| SuperTrack: one change | return | success | adopted |
|---|---|---|---|
| the starting configuration (`--horizon 32 --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --action_noise 0.1 --pi_batch 2048`) | 0.712 | 0.721 | |
| `--horizon 16` | 0.280 | 0.176 | |
| `--horizon 48` | 0.750 | 0.765 | yes |
| `--st_fail_w 1` | 0.745 | 0.735 | yes |
| `--st_fail_w 5` | 0.692 | 0.684 | |
| `--st_imag_noise 0.1` | 0.717 | 0.743 | |
| `--st_imag_noise 0.4` | 0.736 | 0.750 | yes |
| `--action_noise 0.05` | 0.727 | 0.750 | |
| `--action_noise 0.2` | 0.735 | 0.750 | yes |
| `--lr 2e-4` | 0.672 | 0.676 | |
| `--lr 8e-4` | 0.761 | 0.779 | yes |
| `--pi_batch 4096` | 0.729 | 0.743 | |
| the five adopted changes together | 0.804 | 0.831 | selected |

| SuperMimic: one change | return | success | adopted |
|---|---|---|---|
| the starting configuration (`--horizon 16 --gamma 0.95 --bptt_decay 0.95 --action_noise 0.3 --lr 4e-4 --pi_batch 4096`) | 0.780 | 0.757 | |
| `--horizon 8` | 0.737 | 0.699 | |
| `--horizon 24` | 0.778 | 0.757 | |
| `--gamma 0.97` | 0.820 | 0.757 | yes, selected |
| `--gamma 0.99` | 0.777 | 0.779 | |
| `--bptt_decay 0.9` | 0.728 | 0.706 | |
| `--bptt_decay 1.0` | 0.831 | 0.735 | no: the success is lower by 0.022 |
| `--action_noise 0.15` | 0.721 | 0.603 | |
| `--action_noise 0.5` | 0.775 | 0.765 | |
| `--lr 2e-4` | 0.712 | 0.640 | |
| `--lr 8e-4` | 0.779 | 0.713 | |
| `--pi_batch 2048` | 0.780 | 0.765 | |

- SuperTrack's starting configuration on seeds 0-2 (64 rollouts per clip): return 0.721 ± 0.002 (0.723, 0.720, 0.719),
  success 0.722 ± 0.002 (0.724, 0.723, 0.720), 17.7 ± 1.2 clips with a failed rollout, MPJPE about the pelvis 24.2 ±
  0.5 mm. SuperMimic's starting configuration ran on seed 0 only.
- Two runs of one configuration and seed differ by up to 0.005 in the return and 0.04 in the success at 4 rollouts per
  clip (SuperTrack's starting configuration: 0.712 and 0.717, 0.721 and 0.684); the changes adopted with a return
  between 0.735 and 0.750 are within a few such differences of the rule's bound.

## Notes

- **Repeatability:** the simulator on the GPU is not bit-reproducible. Two evaluations of one checkpoint with the same
  evaluation seed differ by up to 0.004 in the return and 0.011 in the success (an RTX 6000 Ada, SuperMimic's seven
  8,000-iteration runs, 64 rollouts per clip, evaluated twice); the 4-rollout and the 64-rollout evaluation of a last
  checkpoint differ by up to 0.006 and 0.010 (the six runs of "34 clips").
- **GPUs:** the runs above "Beside the starting point" ran each as a job with one H200 of its own. The runs of "Beside
  the starting point" used an RTX 6000 Ada; some of them shared it with other jobs for
  part of their training, which changes how long they took and not what they computed, and no time is reported from
  them.
- **Not measured:** the times on an A100; a time to a target (no target was fixed before the runs); more than three
  seeds; a budget beyond 16,000 iterations; domain randomization, observation noise and anything on a robot.
- **The 34 clips** are chosen by name. The split by the reference's pelvis ("The clips that fail") changes no number of
  the other sections.
- **Seed 0** is the tuning rounds' seed and one of the three reported seeds; the rounds used 4 rollouts per clip.
- **The 1 m/s and 2 m/s pushes** are in the same directions for both algorithms and all seeds (push seed 0).
