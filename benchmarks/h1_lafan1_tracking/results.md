# Humanoid motion tracking on MuJoCo-Warp (H1): results

Contributed by [Jionghao Wang](https://github.com/shanemankiw) ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).

SuperTrack and SuperMimic, with the library's MLP world model of generalized coordinates, make a Unitree H1 track LAFAN1
clips retargeted to it ([the task](../../docs/tasks/humanoid.md), [the rules](README.md)).

| goal | configuration (`train_humanoid`) | result |
|---|---|---|
| one policy on 34 LAFAN1 clips, 16,000 iterations | `--config h1-supertrack` | return 0.831 ± 0.001 (by seed 3, 4, 5: 0.831, 0.831, 0.832), success 0.943 ± 0.010 (0.949, 0.932, 0.949), MPJPE about the pelvis 15.8 ± 0.1 mm (15.9, 15.8, 15.8 mm); 32.8 min of training (seeds 3-5, H200) |
| | `--config h1-supermimic` | return 0.905 ± 0.011 (0.908, 0.893, 0.915), success 0.949 ± 0.012 (0.943, 0.940, 0.962), MPJPE about the pelvis 27.8 ± 0.3 mm (28.2, 27.8, 27.5 mm); 36.8 min of training (seeds 3-5, H200) |

**In short:** on the 34 clips SuperTrack / SuperMimic reach a return of 0.831 ± 0.001 / 0.905 ± 0.011 and complete
94 % / 95 % of the rollouts of whole clips (2.2 to 4.6 minutes each) after 32.8 / 36.8 min of training on an H200. Before
a termination the tracked bodies are within 15.8 / 27.8 mm of the reference's about the pelvis, and the pelvis within
132 / 57 mm of the reference's.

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
- **Training time:** the wall time of 16,000 iterations on the 34 clips (seeds 3-5 of each configuration), each run on
  its own H200 (a job with one GPU; the node's other GPUs and its CPUs serve other jobs); contributed runs, not
  re-verified on an A100. The clock starts at the first training iteration, after the simulator's setup and the warm-up
  collection. Not engineered: this path has no per-phase time table.
- Mean ± sample SD over three training seeds (3, 4, 5). Seeds 0, 1 and 2 are the tuning's ("Tuning").

Configurations (`ndm_gym/configs.py`):

- **Both:** the Go2 task's selected options with the episodes of the library's G1 training (`--max_episode_steps 500
  --bin_starts --fail_reset 0.3`), the position targets' offsets bounded at 4 times the action scale in place of 1
  (`--action_bound 4`) and position targets outside the joints' ranges accepted (`--target_range free`), as the library
  G1's policy, which is unbounded; 16,000 iterations (`--iterations 16000 --lr_decay_iters 16000`). Every option the
  two share has one value for both: the imagined window and the rollout's length, `--horizon 32` (the library G1's on
  LAFAN1 for both algorithms; the Go2's is 16); `--pi_batch 4096`; `--lr 4e-4`; HOI's optimizer options (Muon), which
  the tuning round of each algorithm selected over Adam; and the start sampling's discount, `--start_gamma 0.99` (the
  library G1's), its own option apart from SuperMimic's `--gamma`.
- **SuperTrack** (`--config h1-supertrack`): the Go2's values of its own options (`--st_fail_w 2 --st_imag_noise 0.2`,
  the default `--action_noise 0.1`); its tuning round selected no change of them.
- **SuperMimic** (`--config h1-supermimic`): the Go2's values of its own options (`--action_noise 0.3`) with the two
  changes its tuning round selected: `--gamma 0.99` and `--bptt_decay 1.0` (the Go2's: 0.95 and 0.95).
- **Reference's targets, open loop:** the same rollouts with the reference's joint positions as the position targets
  and no policy.

```bash
benchmarks/h1_lafan1_tracking/run.sh selected <seed> logs/h1/h1-supertrack --config h1-supertrack   # the 34 clips
benchmarks/h1_lafan1_tracking/run.sh train <seed> logs/h1/h1-supermimic --config h1-supermimic      # subjects 1 to 4
benchmarks/h1_lafan1_tracking/run.sh all 3 logs/h1/h1-supermimic --config h1-supermimic             # all 40 clips
python benchmarks/h1_lafan1_tracking/summarize.py SuperTrack=logs/h1/h1-supertrack SuperMimic=logs/h1/h1-supermimic \
    --each selected --kinds selected --tipped selected --heldout --curve selected --plateau selected train all \
    --motion selected --time SuperTrack=logs/h1/h1-supertrack/selected SuperMimic=logs/h1/h1-supermimic/selected
```

## 34 clips

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 34.0 | 177 mm | 90.2 mm | 195 mm | 3.36° | |
| SuperTrack | 3, 4, 5 | 0.831 ± 0.001 | 0.943 ± 0.010 | 5.3 ± 1.2 | 137 ± 3 mm | 15.8 ± 0.1 mm | 132 ± 3 mm | 1.83 ± 0.00° | 0.538 ± 0.010 / 0.057 ± 0.007 |
| SuperMimic | 3, 4, 5 | 0.905 ± 0.011 | 0.949 ± 0.012 | 2.3 ± 0.6 | 66 ± 3 mm | 27.8 ± 0.3 mm | 57 ± 3 mm | 4.51 ± 0.11° | 0.639 ± 0.013 / 0.046 ± 0.014 |

Every seed:

|  | seed | return | success | clips with a failed rollout | clips with no successful rollout |
|---|---|---|---|---|---|
| SuperTrack | 3 | 0.831 | 0.949 | 4 | `walk3_subject4` |
| SuperTrack | 4 | 0.831 | 0.932 | 6 | `jumps1_subject2`, `walk3_subject4` |
| SuperTrack | 5 | 0.832 | 0.949 | 6 | `walk3_subject4` |
| SuperMimic | 3 | 0.908 | 0.943 | 2 | `walk3_subject4` |
| SuperMimic | 4 | 0.893 | 0.940 | 3 | `dance2_subject4`, `jumps1_subject2` |
| SuperMimic | 5 | 0.915 | 0.962 | 2 | `jumps1_subject2` |

|  | seed | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|
| SuperTrack | 3 | 136 mm | 15.9 mm | 131 mm | 1.83° | 0.539 / 0.058 |
| SuperTrack | 4 | 141 mm | 15.8 mm | 136 mm | 1.83° | 0.548 / 0.063 |
| SuperTrack | 5 | 135 mm | 15.8 mm | 130 mm | 1.82° | 0.528 / 0.050 |
| SuperMimic | 3 | 68 mm | 28.2 mm | 59 mm | 4.62° | 0.654 / 0.061 |
| SuperMimic | 4 | 67 mm | 27.8 mm | 59 mm | 4.39° | 0.632 / 0.034 |
| SuperMimic | 5 | 63 mm | 27.5 mm | 55 mm | 4.51° | 0.631 / 0.044 |

Training time (each run on its own H200):

|  | seeds | training | iterations/s |
|---|---|---|---|
| SuperTrack | 3, 4, 5 | 32.8 ± 0.5 min | 8.70 ± 0.12 |
| SuperMimic | 3, 4, 5 | 36.8 ± 0.6 min | 7.81 ± 0.06 |

By the kind of motion:

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.825 ± 0.001 | 0.875 ± 0.048 | 0.999 ± 0.001 | 0.958 ± 0.072 |
| `fight` | 3 | 0.810 ± 0.001 | 0.901 ± 0.001 | 0.997 ± 0.003 | 1.000 ± 0.000 |
| `fightAndSports` | 2 | 0.820 ± 0.005 | 0.904 ± 0.002 | 0.997 ± 0.005 | 1.000 ± 0.000 |
| `jumps` | 3 | 0.803 ± 0.006 | 0.893 ± 0.009 | 0.781 ± 0.100 | 0.675 ± 0.015 |
| `run` | 4 | 0.783 ± 0.003 | 0.897 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `sprint` | 2 | 0.765 ± 0.001 | 0.888 ± 0.003 | 0.997 ± 0.005 | 1.000 ± 0.000 |
| `walk` | 12 | 0.877 ± 0.001 | 0.935 ± 0.006 | 0.895 ± 0.004 | 0.964 ± 0.042 |

### Checkpoints

Every second kept checkpoint (every 1,000 iterations), 4 rollouts per clip, mean and sample SD over the three seeds:

| iteration | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|
| 1000 | 0.586 ± 0.024 | 0.647 ± 0.004 | 0.627 ± 0.030 | 0.640 ± 0.000 |
| 2000 | 0.764 ± 0.002 | 0.829 ± 0.001 | 0.765 ± 0.000 | 0.757 ± 0.025 |
| 3000 | 0.770 ± 0.002 | 0.850 ± 0.007 | 0.755 ± 0.004 | 0.777 ± 0.019 |
| 4000 | 0.781 ± 0.007 | 0.860 ± 0.002 | 0.762 ± 0.004 | 0.794 ± 0.000 |
| 5000 | 0.792 ± 0.003 | 0.875 ± 0.003 | 0.782 ± 0.011 | 0.863 ± 0.017 |
| 6000 | 0.802 ± 0.014 | 0.881 ± 0.005 | 0.865 ± 0.030 | 0.897 ± 0.019 |
| 7000 | 0.811 ± 0.010 | 0.883 ± 0.004 | 0.873 ± 0.028 | 0.900 ± 0.015 |
| 8000 | 0.820 ± 0.002 | 0.886 ± 0.006 | 0.909 ± 0.015 | 0.914 ± 0.026 |
| 9000 | 0.825 ± 0.005 | 0.889 ± 0.003 | 0.924 ± 0.021 | 0.922 ± 0.017 |
| 10000 | 0.828 ± 0.001 | 0.895 ± 0.011 | 0.924 ± 0.019 | 0.926 ± 0.015 |
| 11000 | 0.829 ± 0.001 | 0.903 ± 0.009 | 0.931 ± 0.015 | 0.951 ± 0.017 |
| 12000 | 0.829 ± 0.003 | 0.904 ± 0.009 | 0.934 ± 0.019 | 0.941 ± 0.007 |
| 13000 | 0.829 ± 0.002 | 0.905 ± 0.011 | 0.931 ± 0.011 | 0.958 ± 0.021 |
| 14000 | 0.830 ± 0.000 | 0.905 ± 0.012 | 0.939 ± 0.011 | 0.951 ± 0.019 |
| 15000 | 0.831 ± 0.001 | 0.904 ± 0.010 | 0.939 ± 0.011 | 0.944 ± 0.004 |
| 16000 | 0.831 ± 0.001 | 0.905 ± 0.011 | 0.944 ± 0.011 | 0.946 ± 0.008 |

The plateau check, every run (return at 16,000 iterations minus at 14,000, 4 rollouts per clip):

| clips | seed | SuperTrack | SuperMimic |
|---|---|---|---|
| 34 | 3 | +0.001 | +0.000 |
| 34 | 4 | +0.000 | +0.001 |
| 34 | 5 | +0.001 | -0.001 |
| subjects 1 to 4's 28 | 3 | +0.000 | -0.002 |
| subjects 1 to 4's 28 | 4 | +0.000 | +0.000 |
| subjects 1 to 4's 28 | 5 | -0.002 | +0.001 |
| all 40 | 3 | +0.008 | +0.002 |

## Clips not seen in training

LAFAN1's split: one policy trains on the clips of subjects 1 to 4 (28 of the 34) and is evaluated on subject 5's
(`dance2_subject5`, `fight1_subject5`, `jumps1_subject5`, `run1_subject5`, `walk1_subject5`, `walk3_subject5`), 64
rollouts per clip. Beside it, the same six clips by the policies that trained on all 34.

|  | clips | trained on | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|---|
| subject 5's | 6 | subjects 1 to 4 (not these clips) | 0.633 ± 0.017 | 0.796 ± 0.029 | 0.653 ± 0.019 | 0.821 ± 0.037 |
| subject 5's | 6 | all five subjects | 0.835 ± 0.001 | 0.916 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| subjects 1 to 4's | 28 | subjects 1 to 4 | 0.833 ± 0.001 | 0.911 ± 0.004 | 0.940 ± 0.016 | 0.978 ± 0.037 |

The policies on subjects 1 to 4's 28 clips (64 rollouts per clip), and by seed:

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 28.0 | 177 mm | 90.6 mm | 196 mm | 3.41° | |
| SuperTrack | 3, 4, 5 | 0.833 ± 0.001 | 0.940 ± 0.016 | 4.7 ± 1.2 | 128 ± 8 mm | 16.0 ± 0.6 mm | 123 ± 7 mm | 1.84 ± 0.02° | 0.487 ± 0.041 / 0.048 ± 0.012 |
| SuperMimic | 3, 4, 5 | 0.911 ± 0.004 | 0.978 ± 0.037 | 1.3 ± 1.5 | 64 ± 3 mm | 28.1 ± 0.8 mm | 56 ± 3 mm | 4.54 ± 0.13° | 0.619 ± 0.025 / 0.052 ± 0.007 |

|  | seed | return | success | clips with a failed rollout | subject 5's clips: return | success |
|---|---|---|---|---|---|---|
| SuperTrack | 3 | 0.833 | 0.947 | 6 | 0.623 | 0.643 |
| SuperTrack | 4 | 0.832 | 0.922 | 4 | 0.653 | 0.674 |
| SuperTrack | 5 | 0.834 | 0.952 | 4 | 0.622 | 0.641 |
| SuperMimic | 3 | 0.907 | 0.936 | 3 | 0.776 | 0.779 |
| SuperMimic | 4 | 0.915 | 0.999 | 1 | 0.830 | 0.844 |
| SuperMimic | 5 | 0.911 | 1.000 | 0 | 0.783 | 0.841 |

## All 40 clips

Seed 3, the selected configurations with `--clips '*'`, 64 rollouts per clip.

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 40.0 | 177 mm | 90.6 mm | 195 mm | 3.36° | |
| SuperTrack | 3 | 0.747 | 0.834 | 14.0 | 218 mm | 19.0 mm | 214 mm | 2.03° | 0.537 / 0.164 |
| SuperMimic | 3 | 0.861 | 0.934 | 6.0 | 81 mm | 33.2 mm | 71 mm | 5.10° | 0.597 / 0.108 |

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.806 | 0.808 | 0.998 | 0.875 |
| `fallAndGetUp` | 6 | 0.359 | 0.733 | 0.281 | 0.750 |
| `fight` | 3 | 0.783 | 0.888 | 0.964 | 1.000 |
| `fightAndSports` | 2 | 0.790 | 0.892 | 0.984 | 1.000 |
| `jumps` | 3 | 0.792 | 0.892 | 0.719 | 0.995 |
| `run` | 4 | 0.773 | 0.887 | 1.000 | 1.000 |
| `sprint` | 2 | 0.738 | 0.877 | 0.992 | 1.000 |
| `walk` | 12 | 0.867 | 0.929 | 0.892 | 0.991 |

SuperTrack / SuperMimic complete 28 % / 75 % of the rollouts of the six `fallAndGetUp` clips (`fallAndGetUp1_subject1`:
0 % / 100 %, `fallAndGetUp1_subject4`: 61 % / 0 %, `fallAndGetUp1_subject5`: 36 % / 100 %, `fallAndGetUp2_subject2`:
0 % / 100 %, `fallAndGetUp2_subject3`: 0 % / 50 %, `fallAndGetUp3_subject1`: 72 % / 100 %). On the other 34 clips these
policies reach a return of 0.816 / 0.884 and a success of 0.932 / 0.967; seed 3 trained on the 34 clips reaches
0.831 / 0.908 and 0.949 / 0.943.

The six `fallAndGetUp` clips are left out of the selected configurations by name, a rule fixed with the first
configurations of both algorithms: with them (seed 0, all 40 clips, "Earlier runs") no rollout of the six completes, for
either algorithm. Other humanoid tracking work removes motions its robot cannot perform: H2O (He et al., 2024) trains a
privileged policy on its motions and removes those it fails; GMT (Chen et al., 2025) filters motions by the root's roll,
pitch and height (crawling, fallen states), then by a first policy's failures.

## The clips that fail

A split of the 34 clips by their reference, which changes neither the clips nor any other number: in 7 of them the
reference's pelvis tips past the horizontal in some frame (the z component of its z axis below 0: cartwheels, rolls,
lying on the floor), as it does in all six `fallAndGetUp` clips and in no other clip.

| clips |  | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| 7 | the pelvis tips past the horizontal: `dance1_subject1`, `dance2_subject4`, `fight1_subject3`, `jumps1_subject2`, `walk2_subject3`, `walk3_subject1`, `walk3_subject4` | 0.812 ± 0.002 | 0.864 ± 0.051 | 0.743 ± 0.051 | 0.751 ± 0.058 |
| 27 | the others | 0.836 ± 0.001 | 0.916 ± 0.002 | 0.995 ± 0.003 | 1.000 ± 0.000 |

## Motion check

One rollout per clip from the unperturbed start, of the last checkpoint of each run on the 34 clips, beside the
reference's same frames (`motion.py`; the same for both algorithms). Jerk: the RMS of the joints' third difference.
Share above 5 Hz: of the joints' velocity power (the 34 reference clips hold 4.8 % of theirs above 5 Hz). Steps at a
limit: the (step, joint) pairs within 1 % of the joint's range from a limit; new: those at which the reference's frame is
not at that limit. Foot slip: over the steps at which a foot touches the floor at that step and the next, the
horizontal displacement of its lowest point between the two. The check, with the animal task's bounds: a jerk of at
most 1.5 times the reference's, a share above 5 Hz of at most 2 times, and no more steps at a limit than the reference;
the slip has no bound.

|  | seeds | jerk × | share above 5 Hz × | steps at a limit | of them new | foot slip (mm per step) | feet in contact | check |
|---|---|---|---|---|---|---|---|---|
| the reference (its frames of these rollouts) | | 1 | 1 | 0.48 ± 0.00 % |  | 5.46 ± 0.01 | 45.4 ± 0.0 % |  |
| SuperTrack | 3, 4, 5 | 1.081 ± 0.005 | 1.784 ± 0.012 | 1.40 ± 0.02 % | 1.03 ± 0.01 % | 1.30 ± 0.01 | 62.9 ± 0.1 % | 0 of 3 pass |
| SuperMimic | 3, 4, 5 | 0.880 ± 0.004 | 1.396 ± 0.018 | 0.28 ± 0.01 % | 0.18 ± 0.00 % | 1.17 ± 0.00 | 61.3 ± 0.2 % | 3 of 3 pass |

- **Jerk and high frequencies:** every run of both algorithms is within the bounds (the highest jerk 1.085 / 0.885
  times the reference's, the highest share above 5 Hz 1.793 / 1.415 times). The check is of the run, over all its clips;
  by kind of motion and clip by clip the numbers are below.
- **Joint limits:** SuperTrack's three runs have more steps at a limit than the reference (1.40 % against 0.48 %) and
  fail the check; SuperMimic's three have fewer (0.28 %) and pass. SuperTrack's are at the hips' yaw joints, whose
  range is ±0.43 rad: the left at its upper limit in 6.3 % of the steps and the right at its lower in 5.4 %
  (SuperMimic: 0.5 % of the steps on average of the two; the reference: 0.3 %). The reference's own steps at a limit
  are mostly at the knees' upper limit (2.1 % and 2.0 % of the steps) and the left shoulder yaw's lower (2.1 %).
- **Foot slip:** 1.30 / 1.17 mm per step; the reference's feet, which no floor holds, move 5.46 mm per step by the same
  measure. A foot touches the floor at two successive steps in 63 / 61 % of the steps, the reference's in 45 %.
- **The other runs:** on subjects 1 to 4's 28 clips (seeds 3-5) the jerk is 1.057 / 0.865 times the reference's, the
  share above 5 Hz 1.713 / 1.350 times and the steps at a limit 1.53 / 0.27 % (the reference: 0.54 %); on all 40 clips
  (seed 3) 1.136 / 0.940, 1.913 / 1.495 and 1.61 / 0.39 % (0.68 %). The outcome of the check is the same in each:
  SuperTrack's runs fail it on the limits, SuperMimic's pass.

**Every run,** and its clips that are by themselves beyond a bound of the check:

|  | seed | jerk × | share above 5 Hz × | steps at a limit | check | clips: jerk above 1.5 × | clips: share above 2 × | clips: more steps at a limit than the reference |
|---|---|---|---|---|---|---|---|---|
| SuperTrack | 3 | 1.085 | 1.793 | 1.38 % | fails | 2 of 34 | 15 of 34 | 34 of 34 |
| SuperTrack | 4 | 1.076 | 1.770 | 1.41 % | fails | 2 of 34 | 14 of 34 | 34 of 34 |
| SuperTrack | 5 | 1.082 | 1.790 | 1.42 % | fails | 2 of 34 | 14 of 34 | 34 of 34 |
| SuperMimic | 3 | 0.879 | 1.380 | 0.29 % | passes | 0 of 34 | 5 of 34 | 9 of 34 |
| SuperMimic | 4 | 0.885 | 1.415 | 0.28 % | passes | 0 of 34 | 5 of 34 | 8 of 34 |
| SuperMimic | 5 | 0.877 | 1.393 | 0.28 % | passes | 0 of 34 | 5 of 34 | 9 of 34 |

**By kind of motion** (the clip name's leading letters; seeds 3-5):

| kind | clips | the reference: share above 5 Hz | the reference: steps at a limit | SuperTrack: jerk × | SuperMimic: jerk × | SuperTrack: share above 5 Hz × | SuperMimic: share above 5 Hz × | SuperTrack: steps at a limit | SuperMimic: steps at a limit |
|---|---|---|---|---|---|---|---|---|---|
| `dance` | 8 | 4.3 ± 0.0 % | 0.58 ± 0.00 % | 0.887 ± 0.004 | 0.737 ± 0.004 | 1.451 ± 0.008 | 1.154 ± 0.017 | 1.57 ± 0.03 % | 0.40 ± 0.02 % |
| `fight` | 3 | 6.0 ± 0.0 % | 0.43 ± 0.00 % | 0.980 ± 0.001 | 0.801 ± 0.003 | 1.586 ± 0.012 | 1.226 ± 0.008 | 2.07 ± 0.05 % | 0.32 ± 0.03 % |
| `fightAndSports` | 2 | 5.4 ± 0.0 % | 0.50 ± 0.00 % | 0.995 ± 0.025 | 0.783 ± 0.007 | 1.728 ± 0.077 | 1.245 ± 0.037 | 1.96 ± 0.03 % | 0.31 ± 0.01 % |
| `jumps` | 3 | 4.2 ± 0.0 % | 0.34 ± 0.03 % | 1.256 ± 0.017 | 0.974 ± 0.008 | 2.547 ± 0.022 | 1.772 ± 0.003 | 1.21 ± 0.06 % | 0.23 ± 0.02 % |
| `run` | 4 | 4.4 ± 0.0 % | 0.23 ± 0.00 % | 1.087 ± 0.010 | 0.908 ± 0.001 | 1.793 ± 0.013 | 1.395 ± 0.034 | 0.76 ± 0.01 % | 0.16 ± 0.00 % |
| `sprint` | 2 | 7.7 ± 0.0 % | 0.57 ± 0.00 % | 1.000 ± 0.006 | 0.878 ± 0.005 | 1.396 ± 0.007 | 1.168 ± 0.007 | 1.02 ± 0.01 % | 0.28 ± 0.00 % |
| `walk` | 12 | 3.3 ± 0.0 % | 0.54 ± 0.00 % | 1.351 ± 0.009 | 1.052 ± 0.005 | 2.692 ± 0.023 | 2.109 ± 0.038 | 1.40 ± 0.04 % | 0.26 ± 0.01 % |

- **Walking and jumping** are where the policies add the most high-frequency motion relative to the reference, whose
  walking clips hold the least of their power above 5 Hz (3.3 %): on the 12 `walk` clips the share above 5 Hz is 2.69 /
  2.11 times the reference's, above the run's bound of 2 for both algorithms, and on the 3 `jumps` clips 2.55 / 1.77
  times. Clip by clip, 14 or 15 / 5 of the 34 are above 2 times, and 2 / 0 above 1.5 times in the jerk.
- **Joint limits by clip:** SuperTrack has more steps at a limit than the reference in every clip, SuperMimic in 8 or 9
  of the 34.
- **The rendered clips** (seed 3; the clip's whole rollout): `walk1_subject1` jerk 1.59 / 1.18 times the reference's,
  share above 5 Hz 4.86 / 3.46 times, steps at a limit 1.02 / 0.22 % (the reference: 0.32 %); `run1_subject2` 1.07 /
  0.86, 1.79 / 1.39 and 0.59 / 0.11 % (0.19 %); `dance2_subject3` 0.86 / 0.72, 1.56 / 1.25 and 1.26 / 0.27 % (0.20 %).

## Findings

SuperTrack / SuperMimic, the selected configurations, 16,000 iterations, seeds 3-5 (mean ± sample SD), each run on its
own H200.

- **Tracking, 34 clips:** return 0.831 ± 0.001 / 0.905 ± 0.011, success 0.943 ± 0.010 / 0.949 ± 0.012, with 5.3 ± 1.2 /
  2.3 ± 0.6 clips of 34 in which a rollout fails. By seed the return is 0.831, 0.831, 0.832 / 0.908, 0.893, 0.915 and
  the success 0.949, 0.932, 0.949 / 0.943, 0.940, 0.962. The reference's own joint positions as the targets, open loop,
  complete no rollout.
- **Which error:** before a termination the tracked bodies are within 15.8 ± 0.1 / 27.8 ± 0.3 mm of the reference's
  about the pelvis and the joints within 1.83 / 4.51°; the pelvis is 132 ± 3 / 57 ± 3 mm from the reference's, and the
  bodies in the world 137 ± 3 / 66 ± 3 mm. SuperTrack is the closer in the pose, SuperMimic in the place.
- **Where the rollouts end:** in the 7 clips whose reference tips past the horizontal the success is 0.743 ± 0.051 /
  0.751 ± 0.058; in the other 27 clips it is 0.995 ± 0.003 / 1.000 ± 0.000. `walk3_subject4` completes no rollout in
  four of the six runs, `jumps1_subject2` in three.
- **Subjects 1 to 4, and subject 5 held out:** on the 28 training clips the return is 0.833 ± 0.001 / 0.911 ± 0.004 and
  the success 0.940 ± 0.016 / 0.978 ± 0.037; on subject 5's six clips, not seen in training, the return is 0.633 ± 0.017
  / 0.796 ± 0.029 and the success 0.653 ± 0.019 / 0.821 ± 0.037.
- **All 40 clips, seed 3:** return 0.747 / 0.861, success 0.834 / 0.934; on the six `fallAndGetUp` clips the success
  is 0.281 / 0.750.
- **Pushes,** none in training: on the 34 clips at 1 m/s every 2 s the success is 0.538 ± 0.010 / 0.639 ± 0.013, at
  2 m/s 0.057 ± 0.007 / 0.046 ± 0.014; on subjects 1 to 4's clips 0.487 ± 0.041 / 0.619 ± 0.025 and 0.048 ± 0.012 /
  0.052 ± 0.007.
- **Motion:** beside the reference's same frames the joints' jerk is 1.08 / 0.88 times the reference's and the share
  of their velocity's power above 5 Hz 1.78 / 1.40 times, within the bounds (1.5 and 2) in every run. The joints are at
  a limit in 1.40 / 0.28 % of the steps against the reference's 0.48 %: SuperTrack's three runs fail the check on
  this (its hips' yaw joints), SuperMimic's three pass. On the 12 walking clips alone the share above 5 Hz is 2.69 /
  2.11 times the reference's, above 2 for both. The feet slip 1.30 / 1.17 mm per step on the floor.
- **Training time:** the 16,000 iterations take 32.8 ± 0.5 / 36.8 ± 0.6 min on an H200 (8.70 / 7.81 iterations/s; both
  with a window of 32 steps), not engineered. At 8,000 iterations the return is 0.820 ± 0.002 / 0.886 ± 0.006.
- **The budget:** between 14,000 and 16,000 iterations every run's return changes by less than 0.01 (at most 0.008,
  SuperTrack on all 40 clips), the plateau check.
- **Tuning:** each algorithm's round of ten runs on seed 0 selected HOI's optimizer options over Adam; SuperMimic's
  also `--gamma 0.99` and `--bptt_decay 1.0`. From the starting configurations to the selected ones the return on seed 0
  rises from 0.791 to 0.833 / from 0.761 to 0.893 ("Tuning").

## Tuning

All runs of this section: the 34 clips, 16,000 iterations, the last checkpoint with 64 rollouts per clip, each run a job
with one H200 of its own; seeds 0, 1 and 2, which the results above do not use. The rules are fixed before the runs
([README](README.md), "Starting configurations" and "Tuning").

**The starting configurations:** the shared options (`--horizon 32 --pi_batch 4096 --lr 4e-4 --start_gamma 0.99`) with
Adam and the Go2's values of each algorithm's own options: `--st_fail_w 2 --st_imag_noise 0.2 --action_noise 0.1` for
SuperTrack, `--gamma 0.95 --bptt_decay 0.95 --action_noise 0.3` for SuperMimic. Each on seeds 0, 1 and 2, and on seed 0
twice more:

| | seed | return | success | clips with a failed rollout | training |
|---|---|---|---|---|---|
| SuperTrack | 0 | 0.786 | 0.875 | 11 | 30.7 min |
| SuperTrack | 0, second run | 0.794 | 0.895 | 11 | 30.7 min |
| SuperTrack | 0, third run | 0.795 | 0.877 | 8 | 31.8 min |
| SuperTrack | 1 | 0.793 | 0.886 | 13 | 30.9 min |
| SuperTrack | 2 | 0.797 | 0.864 | 12 | 31.7 min |
| SuperMimic | 0 | 0.759 | 0.739 | 17 | 36.7 min |
| SuperMimic | 0, second run | 0.760 | 0.751 | 16 | 35.0 min |
| SuperMimic | 0, third run | 0.763 | 0.752 | 17 | 34.9 min |
| SuperMimic | 1 | 0.745 | 0.711 | 17 | 35.7 min |
| SuperMimic | 2 | 0.758 | 0.765 | 17 | 35.3 min |

- Seeds 0-2 (the first run of seed 0): return 0.792 ± 0.006 / 0.754 ± 0.008, success 0.875 ± 0.011 / 0.739 ± 0.027.
- Noise: the three runs of seed 0 span 0.009 / 0.004 in the return and 0.020 / 0.013 in the success, so d_return is
  0.009 and d_success 0.020. A change is adopted if its return is at least 0.02 above its algorithm's reference (the
  mean of the three: 0.791 / 0.761) and its success at most 0.040 below it (0.882 / 0.747).

**One round of ten runs each** (seed 0, one change of the starting configuration per run):

| SuperTrack: one change | return | success | clips with a failed rollout | training | adopted |
|---|---|---|---|---|---|
| the starting configuration (seed 0, the mean of its three runs) | 0.791 | 0.882 | | | |
| the rule's bounds | at least 0.811 | at least 0.842 | | | |
| `--st_fail_w 1` | 0.791 | 0.881 | 11 | 31.4 min |  |
| `--st_fail_w 5` | 0.784 | 0.934 | 13 | 31.3 min |  |
| `--st_imag_noise 0.1` | 0.780 | 0.886 | 14 | 31.5 min |  |
| `--st_imag_noise 0.4` | 0.802 | 0.893 | 9 | 32.8 min |  |
| `--action_noise 0.05` | 0.804 | 0.908 | 8 | 32.8 min |  |
| `--action_noise 0.2` | 0.796 | 0.905 | 6 | 31.7 min |  |
| `--lr 2e-4` | 0.754 | 0.839 | 17 | 32.0 min |  |
| `--lr 8e-4` | 0.816 | 0.945 | 4 | 30.9 min | yes |
| `--pi_batch 2048` | 0.795 | 0.899 | 13 | 24.7 min |  |
| HOI's optimizer options | 0.833 | 0.961 | 3 | 32.0 min | yes, selected |
| `--lr 8e-4` and HOI's optimizer options together | 0.829 | 0.981 | 5 | 31.3 min | no: below 0.833 |

| SuperMimic: one change | return | success | clips with a failed rollout | training | adopted |
|---|---|---|---|---|---|
| the starting configuration (seed 0, the mean of its three runs) | 0.761 | 0.747 | | | |
| the rule's bounds | at least 0.781 | at least 0.707 | | | |
| `--gamma 0.97` | 0.813 | 0.790 | 10 | 37.2 min | yes |
| `--gamma 0.99` | 0.835 | 0.858 | 9 | 36.3 min | yes |
| `--bptt_decay 0.9` | 0.386 | 0.230 | 32 | 34.8 min |  |
| `--bptt_decay 1.0` | 0.850 | 0.814 | 9 | 34.8 min | yes |
| `--action_noise 0.15` | 0.738 | 0.702 | 21 | 35.8 min |  |
| `--action_noise 0.5` | 0.758 | 0.756 | 13 | 36.8 min |  |
| `--lr 2e-4` | 0.698 | 0.669 | 22 | 36.0 min |  |
| `--lr 8e-4` | 0.775 | 0.779 | 13 | 34.8 min |  |
| `--pi_batch 2048` | 0.744 | 0.730 | 16 | 28.7 min |  |
| HOI's optimizer options | 0.798 | 0.795 | 9 | 35.7 min | yes |
| `--gamma 0.99`, `--bptt_decay 1.0` and HOI's optimizer options together | 0.893 | 0.960 | 2 | 36.0 min | selected |

- **SuperTrack:** two changes are adopted. The run of both together has a return of 0.829, below the 0.833 of HOI's
  optimizer options alone, so by the rule the selected configuration has HOI's optimizer options only; the success of
  the two together is the higher (0.981 against 0.961).
- **SuperMimic:** four changes are adopted, two of them values of one option (`--gamma 0.97` and `0.99`). The rule does
  not say which of two values of one option enters the run of all adopted changes; the run has 0.99, the one with the
  higher return. Its return of 0.893 is above the best single change's (0.850), so it is selected.
- Both rounds adopt HOI's optimizer options, so the two selected configurations again share every shared option.
- `--pi_batch 2048` shortens the training to 24.7 / 28.7 min and changes the return by +0.004 / -0.016; it is not
  adopted.

## Earlier runs

The runs before the shared options were made equal. In them SuperTrack's imagined window is 32 or 48 steps and
SuperMimic's rollout 16 (`--horizon`), SuperTrack's policy batch is 2048 and SuperMimic's 4096 unless stated, and the
start sampling's discount is the trainer's `--gamma` (0.99 with SuperTrack, SuperMimic's own with SuperMimic). None of
them enters the results above. SuperTrack / SuperMimic.

**The earlier configurations at the budget** (16,000 iterations, seeds 0-2, 64 rollouts per clip, each run on its own
H200): SuperTrack with `--horizon 48 --lr 8e-4 --st_fail_w 1 --st_imag_noise 0.4 --action_noise 0.2 --pi_batch 2048`
and Adam, SuperMimic with `--horizon 16 --gamma 0.97` and HOI's optimizer options.

| clips | seeds | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| the 34 | 0, 1, 2 | 0.540 ± 0.474 (-0.008, 0.818, 0.809) | 0.863 ± 0.006 (0.859, 0.860, 0.870) | 0.601 ± 0.521 (0.000, 0.924, 0.880) | 0.853 ± 0.024 (0.841, 0.838, 0.881) |
| subjects 1 to 4's 28 | 0, 1, 2 | 0.824 ± 0.006 (0.818, 0.821, 0.831) | 0.854 ± 0.005 (0.850, 0.852, 0.859) | 0.894 ± 0.001 (0.895, 0.895, 0.893) | 0.820 ± 0.025 (0.800, 0.812, 0.848) |
| subject 5's 6, held out by the runs above | 0, 1, 2 | 0.745 ± 0.010 | 0.644 ± 0.070 | 0.948 ± 0.009 | 0.562 ± 0.123 |
| all 40 | 0 | 0.739 | 0.765 | 0.786 | 0.743 |

- SuperTrack's seed 0 on the 34 clips: in its training the simulated reward turns negative near iteration 1,600 and the
  episodes shorten to about 14 steps, and they stay so to the end; the return of its kept checkpoints is at most 0.092
  (iteration 2,000) and it completes no rollout.
- On the six `fallAndGetUp` clips the runs on all 40 complete 17 % / 28 % of the rollouts
  (`fallAndGetUp3_subject1`: 100 % / 100 %, `fallAndGetUp1_subject5`: 0 % / 66 %, the other four: 0 % / 0 %).
- The 16,000 iterations took 29.2 ± 0.4 / 22.7 ± 0.8 min (the 34 clips, seeds 0-2); between 14,000 and 16,000
  iterations every run's return changed by less than 0.01 (at most 0.0098).

All runs below: an RTX 6000 Ada, 8,000 iterations unless stated, seed 0 and the last checkpoint with 4 rollouts per
clip unless stated.

**From the Go2's options to the earlier configurations** (all 40 clips):

| configuration | iterations | return | success |
|---|---|---|---|
| the Go2's selected options (SuperTrack with `--horizon 32 --pi_batch 2048`): actions bounded at 1, episodes to the clip's end from uniform starts, the termination also at 1 m from the reference; 256 rollouts per clip | 10,000 | 0.199 / 0.178 | 0.074 / 0.067 |
| the library G1's episodes and termination, `--action_bound 4` | 8,000 | 0.623 / 0.651 | 0.631 / 0.625 |
| the same with `--target_range free` | 8,000 | 0.615 / 0.652 | 0.606 / 0.619 |
| the same, trained and evaluated on the 34 clips | 8,000 | 0.712 / 0.780 | 0.721 / 0.757 |
| the earlier configurations (each with its earlier round's changes, below), 34 clips | 8,000 | 0.804 / 0.820 | 0.831 / 0.757 |
| the same, seeds 0-2, 64 rollouts per clip | 8,000 | 0.786 ± 0.011 / 0.827 ± 0.008 | 0.820 ± 0.037 / 0.771 ± 0.016 |
| the same, 64 rollouts per clip | 16,000 | 0.830 / 0.854 | 0.909 / 0.818 |

- The options of the second row are the library G1 training's (`ndm_gym/train.py`); with the bound of 1 an offset's
  corrective torque is at most a quarter of the motor's effort.
- `--target_range free` changes the H1's numbers by less than the difference between two seeds; it is in the
  configurations because the library G1's servos accept such targets.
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

**The earlier round of eleven runs each** (34 clips, 8,000 iterations, 4 rollouts per clip). Its
rule, fixed before it: a change is adopted if it raises the return by at least 0.02 over the starting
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
| the five adopted changes together | 0.804 | 0.831 | adopted |

| SuperMimic: one change | return | success | adopted |
|---|---|---|---|
| the starting configuration (`--horizon 16 --gamma 0.95 --bptt_decay 0.95 --action_noise 0.3 --lr 4e-4 --pi_batch 4096`) | 0.780 | 0.757 | |
| `--horizon 8` | 0.737 | 0.699 | |
| `--horizon 24` | 0.778 | 0.757 | |
| `--gamma 0.97` | 0.820 | 0.757 | yes |
| `--gamma 0.99` | 0.777 | 0.779 | |
| `--bptt_decay 0.9` | 0.728 | 0.706 | |
| `--bptt_decay 1.0` | 0.831 | 0.735 | no: the success is lower by 0.022 |
| `--action_noise 0.15` | 0.721 | 0.603 | |
| `--action_noise 0.5` | 0.775 | 0.765 | |
| `--lr 2e-4` | 0.712 | 0.640 | |
| `--lr 8e-4` | 0.779 | 0.713 | |
| `--pi_batch 2048` | 0.780 | 0.765 | |

- That round's SuperTrack starting configuration on seeds 0-2 (64 rollouts per clip): return 0.721 ± 0.002 (0.723, 0.720, 0.719),
  success 0.722 ± 0.002 (0.724, 0.723, 0.720), 17.7 ± 1.2 clips with a failed rollout, MPJPE about the pelvis 24.2 ±
  0.5 mm. Its SuperMimic starting configuration ran on seed 0 only.
- Two runs of one configuration and seed differ by up to 0.005 in the return and 0.04 in the success at 4 rollouts per
  clip (SuperTrack's starting configuration: 0.712 and 0.717, 0.721 and 0.684); the changes adopted with a return
  between 0.735 and 0.750 are within a few such differences of the rule's bound.

## Notes

- **Repeatability:** the simulator on the GPU is not bit-reproducible. Three runs of one configuration and seed differ
  by up to 0.009 in the return and 0.020 in the success (the starting configurations of "Tuning", 64 rollouts per
  clip). Two evaluations of one checkpoint with the same evaluation seed differ by up to 0.004 in the return and 0.011
  in the success (an RTX 6000 Ada, SuperMimic's seven 8,000-iteration runs of "Earlier runs", 64 rollouts per clip, evaluated
  twice); the 4-rollout and the 64-rollout evaluation of a last checkpoint differ by up to 0.002 and 0.025 (the
  fourteen runs of the selected configurations).
- **GPUs:** the runs of the selected configurations and of "Tuning" ran each as a job with one H200 of its own, as did
  the 16,000-iteration runs of "Earlier runs". The 8,000-iteration runs of "Earlier runs" used an RTX 6000 Ada; some of
  them shared it with other jobs for part of their training, which changes how long they took and not what they
  computed, and no time is reported from them.
- **Not measured:** the times on an A100; a time to a target (no target was fixed before the runs); more than three
  seeds; a budget beyond 16,000 iterations; another window than 32 steps with the selected configurations; domain
  randomization, observation noise and anything on a robot.
- **The 34 clips** are chosen by name. The split by the reference's pelvis ("The clips that fail") changes no number of
  the other sections.
- **Seeds:** 0, 1 and 2 are the tuning's (the rounds ran on seed 0); the selected configurations are reported on seeds
  3, 4 and 5, which no earlier run used.
- **The 1 m/s and 2 m/s pushes** are in the same directions for both algorithms and all seeds (push seed 0).
- **The Go2 task's evaluation,** which shares its code with this task's: one Go2 checkpoint per algorithm (all 65 clips,
  trained with the code before this task), evaluated twice with the code before and twice with the code after. All four
  evaluations give the same success (0.9935 / 1.0000), the same failed clips (7 / 0) and the same failed clips under
  the pushes (52 and 61 / 30 and 60); the return (0.97204 / 0.98561) differs by at most 2e-6 and the trunk's error
  (13.00 / 12.10 mm) by less than 0.001 mm, between the two codes as between two evaluations with one.
