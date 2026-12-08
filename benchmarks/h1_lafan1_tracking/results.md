# Humanoid motion tracking on MuJoCo-Warp (H1): results

Contributed by [Jionghao Wang](https://github.com/shanemankiw) ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).

SuperTrack and SuperMimic, with the library's MLP world model of generalized coordinates, make a Unitree H1 track LAFAN1
clips retargeted to it ([the task](../../docs/tasks/humanoid.md), [the rules](README.md)).

| goal | configuration (`train_humanoid`) | result |
|---|---|---|
| one policy on 34 LAFAN1 clips, 16,000 iterations | `--config h1-supertrack` | return 0.929 ± 0.003 (by seed 9, 10, 11: 0.927, 0.933, 0.928), success 0.969 ± 0.022 (0.959, 0.994, 0.953), MPJPE about the pelvis 16.0 ± 0.4 mm (16.4, 15.7, 15.9 mm); 42.8 min of training (seeds 9-11, H200) |
| | `--config h1-supermimic` | return 0.929 ± 0.002 (0.931, 0.928, 0.927), success 0.975 ± 0.023 (1.000, 0.973, 0.954), MPJPE about the pelvis 22.9 ± 0.5 mm (22.5, 23.5, 22.6 mm); 47.8 min of training (seeds 9-11, H200) |

The table after "In short" gives both configurations with an imagined window of 32 steps beside 48.

**In short:** on the 34 clips SuperTrack / SuperMimic reach a return of 0.929 ± 0.003 / 0.929 ± 0.002 and complete
97 % / 98 % of the rollouts of whole clips (2.2 to 4.6 minutes each) after 42.8 / 47.8 min of training on an H200.
Before a termination the tracked bodies are within 16.0 / 22.9 mm of the reference's about the pelvis, and the pelvis
within 58 / 45 mm of the reference's. Every run of both algorithms passes the motion check. Trained on all 40 clips,
the six `fallAndGetUp` clips among them, the return is 0.907 ± 0.005 / 0.881 ± 0.014 and the success 0.956 ± 0.019 /
0.932 ± 0.033 on the same three seeds; one of these six runs is still changing at 16,000 iterations (SuperMimic's of
seed 9, by +0.016 over the last 2,000), and with twice the budget on that seed the return is 0.922 / 0.922.

The imagined window is 48 steps for both algorithms. It was set for both after the round with 32 steps was complete,
on that round's runs and not by the tuning's rule. The two algorithms respond to it differently: on the 34 clips both
returns are higher with 48 steps, and on all 40 clips SuperTrack's is higher and SuperMimic's lower
(SuperTrack / SuperMimic, mean ± sample SD of three seeds; "Diagnostics" and "Earlier runs"):

| SuperTrack / SuperMimic | 32 steps | 48 steps |
|---|---|---|
| 34 clips, return (seeds 9-11) | 0.907 ± 0.002 / 0.919 ± 0.002 | 0.929 ± 0.003 / 0.929 ± 0.002 |
| 34 clips, success (seeds 9-11) | 0.922 ± 0.011 / 0.975 ± 0.017 | 0.969 ± 0.022 / 0.975 ± 0.023 |
| subject 5's clips, held out, return | 0.765 ± 0.006 / 0.760 ± 0.076 (seeds 6-8) | 0.818 ± 0.041 / 0.742 ± 0.024 (seeds 9-11) |
| all 40 clips, return (seeds 9-11) | 0.832 ± 0.005 / 0.895 ± 0.008 | 0.907 ± 0.005 / 0.881 ± 0.014 |
| all 40 clips, success (seeds 9-11) | 0.820 ± 0.017 / 0.989 ± 0.012 | 0.956 ± 0.019 / 0.932 ± 0.033 |

The round with 32 steps itself, on the 34 clips and seeds 6-8: return 0.908 ± 0.002 / 0.920 ± 0.002, success 0.925 ±
0.007 / 0.979 ± 0.017 ("Earlier runs").

## Setup

- **Reference:** the H1 retargets of LAFAN1 in the
  [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (`h1/`), 40 clips
  at 30 fps, played at 50 Hz. The selected configurations train on 34 of them: all but the six `fallAndGetUp` clips
  (131 minutes of motion; the clips are 2.2 to 4.6 minutes long); "All 40 clips" has the same configurations trained
  on all 40. The data are downloaded by `tools/download_h1.sh` and are not in this repository.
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
  below 0.01 counts as a plateau, and a run with a larger change is reported as still changing. Two 4-rollout
  evaluations of one last checkpoint differ by up to 0.004 in the eighteen runs of the selected configurations, and by
  up to 0.023 in the runs of "Tuning" (there, "Still changing").
- **Training time:** the wall time of 16,000 iterations on the 34 clips (seeds 9-11 of each configuration), each run on
  its own H200 (a job with one GPU; the node's other GPUs and its CPUs serve other jobs); contributed runs, not
  re-verified on an A100. The clock starts at the first training iteration, after the simulator's setup and the warm-up
  collection. Not engineered: this path has no per-phase time table.
- Mean ± sample SD over three training seeds (9, 10, 11). Seeds 0, 1 and 2 are the tuning's ("Tuning"); seeds 3 to 8
  carried the results of the configurations before these ("Earlier runs").

Configurations (`ndm_gym/configs.py`):

- **Both:** the Go2 task's selected options with the episodes of the library's G1 training (`--max_episode_steps 500
  --bin_starts --fail_reset 0.3`), the position targets' offsets bounded at 4 times the action scale in place of 1
  (`--action_bound 4`) and position targets outside the joints' ranges accepted (`--target_range free`), as the library
  G1's policy, which is unbounded; 16,000 iterations (`--iterations 16000 --lr_decay_iters 16000`). Every option that
  is not an algorithm's own has one value for both: the imagined window and the rollout's length, `--horizon 48` (the
  library G1's on LAFAN1 is 32, the Go2's 16; "The imagined window" below); `--pi_batch 4096`; the exploration noise,
  `--action_noise 0.2`; the start sampling's discount, `--start_gamma 0.99` (the library G1's), its own option apart
  from SuperMimic's `--gamma`; the reward's action-rate and soft joint-limit terms in the policy's objective at the
  task's weights (`--action_rate_w 1 --joint_limit_w 1`); and what the tuning's shared stage selected for both:
  `--lr 8e-4` and HOI's optimizer options (Muon).
- **SuperTrack** (`--config h1-supertrack`): the Go2's values of its own options (`--st_task_weights --st_fail_w 2
  --st_imag_noise 0.2 --st_reg 0.01`); the tuning's own stage adopted no change of them.
- **SuperMimic** (`--config h1-supermimic`): `--lam 0.95` (the Go2's) and the two changes the tuning's own stage
  selected, `--gamma 0.99` and `--bptt_decay 1.0` (the Go2's: 0.95 and 0.95).
- **What differs between the two** is the algorithms' own: the objective and the world model's output. SuperTrack
  minimizes the tracked quantities' errors over the imagined window, each at the reward's weight over its kernel's
  width, with a penalty on imagined failures, noise on the imagined actions and a regularizer on the actions
  (`--st_reg`: 0.01 times the mean of their squares plus the mean of their absolute values), which SuperMimic's
  objective does not have; its world model predicts accelerations. SuperMimic maximizes the task's reward over the
  imagined window with a critic beyond it; its world model predicts the state's increment. Both objectives carry the
  reward's action-rate and soft joint-limit terms at the task's weights per imagined step.
- **The imagined window:** `--horizon` is the number of steps the policy's objective is imagined over with the world
  model. It is not the amount of simulation: with 32 and with 48 steps a run collects the same 65.5 million simulation
  steps (4,096 worlds, one step per iteration). It is 48 steps for both algorithms, changed from 32 after the runs of
  the round before ("Earlier runs", "Its diagnostics"; the rules give the numbers the change was decided on); it is
  not tuned further, and its runs with 32 steps are in "Tuning" (34 clips, seed 0) and "Diagnostics" (the 34 and all
  40 clips, seeds 9-11).
- **Reference's targets, open loop:** the same rollouts with the reference's joint positions as the position targets
  and no policy; each table's row is from its first configuration's first seed's evaluation (SuperTrack's).

```bash
benchmarks/h1_lafan1_tracking/run.sh selected <seed> logs/h1/h1-supertrack --config h1-supertrack   # the 34 clips
benchmarks/h1_lafan1_tracking/run.sh train <seed> logs/h1/h1-supermimic --config h1-supermimic      # subjects 1 to 4
benchmarks/h1_lafan1_tracking/run.sh all <seed> logs/h1/h1-supermimic --config h1-supermimic        # all 40 clips
python benchmarks/h1_lafan1_tracking/summarize.py SuperTrack=logs/h1/h1-supertrack SuperMimic=logs/h1/h1-supermimic \
    --each selected --kinds selected --tipped selected --heldout --curve selected --plateau selected train all \
    --motion selected --time SuperTrack=logs/h1/h1-supertrack/selected SuperMimic=logs/h1/h1-supermimic/selected
```

## 34 clips

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 34.0 | 177 mm | 90.2 mm | 195 mm | 3.36° | |
| SuperTrack | 9, 10, 11 | 0.929 ± 0.003 | 0.969 ± 0.022 | 2.0 ± 1.0 | 64 ± 3 mm | 16.0 ± 0.4 mm | 58 ± 2 mm | 2.06 ± 0.01° | 0.673 ± 0.019 / 0.072 ± 0.029 |
| SuperMimic | 9, 10, 11 | 0.929 ± 0.002 | 0.975 ± 0.023 | 1.3 ± 0.6 | 52 ± 2 mm | 22.9 ± 0.5 mm | 45 ± 2 mm | 3.96 ± 0.23° | 0.585 ± 0.031 / 0.034 ± 0.027 |

Every seed:

|  | seed | return | success | clips with a failed rollout | clips with no successful rollout |
|---|---|---|---|---|---|
| SuperTrack | 9 | 0.927 | 0.959 | 2 | `walk3_subject4` |
| SuperTrack | 10 | 0.933 | 0.994 | 1 |  |
| SuperTrack | 11 | 0.928 | 0.953 | 3 | `walk3_subject4` |
| SuperMimic | 9 | 0.931 | 1.000 | 1 |  |
| SuperMimic | 10 | 0.928 | 0.973 | 1 |  |
| SuperMimic | 11 | 0.927 | 0.954 | 2 | `walk3_subject4` |

|  | seed | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|
| SuperTrack | 9 | 67 mm | 16.4 mm | 60 mm | 2.07° | 0.674 / 0.061 |
| SuperTrack | 10 | 62 mm | 15.7 mm | 56 mm | 2.05° | 0.653 / 0.051 |
| SuperTrack | 11 | 62 mm | 15.9 mm | 56 mm | 2.07° | 0.691 / 0.105 |
| SuperMimic | 9 | 53 mm | 22.5 mm | 46 mm | 3.70° | 0.621 / 0.065 |
| SuperMimic | 10 | 53 mm | 23.5 mm | 46 mm | 4.13° | 0.567 / 0.019 |
| SuperMimic | 11 | 50 mm | 22.6 mm | 43 mm | 4.06° | 0.568 / 0.018 |

Training time (each run on its own H200). Iterations/s: the mean of the training log's rate after iteration 1,000,
which leaves out the start's compilation, so not 16,000 over the training time.

|  | seeds | training | iterations/s |
|---|---|---|---|
| SuperTrack | 9, 10, 11 | 42.8 ± 1.1 min | 6.56 ± 0.26 |
| SuperMimic | 9, 10, 11 | 47.8 ± 1.5 min | 5.84 ± 0.22 |

By the kind of motion:

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.926 ± 0.001 | 0.921 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `fight` | 3 | 0.923 ± 0.001 | 0.920 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `fightAndSports` | 2 | 0.929 ± 0.002 | 0.926 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `jumps` | 3 | 0.916 ± 0.006 | 0.915 ± 0.008 | 0.955 ± 0.074 | 0.832 ± 0.153 |
| `run` | 4 | 0.912 ± 0.001 | 0.912 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `sprint` | 2 | 0.898 ± 0.001 | 0.905 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `walk` | 12 | 0.947 ± 0.007 | 0.950 ± 0.006 | 0.923 ± 0.058 | 0.972 ± 0.048 |

### Checkpoints

Every second kept checkpoint (every 1,000 iterations), 4 rollouts per clip, mean and sample SD over the three seeds:

| iteration | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|
| 1000 | 0.760 ± 0.012 | 0.756 ± 0.004 | 0.752 ± 0.015 | 0.713 ± 0.034 |
| 2000 | 0.864 ± 0.002 | 0.864 ± 0.001 | 0.765 ± 0.000 | 0.772 ± 0.013 |
| 3000 | 0.870 ± 0.007 | 0.875 ± 0.002 | 0.772 ± 0.013 | 0.792 ± 0.004 |
| 4000 | 0.883 ± 0.004 | 0.882 ± 0.007 | 0.801 ± 0.019 | 0.814 ± 0.024 |
| 5000 | 0.914 ± 0.003 | 0.894 ± 0.004 | 0.902 ± 0.011 | 0.887 ± 0.031 |
| 6000 | 0.917 ± 0.005 | 0.899 ± 0.002 | 0.909 ± 0.022 | 0.902 ± 0.017 |
| 7000 | 0.922 ± 0.003 | 0.908 ± 0.007 | 0.922 ± 0.061 | 0.929 ± 0.015 |
| 8000 | 0.924 ± 0.002 | 0.916 ± 0.011 | 0.951 ± 0.015 | 0.958 ± 0.021 |
| 9000 | 0.918 ± 0.014 | 0.925 ± 0.002 | 0.958 ± 0.021 | 0.983 ± 0.011 |
| 10000 | 0.926 ± 0.001 | 0.926 ± 0.001 | 0.963 ± 0.013 | 0.966 ± 0.015 |
| 11000 | 0.928 ± 0.002 | 0.928 ± 0.002 | 0.975 ± 0.008 | 0.990 ± 0.017 |
| 12000 | 0.929 ± 0.002 | 0.921 ± 0.012 | 0.973 ± 0.011 | 0.961 ± 0.036 |
| 13000 | 0.928 ± 0.004 | 0.929 ± 0.001 | 0.971 ± 0.029 | 0.983 ± 0.015 |
| 14000 | 0.929 ± 0.002 | 0.928 ± 0.000 | 0.966 ± 0.011 | 0.971 ± 0.000 |
| 15000 | 0.929 ± 0.002 | 0.928 ± 0.002 | 0.968 ± 0.004 | 0.966 ± 0.026 |
| 16000 | 0.929 ± 0.003 | 0.929 ± 0.002 | 0.966 ± 0.031 | 0.973 ± 0.026 |

The plateau check, every run of the selected configurations (return at 16,000 iterations minus at 14,000, 4 rollouts
per clip; a change that rounds to zero is printed +0.000):

| clips | seed | SuperTrack | SuperMimic |
|---|---|---|---|
| 34 | 9 | +0.000 | +0.003 |
| 34 | 10 | +0.001 | +0.000 |
| 34 | 11 | -0.001 | -0.001 |
| subjects 1 to 4's 28 | 9 | +0.000 | +0.000 |
| subjects 1 to 4's 28 | 10 | +0.001 | -0.001 |
| subjects 1 to 4's 28 | 11 | +0.000 | +0.000 |
| all 40 | 9 | +0.002 | +0.016 |
| all 40 | 10 | +0.000 | +0.000 |
| all 40 | 11 | +0.005 | +0.001 |

The six runs on the 34 clips and the six on subjects 1 to 4's change by less than 0.01 (at most 0.003). Of the six
runs on all 40 clips five change by at most 0.005; SuperMimic's run of seed 9 changes by +0.016 and is reported as still
changing at 16,000 iterations.

## Clips not seen in training

LAFAN1's split: one policy trains on the clips of subjects 1 to 4 (28 of the 34) and is evaluated on subject 5's
(`dance2_subject5`, `fight1_subject5`, `jumps1_subject5`, `run1_subject5`, `walk1_subject5`, `walk3_subject5`), 64
rollouts per clip. Beside it, the same six clips by the policies that trained on all 34.

|  | clips | trained on | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|---|
| subject 5's | 6 | subjects 1 to 4 (not these clips) | 0.818 ± 0.041 | 0.742 ± 0.024 | 0.852 ± 0.123 | 0.630 ± 0.049 |
| subject 5's | 6 | all five subjects | 0.934 ± 0.001 | 0.932 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| subjects 1 to 4's | 28 | subjects 1 to 4 | 0.932 ± 0.004 | 0.928 ± 0.004 | 0.988 ± 0.021 | 0.981 ± 0.018 |

The policies on subjects 1 to 4's 28 clips (64 rollouts per clip), and by seed:

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 28.0 | 177 mm | 90.6 mm | 196 mm | 3.41° | |
| SuperTrack | 9, 10, 11 | 0.932 ± 0.004 | 0.988 ± 0.021 | 0.3 ± 0.6 | 64 ± 1 mm | 15.7 ± 0.2 mm | 58 ± 1 mm | 2.09 ± 0.01° | 0.629 ± 0.036 / 0.065 ± 0.009 |
| SuperMimic | 9, 10, 11 | 0.928 ± 0.004 | 0.981 ± 0.018 | 0.7 ± 0.6 | 53 ± 1 mm | 23.2 ± 0.4 mm | 46 ± 1 mm | 4.02 ± 0.02° | 0.517 ± 0.053 / 0.019 ± 0.014 |

|  | seed | return | success | clips with a failed rollout | subject 5's clips: return | success |
|---|---|---|---|---|---|---|
| SuperTrack | 9 | 0.934 | 1.000 | 0 | 0.855 | 0.971 |
| SuperTrack | 10 | 0.928 | 0.964 | 1 | 0.774 | 0.727 |
| SuperTrack | 11 | 0.934 | 1.000 | 0 | 0.826 | 0.859 |
| SuperMimic | 9 | 0.932 | 1.000 | 0 | 0.767 | 0.674 |
| SuperMimic | 10 | 0.929 | 0.978 | 1 | 0.720 | 0.578 |
| SuperMimic | 11 | 0.925 | 0.964 | 1 | 0.739 | 0.638 |

## All 40 clips

The selected configurations with `--clips '*'`, seeds 9-11, 64 rollouts per clip. Neither the tuning nor the choice of
the window's 48 steps used these runs' seeds; the options are the ones tuned on the 34 clips.

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 40.0 | 177 mm | 90.6 mm | 195 mm | 3.36° | |
| SuperTrack | 9, 10, 11 | 0.907 ± 0.005 | 0.956 ± 0.019 | 4.3 ± 0.6 | 100 ± 18 mm | 19.2 ± 0.2 mm | 93 ± 18 mm | 2.30 ± 0.02° | 0.625 ± 0.013 / 0.130 ± 0.032 |
| SuperMimic | 9, 10, 11 | 0.881 ± 0.014 | 0.932 ± 0.033 | 5.0 ± 1.7 | 65 ± 1 mm | 27.1 ± 0.2 mm | 56 ± 1 mm | 4.61 ± 0.29° | 0.527 ± 0.017 / 0.056 ± 0.034 |

Every seed, with the six `fallAndGetUp` clips (in the order `fallAndGetUp1_subject1`, `1_subject4`, `1_subject5`,
`2_subject2`, `2_subject3`, `3_subject1`: the rollouts completed, of 64 per clip) and the other 34 clips apart:

|  | seed | return | success | clips with a failed rollout | `fallAndGetUp`: success | its six clips, of 64 | other 34: return | success | MPJPE (pelvis) | pelvis | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperTrack | 9 | 0.912 | 0.977 | 4 | 0.995 | 64, 64, 64, 63, 63, 64 | 0.923 | 0.974 | 19.4 mm | 85 mm | 0.613 / 0.096 |
| SuperTrack | 10 | 0.902 | 0.941 | 5 | 0.831 | 64, 64, 64, 63, 0, 64 | 0.923 | 0.960 | 19.0 mm | 81 mm | 0.625 / 0.134 |
| SuperTrack | 11 | 0.906 | 0.950 | 4 | 0.880 | 64, 23, 64, 59, 64, 64 | 0.922 | 0.962 | 19.2 mm | 114 mm | 0.638 / 0.160 |
| SuperMimic | 9 | 0.894 | 0.960 | 4 | 0.990 | 64, 63, 61, 64, 64, 64 | 0.901 | 0.955 | 26.9 mm | 57 mm | 0.529 / 0.036 |
| SuperMimic | 10 | 0.865 | 0.896 | 7 | 0.492 | 0, 0, 64, 61, 0, 64 | 0.903 | 0.968 | 27.2 mm | 55 mm | 0.542 / 0.095 |
| SuperMimic | 11 | 0.883 | 0.940 | 4 | 0.833 | 64, 0, 64, 64, 64, 64 | 0.904 | 0.959 | 27.1 mm | 57 mm | 0.509 / 0.037 |

| kind | clips | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| `dance` | 8 | 0.920 ± 0.001 | 0.829 ± 0.001 | 1.000 ± 0.000 | 0.875 ± 0.000 |
| `fallAndGetUp` | 6 | 0.817 ± 0.035 | 0.756 ± 0.101 | 0.902 ± 0.084 | 0.772 ± 0.254 |
| `fight` | 3 | 0.916 ± 0.001 | 0.911 ± 0.001 | 1.000 ± 0.000 | 0.998 ± 0.003 |
| `fightAndSports` | 2 | 0.922 ± 0.001 | 0.918 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `jumps` | 3 | 0.912 ± 0.002 | 0.910 ± 0.001 | 0.957 ± 0.048 | 0.960 ± 0.048 |
| `run` | 4 | 0.906 ± 0.001 | 0.906 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `sprint` | 2 | 0.887 ± 0.000 | 0.897 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| `walk` | 12 | 0.940 ± 0.001 | 0.945 ± 0.003 | 0.913 ± 0.020 | 0.982 ± 0.023 |

- **The six `fallAndGetUp` clips:** the success is 0.902 ± 0.084 / 0.772 ± 0.254 (by seed 0.995, 0.831, 0.880 / 0.990,
  0.492, 0.833). Of each algorithm's 18 pairs of a clip and a seed, SuperTrack completes no rollout in one
  (`fallAndGetUp2_subject3`, seed 10) and 36 % in another (`fallAndGetUp1_subject4`, seed 11); SuperMimic completes no
  rollout in four (`fallAndGetUp1_subject1`, `fallAndGetUp1_subject4` and `fallAndGetUp2_subject3` on seed 10,
  `fallAndGetUp1_subject4` on seed 11). In the other pairs 92 % or more of the rollouts complete.
- **The other 34 clips** by these policies: return 0.923 ± 0.000 / 0.903 ± 0.001 and success 0.966 ± 0.008 / 0.961 ±
  0.007, against 0.929 ± 0.003 / 0.929 ± 0.002 and 0.969 ± 0.022 / 0.975 ± 0.023 by the policies trained on the 34.
  SuperMimic's policies complete no rollout of `dance2_subject4` on any of the three seeds (its policies trained on the
  34 clips complete every one); SuperTrack's none of `walk3_subject4` on seeds 10 and 11.
- **Errors:** the tracked bodies are within 19.2 ± 0.2 / 27.1 ± 0.2 mm of the reference's about the pelvis, and the
  pelvis within 93 ± 18 / 56 ± 1 mm of the reference's.
- **Plateau:** five of the six runs change by less than 0.01 between 14,000 and 16,000 iterations; SuperMimic's run
  of seed 9 changes by +0.016.
- "Diagnostics" has the same configurations on the same seeds with a window of 32 steps, the run of seed 9 with twice
  the budget, and where the six clips' rollouts end.

The six `fallAndGetUp` clips are left out of the main result by name, a rule fixed with the first configurations of
both algorithms: with them (seed 0, all 40 clips, "Earlier runs") no rollout of the six completed, for either
algorithm. The rule is kept, and the tuning is on the 34 clips. Other humanoid tracking work removes motions its robot
cannot perform: H2O (He et al., 2024) trains a privileged policy on its motions and removes those it fails; GMT (Chen
et al., 2025) filters motions by the root's roll, pitch and height (crawling, fallen states), then by a first policy's
failures.

## The clips that fail

A split of the 34 clips by their reference, which changes neither the clips nor any other number: in 7 of them the
reference's pelvis tips past the horizontal in some frame (the z component of its z axis below 0: cartwheels, rolls,
lying on the floor), as it does in all six `fallAndGetUp` clips and in no other clip.

| clips |  | SuperTrack: return | SuperMimic: return | SuperTrack: success | SuperMimic: success |
|---|---|---|---|---|---|
| 7 | the pelvis tips past the horizontal: `dance1_subject1`, `dance2_subject4`, `fight1_subject3`, `jumps1_subject2`, `walk2_subject3`, `walk3_subject1`, `walk3_subject4` | 0.914 ± 0.013 | 0.917 ± 0.011 | 0.885 ± 0.103 | 0.880 ± 0.112 |
| 27 | the others | 0.933 ± 0.000 | 0.932 ± 0.002 | 0.991 ± 0.011 | 1.000 ± 0.000 |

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
| the reference (its frames of SuperTrack's rollouts) | | 1 | 1 | 0.48 ± 0.00 % |  | 5.45 ± 0.01 | 45.4 ± 0.0 % |  |
| SuperTrack | 9, 10, 11 | 0.907 ± 0.001 | 1.488 ± 0.008 | 0.35 ± 0.01 % | 0.22 ± 0.01 % | 1.20 ± 0.00 | 63.5 ± 0.1 % | 3 of 3 pass |
| SuperMimic | 9, 10, 11 | 0.854 ± 0.002 | 1.324 ± 0.016 | 0.18 ± 0.01 % | 0.09 ± 0.01 % | 1.14 ± 0.01 | 61.2 ± 0.1 % | 3 of 3 pass |

- **The check:** every run of both algorithms passes it. The jerk is at most 0.908 / 0.855 times the reference's and
  the share above 5 Hz at most 1.495 / 1.334 times; the joints are at a limit in 0.34 to 0.36 % / 0.17 to 0.19 % of
  the steps, against 0.48 % / 0.48 to 0.49 % in the reference's same frames (the frames end where a rollout ends). The
  check is of the run, over all its clips; by kind of motion and clip by clip the numbers are below.
- **Joint limits by joint:** SuperTrack is more often than the reference at the hips' yaw limits (the left at its
  upper limit in 0.66 % of the steps, the reference in 0.20 %; the right at its lower in 0.66 %, the reference in
  0.34 %; SuperMimic: 0.16 % and 0.17 %), and both algorithms at the ankles' lower limits (the right 0.66 / 0.41 %
  against 0.28 %, the left 0.48 / 0.24 % against 0.10 %). The reference's own steps at a limit are mostly at the
  knees' upper limit (2.0 to 2.2 % of the steps; the policies' below 0.1 %) and the left shoulder yaw's lower (2.1 %;
  1.2 / 1.2 %).
- **Foot slip:** 1.20 / 1.14 mm per step; the reference's feet, which no floor holds, move 5.45 mm per step by the same
  measure. A foot touches the floor at two successive steps in 64 / 61 % of the steps, the reference's in 45 %.
- **The other runs:** on subjects 1 to 4's 28 clips (seeds 9-11) the jerk is 0.889 / 0.840 times the reference's, the
  share above 5 Hz 1.426 / 1.272 times and the steps at a limit 0.32 / 0.18 % (the reference: 0.54 to 0.55 %); on all
  40 clips (seeds 9-11) 0.933 / 0.893, 1.532 / 1.381 and 0.44 / 0.25 % (0.70 to 0.77 %). Each of these runs passes the
  check. The motion check of every run of "Tuning" and of "Diagnostics" is in its section.

**Every run,** and its clips that are by themselves beyond a bound of the check:

|  | seed | jerk × | share above 5 Hz × | steps at a limit | check | clips: jerk above 1.5 × | clips: share above 2 × | clips: more steps at a limit than the reference |
|---|---|---|---|---|---|---|---|---|
| SuperTrack | 9 | 0.906 | 1.479 | 0.36 % | passes | 0 of 34 | 6 of 34 | 12 of 34 |
| SuperTrack | 10 | 0.907 | 1.489 | 0.34 % | passes | 0 of 34 | 7 of 34 | 9 of 34 |
| SuperTrack | 11 | 0.908 | 1.495 | 0.35 % | passes | 1 of 34 | 4 of 34 | 9 of 34 |
| SuperMimic | 9 | 0.854 | 1.334 | 0.18 % | passes | 0 of 34 | 3 of 34 | 4 of 34 |
| SuperMimic | 10 | 0.855 | 1.333 | 0.19 % | passes | 0 of 34 | 4 of 34 | 5 of 34 |
| SuperMimic | 11 | 0.852 | 1.306 | 0.17 % | passes | 0 of 34 | 4 of 34 | 5 of 34 |

**By kind of motion** (the clip name's leading letters; seeds 9-11):

| kind | clips | the reference: share above 5 Hz | the reference: steps at a limit | SuperTrack: jerk × | SuperMimic: jerk × | SuperTrack: share above 5 Hz × | SuperMimic: share above 5 Hz × | SuperTrack: steps at a limit | SuperMimic: steps at a limit |
|---|---|---|---|---|---|---|---|---|---|
| `dance` | 8 | 4.3 ± 0.0 % | 0.58 ± 0.00 % | 0.745 ± 0.002 | 0.721 ± 0.001 | 1.165 ± 0.001 | 1.072 ± 0.014 | 0.48 ± 0.01 % | 0.29 ± 0.01 % |
| `fight` | 3 | 6.0 ± 0.0 % | 0.43 ± 0.00 % | 0.829 ± 0.001 | 0.780 ± 0.002 | 1.300 ± 0.004 | 1.156 ± 0.009 | 0.46 ± 0.02 % | 0.17 ± 0.01 % |
| `fightAndSports` | 2 | 5.4 ± 0.0 % | 0.50 ± 0.00 % | 0.786 ± 0.002 | 0.757 ± 0.005 | 1.242 ± 0.004 | 1.148 ± 0.013 | 0.38 ± 0.01 % | 0.16 ± 0.01 % |
| `jumps` | 3 | 4.2 ± 0.0 % | 0.37 ± 0.00 % | 1.014 ± 0.004 | 0.916 ± 0.006 | 1.953 ± 0.018 | 1.593 ± 0.026 | 0.23 ± 0.02 % | 0.13 ± 0.02 % |
| `run` | 4 | 4.4 ± 0.0 % | 0.23 ± 0.00 % | 0.980 ± 0.003 | 0.905 ± 0.002 | 1.686 ± 0.014 | 1.404 ± 0.024 | 0.19 ± 0.01 % | 0.11 ± 0.00 % |
| `sprint` | 2 | 7.7 ± 0.0 % | 0.57 ± 0.00 % | 0.893 ± 0.004 | 0.869 ± 0.005 | 1.173 ± 0.016 | 1.182 ± 0.017 | 0.32 ± 0.01 % | 0.24 ± 0.01 % |
| `walk` | 12 | 3.3 ± 0.0 % | 0.54 ± 0.00 % | 1.083 ± 0.003 | 1.003 ± 0.004 | 2.217 ± 0.015 | 1.922 ± 0.007 | 0.33 ± 0.01 % | 0.16 ± 0.01 % |

- **Walking and jumping** are where the policies add the most high-frequency motion relative to the reference, whose
  walking clips hold the least of their power above 5 Hz (3.3 %): on the 12 `walk` clips the share above 5 Hz is 2.22 /
  1.92 times the reference's, above the run's bound of 2 for SuperTrack, and on the 3 `jumps` clips 1.95 / 1.59 times.
  Clip by clip, 4 to 7 / 3 or 4 of the 34 are above 2 times, and 0 or 1 / 0 above 1.5 times in the jerk.
- **Joint limits by clip:** SuperTrack has more steps at a limit than the reference in 9 to 12 of the 34 clips,
  SuperMimic in 4 or 5.
- **Clips within the three bounds by themselves:** 19, 20, 23 / 29, 27, 27 of the 34 (seeds 9, 10, 11).
- **The rendered clips** (seed 9; by the rule, per kind the first clip by name within the three bounds in both
  algorithms' runs; the clip's whole rollout): `walk2_subject3` jerk 1.00 / 0.95 times the reference's, share above
  5 Hz 1.84 / 1.66 times, steps at a limit 0.39 / 0.20 % (the reference: 0.88 %); `run1_subject2` 0.94 / 0.85, 1.60 /
  1.40 and 0.14 / 0.06 % (0.19 %); `dance1_subject1` 0.80 / 0.81, 1.29 / 1.23 and 0.48 / 0.31 % (0.76 %). Within the
  three bounds in both runs are 2 of the 12 `walk` clips, 3 of the 4 `run` clips and 6 of the 8 `dance` clips.

## Findings

SuperTrack / SuperMimic, the selected configurations, 16,000 iterations, seeds 9-11 (mean ± sample SD), each run on
its own H200.

- **Tracking, 34 clips:** return 0.929 ± 0.003 / 0.929 ± 0.002, success 0.969 ± 0.022 / 0.975 ± 0.023, with 2.0 ± 1.0 /
  1.3 ± 0.6 clips of 34 in which a rollout fails. By seed the return is 0.927, 0.933, 0.928 / 0.931, 0.928, 0.927 and
  the success 0.959, 0.994, 0.953 / 1.000, 0.973, 0.954. The two algorithms' means differ by less than one sample SD
  in both. The reference's own joint positions as the targets, open loop, complete no rollout.
- **Which error:** before a termination the tracked bodies are within 16.0 ± 0.4 / 22.9 ± 0.5 mm of the reference's
  about the pelvis and the joints within 2.06 / 3.96°; the pelvis is 58 ± 2 / 45 ± 2 mm from the reference's, and the
  bodies in the world 64 ± 3 / 52 ± 2 mm. SuperTrack is the closer in the pose, SuperMimic in the place.
- **Where the rollouts end:** in the 7 clips whose reference tips past the horizontal the success is 0.885 ± 0.103 /
  0.880 ± 0.112; in the other 27 clips it is 0.991 ± 0.011 / 1.000 ± 0.000. `walk3_subject4` completes no rollout in
  three of the six runs (SuperTrack's seeds 9 and 11, SuperMimic's seed 11), and `jumps1_subject2` has a failed
  rollout in five of the six.
- **Subjects 1 to 4, and subject 5 held out:** on the 28 training clips the return is 0.932 ± 0.004 / 0.928 ± 0.004 and
  the success 0.988 ± 0.021 / 0.981 ± 0.018; on subject 5's six clips, not seen in training, the return is 0.818 ± 0.041
  / 0.742 ± 0.024 and the success 0.852 ± 0.123 / 0.630 ± 0.049.
- **All 40 clips:** return 0.907 ± 0.005 / 0.881 ± 0.014, success 0.956 ± 0.019 / 0.932 ± 0.033; on the six
  `fallAndGetUp` clips the success is 0.902 ± 0.084 / 0.772 ± 0.254 (by seed 0.995, 0.831, 0.880 / 0.990, 0.492,
  0.833), and on the other 34 clips 0.966 ± 0.008 / 0.961 ± 0.007. One of the six runs is still changing at 16,000
  iterations (SuperMimic's of seed 9, by +0.016); with twice the budget on that seed the return is 0.922 / 0.922
  against 0.912 / 0.894 ("Diagnostics").
- **Pushes,** none in training: on the 34 clips at 1 m/s every 2 s the success is 0.673 ± 0.019 / 0.585 ± 0.031, at
  2 m/s 0.072 ± 0.029 / 0.034 ± 0.027; on subjects 1 to 4's clips 0.629 ± 0.036 / 0.517 ± 0.053 and 0.065 ± 0.009 /
  0.019 ± 0.014.
- **Motion:** beside the reference's same frames the joints' jerk is 0.91 / 0.85 times the reference's and the share
  of their velocity's power above 5 Hz 1.49 / 1.32 times, within the bounds (1.5 and 2); the joints are at a limit in
  0.35 / 0.18 % of the steps, fewer than the reference (0.48 to 0.49 %). Every run of both algorithms passes the check.
  On the 12 walking clips alone the share above 5 Hz is 2.22 / 1.92 times the reference's, above 2 for SuperTrack.
  The feet slip 1.20 / 1.14 mm per step on the floor.
- **Training time:** the 16,000 iterations take 42.8 ± 1.1 / 47.8 ± 1.5 min on an H200 (6.56 / 5.84 iterations/s after
  iteration 1,000; both with a window of 48 steps), not engineered. At 8,000 iterations the return is 0.924 ± 0.002 /
  0.916 ± 0.011.
- **The budget:** between 14,000 and 16,000 iterations the return of the twelve runs on the 34 and the 28 clips changes
  by less than 0.01 (at most 0.003), the plateau check; of the six runs on all 40 clips five change by at most 0.005
  and SuperMimic's of seed 9 by +0.016.
- **Tuning:** the shared options are decided for both algorithms together and each algorithm's own options at the
  selected shared ones, under rules whose bounds are set from the measured run-to-run difference. The shared stage
  selected `--lr 8e-4` and HOI's optimizer options; the own stage no change for SuperTrack and `--gamma 0.99
  --bptt_decay 1.0` for SuperMimic. On seed 0 the return is 0.896 / 0.701 with the starting configurations and 0.933 / 0.790 with the
  selected shared options (the means of three runs), and 0.933 / 0.929 with the selected configurations ("Tuning").
- **The imagined window,** 48 steps for both, set after the round with 32 steps was complete and not by the tuning's
  rule. On the 34 clips (seeds 9-11) the return is 0.907 ± 0.002 / 0.919 ± 0.002 with 32 steps against 0.929 ± 0.003
  / 0.929 ± 0.002 with 48, both higher with 48 on each seed; the success is 0.922 ± 0.011 / 0.975 ± 0.017 against
  0.969 ± 0.022 / 0.975 ± 0.023. On all 40 clips (seeds 9-11) the return is 0.832 ± 0.005 / 0.895 ± 0.008 with 32
  steps against 0.907 ± 0.005 / 0.881 ± 0.014 with 48: SuperTrack's is higher with 48 steps on each seed and
  SuperMimic's lower on each seed ("Diagnostics"). The training takes 31.7 / 35.3 min with 32 steps on the 34 clips
  and 33.6 / 36.6 min on all 40.
- **Diagnostics,** single runs: with twice the budget on all 40 clips (seed 9) both algorithms complete every rollout
  of the six `fallAndGetUp` clips, at a return of 0.922 / 0.922. SuperTrack with the library G1's loss terms and the
  two penalty terms passes the motion check; its return is 0.894 on the 34 clips (seed 0) against 0.932 to 0.933, with
  the pelvis 238 mm from the reference's against 54 to 57 mm.

## Tuning

All runs of this section: the 34 clips, 16,000 iterations, the last checkpoint with 64 rollouts per clip, each run a job
with one H200 of its own; seeds 0, 1 and 2, which the results above do not use. The rules are fixed before the runs
([README](README.md), "Starting configurations" and "Tuning"), and the decisions are computed from the runs'
`metrics.json`. Every run is listed, with its motion check (one rollout per clip from the unperturbed start, as in
"Motion check"; the clips within the three bounds are counted clip by clip) and its return's change between 14,000 and
16,000 iterations (4 rollouts per clip). SuperTrack / SuperMimic.

**The starting configurations:** the shared options (`--horizon 48 --pi_batch 4096 --lr 4e-4 --start_gamma 0.99
--action_noise 0.2 --action_rate_w 1 --joint_limit_w 1`, Adam) with the Go2's values of each algorithm's own options:
`--st_task_weights --st_fail_w 2 --st_imag_noise 0.2 --st_reg 0.01` for SuperTrack, `--gamma 0.95 --bptt_decay 0.95
--lam 0.95` for SuperMimic. Each on seeds 0, 1 and 2, and on seed 0 twice more:

|  | seed | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training |
|---|---|---|---|---|---|---|
| SuperTrack | 0 | 0.897 | 0.898 | 6 | -0.002 | 41.0 min |
| SuperTrack | 0, second run | 0.899 | 0.913 | 3 | +0.000 | 43.3 min |
| SuperTrack | 0, third run | 0.893 | 0.919 | 6 | -0.001 | 40.5 min |
| SuperTrack | 1 | 0.898 | 0.931 | 3 | +0.001 | 40.6 min |
| SuperTrack | 2 | 0.889 | 0.931 | 4 | +0.003 | 43.2 min |
| SuperMimic | 0 | 0.703 | 0.665 | 22 | +0.034 | 46.0 min |
| SuperMimic | 0, second run | 0.706 | 0.653 | 22 | +0.005 | 49.0 min |
| SuperMimic | 0, third run | 0.695 | 0.624 | 23 | +0.022 | 48.9 min |
| SuperMimic | 1 | 0.709 | 0.650 | 23 | +0.023 | 49.2 min |
| SuperMimic | 2 | 0.712 | 0.667 | 23 | +0.029 | 49.2 min |

|  | seed | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|---|
| SuperTrack | 0 | 0.933 | 1.592 | 0.54 % (0.48 %) | fails | 6 of 34 |
| SuperTrack | 0, second run | 0.939 | 1.595 | 0.56 % (0.48 %) | fails | 5 of 34 |
| SuperTrack | 0, third run | 0.936 | 1.578 | 0.57 % (0.48 %) | fails | 5 of 34 |
| SuperTrack | 1 | 0.933 | 1.593 | 0.55 % (0.43 %) | fails | 5 of 34 |
| SuperTrack | 2 | 0.937 | 1.588 | 0.54 % (0.47 %) | fails | 5 of 34 |
| SuperMimic | 0 | 0.884 | 1.376 | 0.26 % (0.35 %) | passes | 18 of 34 |
| SuperMimic | 0, second run | 0.885 | 1.311 | 0.24 % (0.35 %) | passes | 20 of 34 |
| SuperMimic | 0, third run | 0.878 | 1.329 | 0.24 % (0.35 %) | passes | 21 of 34 |
| SuperMimic | 1 | 0.892 | 1.312 | 0.23 % (0.35 %) | passes | 20 of 34 |
| SuperMimic | 2 | 0.900 | 1.400 | 0.21 % (0.28 %) | passes | 21 of 34 |

- Seeds 0-2 (the first run of seed 0): return 0.894 ± 0.005 / 0.708 ± 0.005, success 0.920 ± 0.019 / 0.661 ± 0.009.
- Motion: SuperTrack's five runs fail the check on the joint limits (0.54 to 0.57 % of the steps against the
  reference's 0.43 to 0.48 %); SuperMimic's five pass.
- Reference and noise of the first stage: the three runs of seed 0 have a mean return of 0.896 / 0.701 and a mean
  success of 0.910 / 0.647, and span 0.005 / 0.011 in the return and 0.021 / 0.041 in the success, so d_return is
  0.011 and d_success 0.041.
- SuperMimic's five runs are still changing at 16,000 iterations in four cases (the table's column), and its return
  with these starting values of its own options is 0.701, against 0.929 with its selected ones (below): the
  shared options are selected at the starting values of both algorithms' own options, as the rules fix it.

**Shared options** (seed 0; one change of the starting configurations per row, run with both algorithms). A change is
adopted for both if the mean of the two return gains is at least 0.022 (2 d_return), neither return is more than 0.011
below its reference and neither success more than 0.083 below its reference:

| one change, both algorithms | return | its gain | mean gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|---|
| `--action_noise 0.1` | 0.897 / 0.692 | +0.000 / -0.010 | -0.005 | 0.898 / 0.618 | 7 / 26 | +0.002 / +0.003 | 43.5 / 45.8 min | no |
| `--action_noise 0.4` | 0.895 / 0.726 | -0.001 / +0.024 | +0.012 | 0.941 / 0.703 | 2 / 20 | +0.002 / +0.017 | 40.6 / 46.2 min | no |
| `--lr 2e-4` | 0.858 / 0.599 | -0.038 / -0.103 | -0.070 | 0.900 / 0.486 | 5 / 25 | +0.004 / -0.040 | 40.7 / 45.9 min | no |
| `--lr 8e-4` | 0.913 / 0.763 | +0.017 / +0.062 | +0.039 | 0.918 / 0.727 | 3 / 21 | -0.000 / +0.030 | 40.6 / 46.0 min | yes |
| `--pi_batch 2048` | 0.899 / 0.718 | +0.003 / +0.016 | +0.010 | 0.914 / 0.675 | 3 / 21 | +0.002 / +0.028 | 31.3 / 36.0 min | no |
| HOI's optimizer options | 0.924 / 0.779 | +0.028 / +0.078 | +0.053 | 0.941 / 0.778 | 3 / 14 | +0.002 / +0.019 | 41.6 / 46.7 min | yes |
| `--action_rate_w 0.25` | 0.889 / 0.745 | -0.007 / +0.043 | +0.018 | 0.918 / 0.705 | 6 / 19 | +0.002 / +0.004 | 41.3 / 46.9 min | no |
| `--action_rate_w 4` | 0.883 / 0.512 | -0.013 / -0.189 | -0.101 | 0.917 / 0.360 | 3 / 31 | +0.006 / -0.010 | 41.7 / 46.9 min | no |
| `--joint_limit_w 0.25` | 0.897 / 0.712 | +0.000 / +0.011 | +0.006 | 0.915 / 0.669 | 4 / 21 | +0.000 / +0.008 | 41.7 / 46.9 min | no |
| `--joint_limit_w 4` | 0.898 / 0.702 | +0.002 / +0.001 | +0.001 | 0.922 / 0.662 | 4 / 22 | +0.002 / +0.008 | 40.9 / 45.8 min | no |
| `--lr 8e-4` and HOI's optimizer options together | 0.933 / 0.783 | +0.037 / +0.082 | +0.059 | 0.982 / 0.759 | 1 / 16 | -0.000 / -0.019 | 41.8 / 47.9 min | selected |

| one change, both algorithms | jerk × | share above 5 Hz × | steps at a limit | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--action_noise 0.1` | 0.940 / 0.902 | 1.598 / 1.339 | 0.53 / 0.23 % | fails / passes | 7 / 18 of 34 |
| `--action_noise 0.4` | 0.931 / 0.872 | 1.579 / 1.308 | 0.55 / 0.28 % | fails / passes | 6 / 22 of 34 |
| `--lr 2e-4` | 0.975 / 0.955 | 1.704 / 1.559 | 0.62 / 0.29 % | fails / fails | 2 / 13 of 34 |
| `--lr 8e-4` | 0.922 / 0.841 | 1.554 / 1.231 | 0.47 / 0.20 % | fails / passes | 10 / 26 of 34 |
| `--pi_batch 2048` | 0.932 / 0.884 | 1.580 / 1.307 | 0.55 / 0.25 % | fails / passes | 6 / 18 of 34 |
| HOI's optimizer options | 0.906 / 0.823 | 1.500 / 1.186 | 0.41 / 0.17 % | passes / passes | 14 / 26 of 34 |
| `--action_rate_w 0.25` | 0.980 / 0.879 | 1.698 / 1.344 | 0.48 / 0.21 % | fails / passes | 7 / 24 of 34 |
| `--action_rate_w 4` | 0.923 / 0.922 | 1.558 / 1.411 | 0.62 / 0.30 % | fails / passes | 1 / 13 of 34 |
| `--joint_limit_w 0.25` | 0.937 / 0.880 | 1.581 / 1.299 | 1.05 / 0.63 % | fails / fails | 0 / 2 of 34 |
| `--joint_limit_w 4` | 0.937 / 0.902 | 1.608 / 1.370 | 0.18 / 0.09 % | passes / passes | 19 / 25 of 34 |
| `--lr 8e-4` and HOI's optimizer options together | 0.905 / 0.810 | 1.483 / 1.162 | 0.34 / 0.15 % | passes / passes | 20 / 28 of 34 |

- **Adopted:** `--lr 8e-4` (mean gain +0.039) and HOI's optimizer options (+0.053). The run of both together has a
  mean gain of +0.059, above the best single change's, so both are selected.
- **`--action_noise`:** 0.1 leaves both returns within d_return (+0.000 / -0.010); 0.4 raises SuperMimic's by 0.024 and
  leaves SuperTrack's (-0.001), a mean gain of +0.012, below the bound. The value stays 0.2 for both.
- **The penalty terms' weights:** no value is adopted. `--action_rate_w 0.25` raises SuperMimic's return by 0.043 and
  lowers SuperTrack's by 0.007 (a mean gain of +0.018, below the bound); `--action_rate_w 4` lowers the returns by
  0.013 / 0.189. `--joint_limit_w 4` lowers the steps at a limit to 0.18 / 0.09 %, with which both algorithms pass the
  motion check and 19 / 25 of the 34 clips are within the three bounds, at a mean return gain of +0.001.
  `--joint_limit_w 0.25` raises them to 1.05 / 0.63 %, and both fail the check.
- **`--pi_batch 2048`** shortens the training to 31.3 / 36.0 min at a mean return gain of +0.010; it is not adopted.
- **Motion:** with the starting configurations' other values SuperTrack fails the check on the joint limits in every
  row but HOI's optimizer options and `--joint_limit_w 4`; SuperMimic fails it on the joint limits with `--lr 2e-4`
  (0.290 % of the steps against the reference's 0.286 %) and with `--joint_limit_w 0.25`. With the two adopted changes
  together both algorithms pass.

**The selected shared options, three runs on seed 0** (`--lr 8e-4` and HOI's optimizer options, each algorithm's own
options at the starting values; the second stage's reference):

|  | run | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training |
|---|---|---|---|---|---|---|
| SuperTrack | the run of the adopted changes together | 0.933 | 0.982 | 1 | -0.000 | 41.8 min |
| SuperTrack | second run | 0.932 | 0.999 | 1 | +0.002 | 41.4 min |
| SuperTrack | third run | 0.933 | 1.000 | 0 | +0.000 | 41.1 min |
| SuperMimic | the run of the adopted changes together | 0.783 | 0.759 | 16 | -0.019 | 47.9 min |
| SuperMimic | second run | 0.790 | 0.791 | 15 | +0.001 | 46.6 min |
| SuperMimic | third run | 0.796 | 0.808 | 14 | -0.005 | 46.5 min |

|  | run | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|---|
| SuperTrack | the run of the adopted changes together | 0.905 | 1.483 | 0.34 % (0.49 %) | passes | 20 of 34 |
| SuperTrack | second run | 0.909 | 1.501 | 0.35 % (0.49 %) | passes | 19 of 34 |
| SuperTrack | third run | 0.905 | 1.484 | 0.35 % (0.49 %) | passes | 20 of 34 |
| SuperMimic | the run of the adopted changes together | 0.810 | 1.162 | 0.15 % (0.44 %) | passes | 28 of 34 |
| SuperMimic | second run | 0.813 | 1.169 | 0.15 % (0.44 %) | passes | 27 of 34 |
| SuperMimic | third run | 0.808 | 1.166 | 0.15 % (0.46 %) | passes | 28 of 34 |

- Reference and noise of the second stage: mean return 0.933 / 0.790, mean success 0.994 / 0.786; the three runs span
  0.001 / 0.013 in the return and 0.018 / 0.050 in the success, so d_return is 0.013 and d_success 0.050. A change of
  an algorithm's own option is adopted if its return is at least 0.027 above the reference and its success at most
  0.099 below it.

**Own options** (seed 0; one change of the configuration above per row):

| one change | return | its gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|
| `--st_fail_w 1` | 0.927 | -0.006 | 0.913 | 3 | +0.000 | 41.1 min | no |
| `--st_fail_w 4` | 0.928 | -0.005 | 0.967 | 2 | -0.000 | 41.4 min | no |
| `--st_imag_noise 0.1` | 0.932 | -0.001 | 0.991 | 1 | -0.000 | 40.9 min | no |
| `--st_imag_noise 0.4` | 0.926 | -0.007 | 0.977 | 1 | +0.001 | 40.7 min | no |
| `--st_reg 0.0025` | 0.932 | -0.001 | 0.979 | 3 | +0.003 | 40.7 min | no |
| `--st_reg 0.04` | 0.933 | +0.000 | 0.972 | 2 | +0.000 | 41.4 min | no |

| one change | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--st_fail_w 1` | 0.903 | 1.482 | 0.34 % (0.47 %) | passes | 21 of 34 |
| `--st_fail_w 4` | 0.910 | 1.514 | 0.38 % (0.48 %) | passes | 16 of 34 |
| `--st_imag_noise 0.1` | 0.912 | 1.488 | 0.32 % (0.49 %) | passes | 21 of 34 |
| `--st_imag_noise 0.4` | 0.902 | 1.520 | 0.56 % (0.48 %) | fails | 8 of 34 |
| `--st_reg 0.0025` | 0.904 | 1.478 | 0.36 % (0.49 %) | passes | 17 of 34 |
| `--st_reg 0.04` | 0.914 | 1.500 | 0.35 % (0.48 %) | passes | 19 of 34 |

| one change | return | its gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|
| `--gamma 0.9` | 0.047 | -0.743 | 0.000 | 34 | +0.003 | 46.9 min | no |
| `--gamma 0.99` | 0.916 | +0.126 | 0.967 | 4 | +0.003 | 46.3 min | yes |
| `--bptt_decay 0.9` | 0.212 | -0.578 | 0.099 | 34 | +0.008 | 46.6 min | no |
| `--bptt_decay 1.0` | 0.903 | +0.114 | 0.881 | 5 | +0.003 | 46.0 min | yes |
| `--lam 0.9` | 0.790 | +0.000 | 0.786 | 18 | -0.006 | 46.0 min | no |
| `--lam 1.0` | 0.794 | +0.004 | 0.783 | 17 | +0.007 | 46.4 min | no |
| `--gamma 0.99` and `--bptt_decay 1.0` together | 0.929 | +0.139 | 0.971 | 1 | -0.000 | 47.2 min | selected |

| one change | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--gamma 0.9` | 1.679 | 4.053 | 0.06 % (0.07 %) | fails | 8 of 31 (31 clips: in 3 the rollout is too short to measure) |
| `--gamma 0.99` | 0.850 | 1.280 | 0.19 % (0.48 %) | passes | 27 of 34 |
| `--bptt_decay 0.9` | 1.193 | 2.174 | 0.19 % (0.25 %) | fails | 8 of 32 (32 clips: in 2 the rollout is too short to measure) |
| `--bptt_decay 1.0` | 0.822 | 1.216 | 0.13 % (0.47 %) | passes | 29 of 34 |
| `--lam 0.9` | 0.810 | 1.159 | 0.15 % (0.45 %) | passes | 27 of 34 |
| `--lam 1.0` | 0.806 | 1.158 | 0.15 % (0.45 %) | passes | 28 of 34 |
| `--gamma 0.99` and `--bptt_decay 1.0` together | 0.850 | 1.320 | 0.18 % (0.48 %) | passes | 28 of 34 |

- **SuperTrack:** no change is adopted: the six returns are within 0.007 of the reference. Its own options stay at the
  starting values. The success of the six runs is between 0.913 and 0.991 (the reference's three runs: 0.982 to
  1.000). `--st_imag_noise 0.4` fails the motion check on the joint limits (0.56 % against the reference's 0.48 %).
- **SuperMimic:** `--gamma 0.99` and `--bptt_decay 1.0` are adopted (return gains of +0.126 and +0.114). The run of
  both together has a return of 0.929 (+0.139), above the best single change's, so both are selected.
  With `--gamma 0.9` no rollout completes (return 0.047) and with `--bptt_decay 0.9` the return is 0.212; both runs
  fail the motion check (a share above 5 Hz of 4.05 and 2.17 times the reference's, and with `--gamma 0.9` a jerk of
  1.68 times). The two values of `--lam` change the return by less than d_return.
- In neither stage do two values of one option pass, so the rule for that case is not used.
- **Still changing:** of the 51 runs of this section, 10 change by 0.01 or more between 14,000 and 16,000 iterations
  (the tables' column). All ten are SuperMimic's with the starting values of its own options (`--gamma 0.95
  --bptt_decay 0.95`): four of the five runs of its starting configuration (+0.034 and +0.022 on seed 0, +0.023 on
  seed 1, +0.029 on seed 2), `--lr 2e-4` (-0.040), `--lr 8e-4` (+0.030), `--pi_batch 2048` (+0.028), HOI's optimizer
  options (+0.019), `--action_noise 0.4` (+0.017) and the run of the two adopted shared changes together (-0.019).
  The other 41 runs, SuperTrack's 25 among them, change by less than 0.01 (SuperMimic's `--action_rate_w 4`, shown as
  -0.010, by 0.0099). The check does not separate these changes from the evaluation's own spread: two 4-rollout
  evaluations of one last checkpoint differ by 0.01 or more in 8 of the 51 runs, all SuperMimic's, and by up to 0.023
  (its starting configuration; SuperTrack's runs: at most 0.005).

**The imagined window** (seed 0; the selected configurations with `--horizon 32`). The window is not tuned further and
no choice follows from these runs:

| `--horizon` | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | jerk × | share above 5 Hz × | steps at a limit | check | clips within the three bounds |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.909 / 0.916 | 0.941 / 0.944 | 2 / 2 | -0.001 / +0.000 | 34.1 / 37.6 min | 0.909 / 0.866 | 1.493 / 1.352 | 0.35 / 0.24 % | passes / passes | 17 / 24 of 34 |
| 48 (the selected configurations) | 0.933 / 0.929 | 0.982 / 0.971 | 1 / 1 | -0.000 / -0.000 | 41.8 / 47.2 min | 0.905 / 0.850 | 1.483 / 1.320 | 0.34 / 0.18 % | passes / passes | 20 / 28 of 34 |

- With 48 steps both returns are higher than with 32 (0.933 / 0.929 against 0.909 / 0.916, gains of +0.024 / +0.013)
  and the training takes 41.8 / 47.2 min against 34.1 / 37.6 min.
- The row of 48 steps is each selected configuration's run on seed 0 (SuperTrack: the first of the three above;
  SuperMimic: the run of its two adopted changes together).
- On seeds 9-11 the two windows are run on the 34 clips and on all 40 ("Diagnostics"). On the 34 clips both returns
  are higher with 48 steps on each seed. On all 40 SuperTrack's return and success are higher with 48 steps on each
  seed, and SuperMimic's lower on each seed.

## Diagnostics

Reported only: no selected option follows from these runs ([README](README.md), "Diagnostics"); the top of the page,
"Tuning" and "Findings" cite them beside the results, not as results. Each is one change of a selected configuration.
They share their seeds with the results (9, 10, 11) or the tuning (0), and all but the window's are single runs, so they
show what these runs did and not why. SuperTrack / SuperMimic.

**The imagined window on the 34 clips:** the selected configurations with `--horizon 32`, seeds 9-11, beside the runs
of "34 clips" (48 steps). This diagnostic was fixed after this round's results and before its own runs, so that both
windows are reported on the same seeds. The steps at a limit with the reference's in brackets.

|  | `--horizon` | seed | return | success | clips with a failed rollout | clips with no successful rollout | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s | return's change, last 2,000 iterations | jerk × | share above 5 Hz × | steps at a limit | check | training |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperTrack | 32 | 9 | 0.906 | 0.933 | 3 | `walk3_subject4` | 17.2 mm | 134 mm | 2.16° | 0.659 / 0.103 | -0.000 | 0.909 | 1.484 | 0.33 % (0.48 %) | passes | 32.7 min |
| SuperTrack | 32 | 10 | 0.909 | 0.923 | 4 | `walk3_subject4` | 18.1 mm | 136 mm | 2.20° | 0.640 / 0.085 | -0.000 | 0.907 | 1.495 | 0.34 % (0.48 %) | passes | 31.1 min |
| SuperTrack | 32 | 11 | 0.904 | 0.911 | 4 | `jumps1_subject2`, `walk3_subject3`, `walk3_subject4` | 17.7 mm | 139 mm | 2.18° | 0.638 / 0.081 | -0.002 | 0.912 | 1.495 | 0.34 % (0.42 %) | passes | 31.3 min |
| SuperTrack | 48 | 9 | 0.927 | 0.959 | 2 | `walk3_subject4` | 16.4 mm | 60 mm | 2.07° | 0.674 / 0.061 | +0.000 | 0.906 | 1.479 | 0.36 % (0.48 %) | passes | 41.6 min |
| SuperTrack | 48 | 10 | 0.933 | 0.994 | 1 |  | 15.7 mm | 56 mm | 2.05° | 0.653 / 0.051 | +0.001 | 0.907 | 1.489 | 0.34 % (0.48 %) | passes | 43.3 min |
| SuperTrack | 48 | 11 | 0.928 | 0.953 | 3 | `walk3_subject4` | 15.9 mm | 56 mm | 2.07° | 0.691 / 0.105 | -0.001 | 0.908 | 1.495 | 0.35 % (0.48 %) | passes | 43.6 min |
| SuperMimic | 32 | 9 | 0.919 | 0.994 | 1 |  | 26.4 mm | 52 mm | 4.19° | 0.581 / 0.032 | +0.007 | 0.870 | 1.369 | 0.23 % (0.48 %) | passes | 35.0 min |
| SuperMimic | 32 | 10 | 0.916 | 0.961 | 2 | `walk3_subject4` | 26.2 mm | 53 mm | 4.44° | 0.615 / 0.029 | +0.000 | 0.864 | 1.346 | 0.23 % (0.47 %) | passes | 35.2 min |
| SuperMimic | 32 | 11 | 0.920 | 0.971 | 1 | `walk3_subject4` | 25.2 mm | 50 mm | 4.15° | 0.546 / 0.030 | +0.004 | 0.862 | 1.341 | 0.21 % (0.48 %) | passes | 35.8 min |
| SuperMimic | 48 | 9 | 0.931 | 1.000 | 1 |  | 22.5 mm | 46 mm | 3.70° | 0.621 / 0.065 | +0.003 | 0.854 | 1.334 | 0.18 % (0.49 %) | passes | 49.1 min |
| SuperMimic | 48 | 10 | 0.928 | 0.973 | 1 |  | 23.5 mm | 46 mm | 4.13° | 0.567 / 0.019 | -0.000 | 0.855 | 1.333 | 0.19 % (0.48 %) | passes | 46.1 min |
| SuperMimic | 48 | 11 | 0.927 | 0.954 | 2 | `walk3_subject4` | 22.6 mm | 43 mm | 4.06° | 0.568 / 0.018 | -0.001 | 0.852 | 1.306 | 0.17 % (0.48 %) | passes | 48.2 min |

|  | `--horizon` | return | success | clips with a failed rollout | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s | training |
|---|---|---|---|---|---|---|---|---|---|
| SuperTrack | 32 | 0.907 ± 0.002 | 0.922 ± 0.011 | 3.7 ± 0.6 | 17.7 ± 0.4 mm | 136 ± 3 mm | 2.18 ± 0.02° | 0.646 ± 0.011 / 0.090 ± 0.012 | 31.7 ± 0.9 min |
| SuperTrack | 48 | 0.929 ± 0.003 | 0.969 ± 0.022 | 2.0 ± 1.0 | 16.0 ± 0.4 mm | 58 ± 2 mm | 2.06 ± 0.01° | 0.673 ± 0.019 / 0.072 ± 0.029 | 42.8 ± 1.1 min |
| SuperMimic | 32 | 0.919 ± 0.002 | 0.975 ± 0.017 | 1.3 ± 0.6 | 26.0 ± 0.7 mm | 52 ± 2 mm | 4.26 ± 0.16° | 0.581 ± 0.034 / 0.031 ± 0.001 | 35.3 ± 0.4 min |
| SuperMimic | 48 | 0.929 ± 0.002 | 0.975 ± 0.023 | 1.3 ± 0.6 | 22.9 ± 0.5 mm | 45 ± 2 mm | 3.96 ± 0.23° | 0.585 ± 0.031 / 0.034 ± 0.027 | 47.8 ± 1.5 min |

- **SuperTrack:** with 48 steps the return is 0.929 ± 0.003 against 0.907 ± 0.002 with 32 and the success 0.969 ±
  0.022 against 0.922 ± 0.011, both higher on each seed. The pelvis is within 58 ± 2 mm of the reference's against
  136 ± 3 mm, and the tracked bodies about the pelvis within 16.0 ± 0.4 mm against 17.7 ± 0.4 mm.
- **SuperMimic:** with 48 steps the return is 0.929 ± 0.002 against 0.919 ± 0.002 with 32, higher on each seed. The
  success is 0.975 ± 0.023 against 0.975 ± 0.017 (by seed 1.000, 0.973, 0.954 against 0.994, 0.961, 0.971: higher on
  two seeds, lower on one). The tracked bodies about the pelvis are within 22.9 ± 0.5 mm against 26.0 ± 0.7 mm.
- **Beside the round with 32 steps** (seeds 6-8, "Earlier runs"): its return was 0.908 ± 0.002 / 0.920 ± 0.002 and its
  success 0.925 ± 0.007 / 0.979 ± 0.017; these runs with 32 steps give 0.907 ± 0.002 / 0.919 ± 0.002 and 0.922 ± 0.011
  / 0.975 ± 0.017.
- **Training time:** 31.7 ± 0.9 / 35.3 ± 0.4 min with 32 steps, 42.8 ± 1.1 / 47.8 ± 1.5 min with 48.
- Every one of the six runs with 32 steps passes the motion check and changes by less than 0.01 between 14,000 and
  16,000 iterations (at most +0.007).
- On all 40 clips (next) the two windows differ otherwise: with 48 steps SuperTrack's return is 0.907 ± 0.005 against
  0.832 ± 0.005 with 32 and its success 0.956 ± 0.019 against 0.820 ± 0.017, both higher on each seed; SuperMimic's
  return is 0.881 ± 0.014 against 0.895 ± 0.008 and its success 0.932 ± 0.033 against 0.989 ± 0.012, both lower on each
  seed.

**The imagined window on all 40 clips:** the selected configurations with `--horizon 32`, seeds 9-11, beside the runs
of "All 40 clips" (48 steps). The six `fallAndGetUp` clips in the order of "All 40 clips".

|  | `--horizon` | seed | return | success | `fallAndGetUp`: success | its six clips, % | other 34: return | success | return's change, last 2,000 iterations | motion check | training |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperTrack | 32 | 9 | 0.837 | 0.828 | 0.333 | 0, 0, 100, 0, 0, 100 | 0.896 | 0.915 | +0.005 | passes | 33.3 min |
| SuperTrack | 32 | 10 | 0.827 | 0.801 | 0.336 | 100, 0, 0, 2, 0, 100 | 0.892 | 0.883 | -0.010 | passes | 33.4 min |
| SuperTrack | 32 | 11 | 0.830 | 0.832 | 0.323 | 0, 44, 50, 0, 0, 100 | 0.896 | 0.921 | -0.002 | passes | 34.0 min |
| SuperTrack | 48 | 9 | 0.912 | 0.977 | 0.995 | 100, 100, 100, 98, 98, 100 | 0.923 | 0.974 | +0.002 | passes | 41.8 min |
| SuperTrack | 48 | 10 | 0.902 | 0.941 | 0.831 | 100, 100, 100, 98, 0, 100 | 0.923 | 0.960 | +0.000 | passes | 43.4 min |
| SuperTrack | 48 | 11 | 0.906 | 0.950 | 0.880 | 100, 36, 100, 92, 100, 100 | 0.922 | 0.962 | +0.005 | passes | 42.9 min |
| SuperMimic | 32 | 9 | 0.898 | 0.995 | 0.982 | 100, 98, 98, 100, 92, 100 | 0.911 | 0.998 | +0.001 | passes | 37.2 min |
| SuperMimic | 32 | 10 | 0.886 | 0.975 | 0.833 | 100, 100, 100, 100, 0, 100 | 0.914 | 1.000 | -0.001 | passes | 37.3 min |
| SuperMimic | 32 | 11 | 0.902 | 0.996 | 1.000 | 100, 100, 100, 100, 100, 100 | 0.912 | 0.995 | +0.002 | passes | 35.2 min |
| SuperMimic | 48 | 9 | 0.894 | 0.960 | 0.990 | 100, 98, 95, 100, 100, 100 | 0.901 | 0.955 | +0.016 | passes | 49.3 min |
| SuperMimic | 48 | 10 | 0.865 | 0.896 | 0.492 | 0, 0, 100, 95, 0, 100 | 0.903 | 0.968 | +0.000 | passes | 49.1 min |
| SuperMimic | 48 | 11 | 0.883 | 0.940 | 0.833 | 100, 0, 100, 100, 100, 100 | 0.904 | 0.959 | +0.001 | passes | 48.2 min |

|  | `--horizon` | return | success | `fallAndGetUp`: success | other 34: return | success | training |
|---|---|---|---|---|---|---|---|
| SuperTrack | 32 | 0.832 ± 0.005 | 0.820 ± 0.017 | 0.331 ± 0.007 | 0.895 ± 0.002 | 0.907 ± 0.021 | 33.6 ± 0.4 min |
| SuperTrack | 48 | 0.907 ± 0.005 | 0.956 ± 0.019 | 0.902 ± 0.084 | 0.923 ± 0.000 | 0.966 ± 0.008 | 42.7 ± 0.8 min |
| SuperMimic | 32 | 0.895 ± 0.008 | 0.989 ± 0.012 | 0.938 ± 0.091 | 0.912 ± 0.001 | 0.998 ± 0.003 | 36.6 ± 1.2 min |
| SuperMimic | 48 | 0.881 ± 0.014 | 0.932 ± 0.033 | 0.772 ± 0.254 | 0.903 ± 0.001 | 0.961 ± 0.007 | 48.9 ± 0.6 min |

- **SuperTrack:** with 48 steps the return is 0.907 ± 0.005 against 0.832 ± 0.005 with 32 and the success 0.956 ±
  0.019 against 0.820 ± 0.017, higher on each seed. It completes 90 % of the six `fallAndGetUp` clips' rollouts against
  33 %, and on the other 34 clips the success is 0.966 ± 0.008 against 0.907 ± 0.021.
- **SuperMimic:** with 48 steps the return is 0.881 ± 0.014 against 0.895 ± 0.008 with 32 and the success 0.932 ±
  0.033 against 0.989 ± 0.012, lower on each seed. It completes 77 % of the six clips' rollouts against 94 % (by seed
  0.990, 0.492, 0.833 against 0.982, 0.833, 1.000), and on the other 34 clips the return is 0.903 ± 0.001 against
  0.912 ± 0.001 and the success 0.961 ± 0.007 against 0.998 ± 0.003: with 48 steps no rollout of `dance2_subject4`
  completes on any seed, with 32 every one.
- **Both:** the mean of the two algorithms' returns is 0.894 with 48 steps and 0.863 with 32, and of their successes
  0.944 and 0.904. The window of 48 steps, set for both on the runs of the round before, is on all 40 clips the better
  of the two for SuperTrack and the worse for SuperMimic; on the 34 clips (seed 0, "Tuning") both returns are higher
  with it.
- **Training time:** 42.7 ± 0.8 / 48.9 ± 0.6 min with 48 steps, 33.6 ± 0.4 / 36.6 ± 1.2 min with 32.
- Every one of the twelve runs passes the motion check; the run of SuperTrack with 32 steps on seed 10 changes by
  0.0098 (shown as -0.010) between 14,000 and 16,000 iterations and SuperMimic's with 48 on seed 9 by +0.016, the
  others by at most 0.005.

**Twice the budget** (all 40 clips, seed 9): `--iterations 32000 --lr_decay_iters 32000` beside the run of "All 40
clips".

|  | iterations | return | success | `fallAndGetUp`: success | its six clips, % | other 34: return | success | return's change, last 2,000 iterations | motion check | training |
|---|---|---|---|---|---|---|---|---|---|---|
| SuperTrack | 16,000 | 0.912 | 0.977 | 0.995 | 100, 100, 100, 98, 98, 100 | 0.923 | 0.974 | +0.002 | passes | 41.8 min |
| SuperTrack | 32,000 | 0.922 | 0.992 | 1.000 | 100, 100, 100, 100, 100, 100 | 0.931 | 0.990 | +0.000 | passes | 79.8 min |
| SuperMimic | 16,000 | 0.894 | 0.960 | 0.990 | 100, 98, 95, 100, 100, 100 | 0.901 | 0.955 | +0.016 | passes | 49.3 min |
| SuperMimic | 32,000 | 0.922 | 0.989 | 1.000 | 100, 100, 100, 100, 100, 100 | 0.930 | 0.988 | -0.001 | passes | 90.4 min |

- With 32,000 iterations both algorithms complete all 64 rollouts of each of the six `fallAndGetUp` clips. The return
  is 0.922 / 0.922 against 0.912 / 0.894 and the success 0.992 / 0.989 against 0.977 / 0.960; on the other 34 clips the
  return is 0.931 / 0.930 and the success 0.990 / 0.988.
- Over their last 2,000 iterations the two runs change by +0.000 / -0.001. The training takes 79.8 / 90.4 min.
- One seed: on seed 9 the runs with 16,000 iterations already complete 99.5 % / 99.0 % of the six clips' rollouts, so
  these runs do not show what twice the budget does on seeds 10 and 11, where a clip has no completed rollout.

**SuperTrack with the library G1's loss terms** (`--st_terms g1 --st_balance_w 2` in place of `--st_task_weights`: the
errors of all bodies' features about the root and of the root in the world, each term calibrated to the same size, as
in the library's G1 training, `ndm_gym/algos/supertrack.py`; the two penalty terms at the reward's ratio to its
tracking weights):

| clips, seed | SuperTrack's loss terms | return | success | `fallAndGetUp`: success | its six clips, % | MPJPE (pelvis) | pelvis | joints | return's change, 14,000 to 16,000 | motion check | training |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 34, seed 0 | the selected configuration's (`--st_task_weights`) | 0.933 | 0.982 | - | - | 15.7 mm | 54 mm | 2.05° | -0.000 | passes | 41.8 min |
| 34, seed 0 | the selected configuration's (`--st_task_weights`), run 2 | 0.932 | 0.999 | - | - | 15.5 mm | 54 mm | 2.06° | +0.002 | passes | 41.4 min |
| 34, seed 0 | the selected configuration's (`--st_task_weights`), run 3 | 0.933 | 1.000 | - | - | 15.5 mm | 57 mm | 2.04° | +0.000 | passes | 41.1 min |
| 34, seed 0 | the library G1's (`--st_terms g1 --st_balance_w 2`) | 0.894 | 1.000 | - | - | 18.6 mm | 238 mm | 1.48° | +0.000 | passes | 55.9 min |
| all 40, seed 9 | the selected configuration's (`--st_task_weights`) | 0.912 | 0.977 | 0.995 | 100, 100, 100, 98, 98, 100 | 19.4 mm | 85 mm | 2.31° | +0.002 | passes | 41.8 min |
| all 40, seed 9 | the library G1's (`--st_terms g1 --st_balance_w 2`) | 0.861 | 0.989 | 0.979 | 100, 92, 100, 97, 98, 100 | 23.9 mm | 367 mm | 1.67° | +0.003 | passes | 56.1 min |

- **Return and success:** on the 34 clips (seed 0) the return is 0.894 against 0.932 to 0.933 with the selected
  configuration's terms (its three runs) and the success 1.000 against 0.982 to 1.000; on all 40 clips (seed 9) 0.861
  against 0.912 and 0.989 against 0.977, with 98 % against 99.5 % of the six `fallAndGetUp` clips' rollouts completed.
- **Errors:** the joints are closer to the reference's (1.48° against 2.04 to 2.06°; on all 40 clips 1.67° against
  2.31°) and the pelvis farther from it (238 mm against 54 to 57 mm; 367 mm against 85 mm); the tracked bodies about
  the pelvis are within 18.6 mm against 15.5 to 15.7 mm (23.9 mm against 19.4 mm).
- **Motion check:** both runs pass it, with the two penalty terms in the loss: the jerk is 0.98 / 1.02 times the
  reference's (34 clips / all 40), the share above 5 Hz 1.86 / 1.91 times and the joints at a limit in 0.28 / 0.39 %
  of the steps (the reference: 0.49 / 0.77 %); 14 of the 34 and 13 of the 40 clips are within the three bounds by
  themselves, against 19 or 20 of the 34 and 18 of the 40 with the selected configuration's terms. In the round
  before, with a window of 32 steps, the runs with these terms and the two penalty terms pass the check and the runs
  without the penalty terms fail it, one run each on the 34 and on all 40 clips ("Earlier runs").
- **Training time:** 55.9 / 56.1 min against 41.1 to 41.8 / 41.8 min.

**Where the `fallAndGetUp` rollouts end** (the unperturbed rollout of each clip, which the motion check uses; the
termination's bounds are 0.25 m in the pelvis' height and 0.8 in its tilt, both against the reference's):

- **48 steps, 16,000 iterations** (the runs of "All 40 clips"; six clips, three seeds): 16 / 13 of the 18 unperturbed
  rollouts complete. SuperTrack's other two end at 84.7 s of `fallAndGetUp2_subject3` (seed 10) and at 123.2 s of
  `fallAndGetUp1_subject4` (seed 11). SuperMimic's other five end at 144.0 s of `fallAndGetUp1_subject1`, 76.4 s of
  `fallAndGetUp1_subject4` and 41.8 s of `fallAndGetUp2_subject3` (seed 10), at 60.0 s of `fallAndGetUp1_subject4`
  (seed 11), and at 165.0 s of the 168 s of `fallAndGetUp1_subject5` (seed 9, where 95 % of the 64 perturbed rollouts
  complete). In four of the seven the robot's pelvis is 0.25 to 0.30 m below the reference's, which is rising from the
  floor; in the other three it is tilted by 0.80 to 0.83 from it. In the five clips without a completed rollout the
  64 perturbed rollouts end within 0.1 s of the unperturbed one, in the mean.
- **32 steps:** SuperTrack's unperturbed rollouts complete in 2 of the 6 clips on each seed; SuperMimic's in 17 of the
  18, the other ending at 41.8 s of `fallAndGetUp2_subject3` (seed 10).
- **Times that recur:** rollouts end at 41.8 s of `fallAndGetUp2_subject3` for SuperMimic with 48 and with 32 steps
  (seed 10), for SuperTrack with 32 steps (seed 11; at 42.0 s on seed 10) and for SuperTrack with 32 steps in the
  round before (seed 6): the reference's pelvis is at 0.51 m, from 0.42 m a second before, and the robot's at 0.26 m.
  SuperTrack's rollouts of that clip also end at 84.7 s with 48 steps (seed 10) and at 84.4 s with 32 (seed 9).
  SuperMimic's rollouts of `fallAndGetUp1_subject4` end at 76.4 s here (seed 10) and at 76.0 s in the round before
  (seed 6, with 48 steps and with twice the budget).
- **Twice the budget, and the library G1's loss terms** (seed 9): all six unperturbed rollouts complete in each of
  the three runs.

## Earlier runs

The results of the selected configurations use none of the runs of this section; the table of the two windows at the
top and "Diagnostics" cite the round with 32 steps beside them, and the window of 48 steps was set on that round's runs
("Its diagnostics"). SuperTrack / SuperMimic.

### The round with a window of 32 steps

16,000 iterations, 64 rollouts per clip, each run on its own H200; the results on seeds 6-8, the tuning on seeds 0-2,
under the rules of "Tuning" above. The configurations are the selected ones with `--horizon 32` (the library G1's on
LAFAN1) in place of 48: that round's tuning selected the same options as this one's (`--lr 8e-4` and HOI's optimizer
options for both, no change of SuperTrack's own options, `--gamma 0.99 --bptt_decay 1.0` for SuperMimic).

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 34.0 | 177 mm | 90.2 mm | 195 mm | 3.36° | |
| SuperTrack | 6, 7, 8 | 0.908 ± 0.002 | 0.925 ± 0.007 | 3.3 ± 0.6 | 147 ± 5 mm | 18.8 ± 0.2 mm | 141 ± 5 mm | 2.21 ± 0.01° | 0.673 ± 0.004 / 0.137 ± 0.055 |
| SuperMimic | 6, 7, 8 | 0.920 ± 0.002 | 0.979 ± 0.017 | 1.7 ± 1.2 | 60 ± 0 mm | 26.1 ± 0.9 mm | 52 ± 1 mm | 4.20 ± 0.21° | 0.594 ± 0.043 / 0.033 ± 0.007 |

|  | seed | return | success | clips with a failed rollout | clips with no successful rollout |
|---|---|---|---|---|---|
| SuperTrack | 6 | 0.908 | 0.932 | 3 | `walk3_subject3`, `walk3_subject4` |
| SuperTrack | 7 | 0.905 | 0.918 | 4 | `walk3_subject3`, `walk3_subject4` |
| SuperTrack | 8 | 0.910 | 0.925 | 3 | `walk3_subject4` |
| SuperMimic | 6 | 0.918 | 0.966 | 3 | `walk3_subject4` |
| SuperMimic | 7 | 0.920 | 0.973 | 1 |  |
| SuperMimic | 8 | 0.923 | 0.998 | 1 |  |

|  | seeds | jerk × | share above 5 Hz × | steps at a limit | of them new | foot slip (mm per step) | feet in contact | check |
|---|---|---|---|---|---|---|---|---|
| the reference (its frames of SuperTrack's rollouts) | | 1 | 1 | 0.44 ± 0.02 % |  | 5.45 ± 0.00 | 45.5 ± 0.1 % |  |
| SuperTrack | 6, 7, 8 | 0.908 ± 0.002 | 1.488 ± 0.005 | 0.35 ± 0.01 % | 0.23 ± 0.00 % | 1.24 ± 0.01 | 64.2 ± 0.1 % | 3 of 3 pass |
| SuperMimic | 6, 7, 8 | 0.871 ± 0.001 | 1.365 ± 0.009 | 0.22 ± 0.01 % | 0.12 ± 0.01 % | 1.18 ± 0.02 | 61.3 ± 0.2 % | 3 of 3 pass |

- **Subjects 1 to 4, and subject 5 held out:** return 0.908 ± 0.002 / 0.920 ± 0.005 and success 0.925 ± 0.005 / 0.979 ±
  0.037 on the 28 training clips; 0.765 ± 0.006 / 0.760 ± 0.076 and 0.793 ± 0.087 / 0.768 ± 0.082 on subject 5's six.
- **Training time and plateau:** 32.6 ± 0.9 / 35.7 ± 0.9 min; between 14,000 and 16,000 iterations the twelve runs on
  the 34 and the 28 clips change by less than 0.01 (at most 0.009), the two runs on all 40 clips (seed 6) by 0.019 /
  0.015.
- **Motion check:** every run of both algorithms passes it.

**Its tuning** (seed 0; 34 clips). The starting configurations are this round's with `--horizon 32`; each on seeds 0, 1
and 2, and on seed 0 twice more:

|  | seed | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training |
|---|---|---|---|---|---|---|
| SuperTrack | 0 | 0.859 | 0.884 | 5 | +0.030 | 33.0 min |
| SuperTrack | 0, second run | 0.862 | 0.908 | 6 | +0.011 | 31.1 min |
| SuperTrack | 0, third run | 0.861 | 0.898 | 11 | +0.009 | 31.4 min |
| SuperTrack | 1 | 0.848 | 0.876 | 8 | +0.001 | 33.0 min |
| SuperTrack | 2 | 0.849 | 0.850 | 11 | +0.002 | 30.9 min |
| SuperMimic | 0 | 0.755 | 0.738 | 18 | -0.001 | 35.5 min |
| SuperMimic | 0, second run | 0.749 | 0.727 | 20 | +0.012 | 35.6 min |
| SuperMimic | 0, third run | 0.764 | 0.741 | 16 | +0.007 | 35.5 min |
| SuperMimic | 1 | 0.750 | 0.715 | 19 | -0.003 | 37.3 min |
| SuperMimic | 2 | 0.750 | 0.736 | 20 | +0.007 | 34.7 min |

|  | seed | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|---|
| SuperTrack | 0 | 0.947 | 1.587 | 0.52 % (0.46 %) | fails | 6 of 34 |
| SuperTrack | 0, second run | 0.946 | 1.580 | 0.52 % (0.48 %) | fails | 6 of 34 |
| SuperTrack | 0, third run | 0.950 | 1.617 | 0.57 % (0.47 %) | fails | 6 of 34 |
| SuperTrack | 1 | 0.942 | 1.585 | 0.53 % (0.41 %) | fails | 5 of 34 |
| SuperTrack | 2 | 0.952 | 1.604 | 0.52 % (0.42 %) | fails | 5 of 34 |
| SuperMimic | 0 | 0.855 | 1.261 | 0.25 % (0.38 %) | passes | 23 of 34 |
| SuperMimic | 0, second run | 0.859 | 1.271 | 0.24 % (0.43 %) | passes | 21 of 34 |
| SuperMimic | 0, third run | 0.861 | 1.277 | 0.24 % (0.36 %) | passes | 24 of 34 |
| SuperMimic | 1 | 0.865 | 1.289 | 0.24 % (0.36 %) | passes | 24 of 34 |
| SuperMimic | 2 | 0.859 | 1.274 | 0.25 % (0.40 %) | passes | 22 of 34 |

Shared options: the three runs of seed 0 have a mean return of 0.860 / 0.756 and a mean success of 0.897 / 0.735, with
d_return 0.014 and d_success 0.024; a change is adopted for both if the mean of the two return gains is at least 0.028,
neither return is more than 0.014 below its reference and neither success more than 0.049 below its reference.

| one change, both algorithms | return | its gain | mean gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|---|
| `--action_noise 0.1` | 0.864 / 0.715 | +0.003 / -0.041 | -0.019 | 0.904 / 0.658 | 8 / 20 | +0.008 / +0.008 | 33.1 / 35.0 min | no |
| `--action_noise 0.4` | 0.856 / 0.754 | -0.005 / -0.002 | -0.003 | 0.910 / 0.745 | 5 / 17 | +0.008 / +0.000 | 33.2 / 35.0 min | no |
| `--lr 2e-4` | 0.815 / 0.677 | -0.046 / -0.079 | -0.062 | 0.820 / 0.609 | 11 / 22 | +0.014 / +0.046 | 31.1 / 37.4 min | no |
| `--lr 8e-4` | 0.885 / 0.791 | +0.025 / +0.035 | +0.030 | 0.907 / 0.784 | 7 / 15 | +0.012 / +0.001 | 31.5 / 36.7 min | yes |
| `--pi_batch 2048` | 0.856 / 0.735 | -0.005 / -0.021 | -0.013 | 0.897 / 0.698 | 9 / 20 | +0.005 / -0.018 | 25.2 / 30.2 min | no |
| HOI's optimizer options | 0.896 / 0.801 | +0.035 / +0.045 | +0.040 | 0.925 / 0.795 | 6 / 16 | -0.000 / +0.004 | 31.2 / 35.8 min | yes |
| `--action_rate_w 0.25` | 0.859 / 0.772 | -0.002 / +0.015 | +0.007 | 0.907 / 0.749 | 9 / 18 | +0.006 / +0.000 | 31.4 / 35.1 min | no |
| `--action_rate_w 4` | 0.805 / 0.648 | -0.055 / -0.108 | -0.082 | 0.797 / 0.561 | 11 / 26 | -0.006 / +0.010 | 31.4 / 35.1 min | no |
| `--joint_limit_w 0.25` | 0.842 / 0.758 | -0.019 / +0.002 | -0.008 | 0.864 / 0.744 | 11 / 16 | +0.039 / +0.003 | 32.1 / 37.3 min | no |
| `--joint_limit_w 4` | 0.864 / 0.728 | +0.004 / -0.029 | -0.012 | 0.909 / 0.688 | 9 / 19 | +0.010 / +0.003 | 31.6 / 35.5 min | no |
| `--lr 8e-4` and HOI's optimizer options together | 0.911 / 0.809 | +0.051 / +0.053 | +0.052 | 0.939 / 0.813 | 4 / 14 | +0.001 / -0.004 | 32.2 / 35.3 min | selected |

| one change, both algorithms | jerk × | share above 5 Hz × | steps at a limit | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--action_noise 0.1` | 0.946 / 0.882 | 1.586 / 1.359 | 0.52 / 0.24 % | fails / passes | 5 / 20 of 34 |
| `--action_noise 0.4` | 0.946 / 0.860 | 1.585 / 1.289 | 0.54 / 0.28 % | fails / passes | 6 / 21 of 34 |
| `--lr 2e-4` | 0.979 / 0.911 | 1.666 / 1.400 | 0.61 / 0.33 % | fails / passes | 3 / 16 of 34 |
| `--lr 8e-4` | 0.928 / 0.835 | 1.530 / 1.222 | 0.46 / 0.19 % | fails / passes | 10 / 27 of 34 |
| `--pi_batch 2048` | 0.945 / 0.866 | 1.594 / 1.280 | 0.53 / 0.27 % | fails / passes | 4 / 19 of 34 |
| HOI's optimizer options | 0.920 / 0.810 | 1.519 / 1.166 | 0.39 / 0.18 % | passes / passes | 11 / 26 of 34 |
| `--action_rate_w 0.25` | 0.985 / 0.866 | 1.705 / 1.322 | 0.48 / 0.21 % | fails / passes | 8 / 24 of 34 |
| `--action_rate_w 4` | 0.944 / 0.888 | 1.568 / 1.293 | 0.58 / 0.34 % | fails / passes | 2 / 17 of 34 |
| `--joint_limit_w 0.25` | 0.951 / 0.870 | 1.590 / 1.277 | 1.01 / 0.70 % | fails / fails | 0 / 2 of 34 |
| `--joint_limit_w 4` | 0.948 / 0.870 | 1.610 / 1.297 | 0.17 / 0.09 % | passes / passes | 19 / 28 of 34 |
| `--lr 8e-4` and HOI's optimizer options together | 0.910 / 0.799 | 1.494 / 1.149 | 0.36 / 0.15 % | passes / passes | 18 / 27 of 34 |

The selected shared options, three runs on seed 0 (mean return 0.910 / 0.813, mean success 0.939 / 0.805; d_return
0.008, d_success 0.036):

|  | run | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training |
|---|---|---|---|---|---|---|
| SuperTrack | the run of both changes together | 0.911 | 0.939 | 4 | +0.001 | 32.2 min |
| SuperTrack | second run | 0.908 | 0.920 | 3 | +0.003 | 31.3 min |
| SuperTrack | third run | 0.911 | 0.957 | 4 | +0.005 | 31.2 min |
| SuperMimic | the run of both changes together | 0.809 | 0.813 | 14 | -0.004 | 35.3 min |
| SuperMimic | second run | 0.817 | 0.789 | 13 | +0.002 | 36.3 min |
| SuperMimic | third run | 0.811 | 0.812 | 13 | -0.005 | 36.2 min |

|  | run | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|---|
| SuperTrack | the run of both changes together | 0.910 | 1.494 | 0.36 % (0.47 %) | passes | 18 of 34 |
| SuperTrack | second run | 0.910 | 1.489 | 0.35 % (0.47 %) | passes | 18 of 34 |
| SuperTrack | third run | 0.916 | 1.501 | 0.35 % (0.48 %) | passes | 16 of 34 |
| SuperMimic | the run of both changes together | 0.799 | 1.149 | 0.15 % (0.46 %) | passes | 27 of 34 |
| SuperMimic | second run | 0.800 | 1.154 | 0.15 % (0.44 %) | passes | 28 of 34 |
| SuperMimic | third run | 0.803 | 1.154 | 0.15 % (0.46 %) | passes | 29 of 34 |

Own options: a change is adopted if its return is at least 0.020 above the reference and its success at most 0.073
below it.

| one change | return | its gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|
| `--st_fail_w 1` | 0.907 | -0.003 | 0.912 | 3 | -0.005 | 33.6 min | no |
| `--st_fail_w 4` | 0.906 | -0.004 | 0.971 | 4 | +0.001 | 33.2 min | no |
| `--st_imag_noise 0.1` | 0.904 | -0.006 | 0.933 | 4 | -0.004 | 33.2 min | no |
| `--st_imag_noise 0.4` | 0.906 | -0.005 | 0.957 | 2 | +0.001 | 33.2 min | no |
| `--st_reg 0.0025` | 0.909 | -0.001 | 0.912 | 3 | +0.008 | 33.1 min | no |
| `--st_reg 0.04` | 0.909 | -0.001 | 0.964 | 3 | +0.001 | 33.1 min | no |

| one change | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--st_fail_w 1` | 0.908 | 1.484 | 0.33 % (0.48 %) | passes | 17 of 34 |
| `--st_fail_w 4` | 0.920 | 1.516 | 0.37 % (0.48 %) | passes | 14 of 34 |
| `--st_imag_noise 0.1` | 0.919 | 1.497 | 0.34 % (0.48 %) | passes | 16 of 34 |
| `--st_imag_noise 0.4` | 0.915 | 1.547 | 0.52 % (0.43 %) | fails | 8 of 34 |
| `--st_reg 0.0025` | 0.905 | 1.478 | 0.34 % (0.44 %) | passes | 18 of 34 |
| `--st_reg 0.04` | 0.924 | 1.519 | 0.34 % (0.48 %) | passes | 16 of 34 |

| one change | return | its gain | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | adopted |
|---|---|---|---|---|---|---|---|
| `--gamma 0.9` | 0.068 | -0.744 | 0.001 | 34 | +0.003 | 37.0 min | no |
| `--gamma 0.99` | 0.909 | +0.096 | 0.963 | 5 | +0.000 | 37.0 min | yes |
| `--bptt_decay 0.9` | 0.584 | -0.228 | 0.452 | 30 | +0.015 | 35.2 min | no |
| `--bptt_decay 1.0` | 0.908 | +0.096 | 0.912 | 3 | +0.001 | 35.4 min | yes |
| `--lam 0.9` | 0.815 | +0.003 | 0.812 | 12 | +0.007 | 35.3 min | no |
| `--lam 1.0` | 0.806 | -0.007 | 0.793 | 14 | -0.007 | 35.0 min | no |
| `--gamma 0.99` and `--bptt_decay 1.0` together | 0.921 | +0.109 | 1.000 | 0 | +0.000 | 37.2 min | selected |

| one change | jerk × | share above 5 Hz × | steps at a limit (the reference's) | check | clips within the three bounds |
|---|---|---|---|---|---|
| `--gamma 0.9` | 1.481 | 3.118 | 0.08 % (0.09 %) | fails | 7 of 31 (31 clips: in 3 the rollout is too short to measure) |
| `--gamma 0.99` | 0.874 | 1.348 | 0.25 % (0.48 %) | passes | 24 of 34 |
| `--bptt_decay 0.9` | 0.906 | 1.379 | 0.20 % (0.35 %) | passes | 20 of 34 |
| `--bptt_decay 1.0` | 0.825 | 1.223 | 0.14 % (0.48 %) | passes | 29 of 34 |
| `--lam 0.9` | 0.800 | 1.146 | 0.15 % (0.46 %) | passes | 29 of 34 |
| `--lam 1.0` | 0.806 | 1.154 | 0.16 % (0.46 %) | passes | 26 of 34 |
| `--gamma 0.99` and `--bptt_decay 1.0` together | 0.865 | 1.347 | 0.22 % (0.49 %) | passes | 24 of 34 |

**Its runs with other windows** (seed 0, 34 clips; that round's two configurations with `--horizon 16` and `48`,
reported only):

| `--horizon` | return | success | clips with a failed rollout | return's change, 14,000 to 16,000 | training | jerk × | share above 5 Hz × | steps at a limit | check | clips within the three bounds |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.365 / 0.881 | 0.253 / 0.948 | 31 / 3 | -0.125 / -0.001 | 21.5 / 25.7 min | 1.381 / 0.956 | 2.669 / 1.584 | 0.40 / 0.41 % | fails / passes | 5 / 10 of 34 |
| 32 (that round's configurations) | 0.911 / 0.921 | 0.939 / 1.000 | 4 / 0 | +0.001 / +0.000 | 32.2 / 37.2 min | 0.910 / 0.865 | 1.494 / 1.347 | 0.36 / 0.22 % | passes / passes | 18 / 24 of 34 |
| 48 | 0.933 / 0.929 | 0.979 / 1.000 | 3 / 0 | +0.001 / -0.001 | 43.6 / 49.2 min | 0.905 / 0.850 | 1.489 / 1.300 | 0.33 / 0.18 % | passes / passes | 20 / 27 of 34 |

- With 48 steps both returns are higher than with 32 (gains of +0.022 / +0.008) and the training takes 43.6 / 49.2 min
  against 32.2 / 37.2 min.
- With 16 steps SuperTrack's return is 0.365: the 4-rollout return of its checkpoints is at most 0.499 (at 14,000
  iterations) and 0.374 at 16,000. SuperMimic's is 0.881.

**Its diagnostics** (reported only; each row one change of that round's configuration of its algorithm, one run). The
change of this round's window to 48 steps was decided on these runs and on the table above ([README](README.md), "The
imagined window").

| all 40 clips, seed 6 | return | success | `fallAndGetUp`: success | its six clips, % | other 34: return | success | MPJPE (pelvis) | pelvis | return's change, last 2,000 iterations | motion check | training |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SuperTrack, the configuration of seeds 6-8 (`--horizon 32`) | 0.825 | 0.823 | 0.312 | 0, 22, 66, 0, 0, 100 | 0.901 | 0.913 | 20.1 mm | 181 mm | +0.019 | passes | 33.4 min |
| SuperMimic, the configuration of seeds 6-8 (`--horizon 32`) | 0.902 | 0.998 | 0.990 | 100, 100, 98, 98, 97, 100 | 0.914 | 0.999 | 30.4 mm | 64 mm | +0.015 | passes | 35.0 min |
| SuperTrack, `--horizon 48` | 0.912 | 0.973 | 0.995 | 100, 100, 100, 100, 100, 97 | 0.923 | 0.970 | 19.1 mm | 85 mm | +0.018 | passes | 40.9 min |
| SuperMimic, `--horizon 48` | 0.904 | 0.975 | 0.833 | 100, 0, 100, 100, 100, 100 | 0.926 | 1.000 | 26.1 mm | 52 mm | +0.008 | passes | 46.9 min |
| SuperTrack, `--iterations 32000` | 0.877 | 0.933 | 0.826 | 100, 100, 92, 3, 100, 100 | 0.907 | 0.952 | 20.1 mm | 182 mm | -0.005 | passes | 60.9 min |
| SuperMimic, `--iterations 32000` | 0.903 | 0.975 | 0.833 | 100, 0, 100, 100, 100, 100 | 0.924 | 1.000 | 26.6 mm | 56 mm | -0.000 | passes | 68.3 min |
| SuperTrack, the library G1's loss terms | 0.757 | 0.831 | 0.266 | 0, 22, 52, 0, 0, 86 | 0.820 | 0.931 | 31.1 mm | 942 mm | -0.002 | passes | 41.8 min |
| SuperTrack, the library G1's loss terms without the two penalty terms | 0.592 | 0.885 | 0.464 | 72, 55, 61, 0, 0, 91 | 0.645 | 0.960 | 21.5 mm | 934 mm | -0.001 | fails | 42.0 min |

| 34 clips, seed 0 (SuperTrack) | return | success | MPJPE (pelvis) | pelvis | return's change, 14,000 to 16,000 | motion check | training |
|---|---|---|---|---|---|---|---|
| the configuration of seeds 6-8, first run | 0.911 | 0.939 | 18.1 mm | 138 mm | +0.001 | passes | 32.2 min |
| second run | 0.908 | 0.920 | 18.7 mm | 140 mm | +0.003 | passes | 31.3 min |
| third run | 0.911 | 0.957 | 18.5 mm | 139 mm | +0.005 | passes | 31.2 min |
| the library G1's loss terms | 0.834 | 0.965 | 24.8 mm | 664 mm | +0.001 | passes | 41.7 min |
| the library G1's loss terms without the two penalty terms | 0.680 | 0.973 | 15.2 mm | 499 mm | +0.001 | fails | 41.8 min |

- **The window:** with 48 steps SuperTrack completes 99.5 % of the six `fallAndGetUp` clips' rollouts, against 31 %
  with 32; SuperMimic 83 % against 99 %: none of the 64 rollouts of `fallAndGetUp1_subject4`, and all of the other
  five clips'. The 40-clip return is 0.912 / 0.904 against 0.825 / 0.902.
- **Twice the budget** (32 steps): SuperTrack completes 83 % of them (3 % of `fallAndGetUp2_subject2`'s) and
  SuperMimic 83 % (none of `fallAndGetUp1_subject4`'s, as with 48 steps). Both runs change by less than 0.01 over
  their last 2,000 iterations.
- **The library G1's loss terms** in SuperTrack's loss (the errors of all bodies' features about the root and of the
  root in the world, each term calibrated to the same size; `ndm_gym/algos/supertrack.py`) in place of the reward's
  weights over its kernels' widths: the return is lower on the 34 clips (0.834 against 0.908 to 0.911) and on all 40
  (0.757 against 0.825), the pelvis is 664 / 942 mm from the reference's against 138 to 140 / 181 mm, and the six
  clips' success is 27 % against 31 %. Without the two penalty terms the run fails the motion check.
- **Where the rollouts end** (the unperturbed rollout of each clip). With 32 steps the rollouts of SuperTrack's four
  clips below 50 % end while the reference rises from the floor, at 37.0, 78.9, 13.6 and 41.8 s of the clips: the
  robot's pelvis is 0.24 to 0.25 m below the reference's (the termination's bound: 0.25 m) and, in three of the four,
  tilted by 0.77 to 0.80 from it (the bound: 0.8); the falls and the phases on the floor before them are completed.
  In the three clips at 0 % the 64 perturbed rollouts end at the same time. SuperMimic's rollouts of
  `fallAndGetUp1_subject4` with 48 steps and with twice the budget end at 76.0 s, all 64 of them: the pelvis is at
  0.32 m against the reference's 0.57 m, one second after 0.67 to 0.69 m against 0.62 to 0.63 m. SuperTrack's rollout
  of the same clip with 32 steps ends at 78.9 s.

### The configurations before those

16,000 iterations, seeds 3-5, 64 rollouts per clip, each run on its own H200. They differ from the round with 32
steps in three things: SuperTrack's loss has no action-rate and no soft joint-limit term (SuperMimic's reward has
both); `--action_noise` is 0.1 / 0.3 (the Go2's values) in place of 0.2 for both; and `--lr` is 4e-4 in place of 8e-4.
HOI's optimizer options, `--horizon 32`, `--pi_batch 4096`, `--start_gamma 0.99` and SuperMimic's `--gamma 0.99
--bptt_decay 1.0` are the same.

|  | seeds | return | success | clips with a failed rollout | MPJPE (world) | MPJPE (pelvis) | pelvis | joints | success, push 1 / 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| reference's targets, open loop | | 0.004 | 0.000 | 34.0 | 177 mm | 90.2 mm | 195 mm | 3.36° | |
| SuperTrack | 3, 4, 5 | 0.831 ± 0.001 | 0.943 ± 0.010 | 5.3 ± 1.2 | 137 ± 3 mm | 15.8 ± 0.1 mm | 132 ± 3 mm | 1.83 ± 0.00° | 0.538 ± 0.010 / 0.057 ± 0.007 |
| SuperMimic | 3, 4, 5 | 0.905 ± 0.011 | 0.949 ± 0.012 | 2.3 ± 0.6 | 66 ± 3 mm | 27.8 ± 0.3 mm | 57 ± 3 mm | 4.51 ± 0.11° | 0.639 ± 0.013 / 0.046 ± 0.014 |

|  | seed | return | success | clips with a failed rollout | clips with no successful rollout |
|---|---|---|---|---|---|
| SuperTrack | 3 | 0.831 | 0.949 | 4 | `walk3_subject4` |
| SuperTrack | 4 | 0.831 | 0.932 | 6 | `jumps1_subject2`, `walk3_subject4` |
| SuperTrack | 5 | 0.832 | 0.949 | 6 | `walk3_subject4` |
| SuperMimic | 3 | 0.908 | 0.943 | 2 | `walk3_subject4` |
| SuperMimic | 4 | 0.893 | 0.940 | 3 | `dance2_subject4`, `jumps1_subject2` |
| SuperMimic | 5 | 0.915 | 0.962 | 2 | `jumps1_subject2` |

|  | seeds | jerk × | share above 5 Hz × | steps at a limit | of them new | foot slip (mm per step) | feet in contact | check |
|---|---|---|---|---|---|---|---|---|
| the reference (its frames of SuperTrack's rollouts) | | 1 | 1 | 0.48 ± 0.00 % |  | 5.46 ± 0.01 | 45.4 ± 0.0 % |  |
| SuperTrack | 3, 4, 5 | 1.081 ± 0.005 | 1.784 ± 0.012 | 1.40 ± 0.02 % | 1.03 ± 0.01 % | 1.30 ± 0.01 | 62.9 ± 0.1 % | 0 of 3 pass |
| SuperMimic | 3, 4, 5 | 0.880 ± 0.004 | 1.396 ± 0.018 | 0.28 ± 0.01 % | 0.18 ± 0.00 % | 1.17 ± 0.00 | 61.3 ± 0.2 % | 3 of 3 pass |

- **Motion check:** SuperTrack's three runs fail it on the joint limits (1.40 % of the steps against the reference's
  0.48 %; its hips' yaw joints, the left at its upper limit in 6.3 % of the steps and the right at its lower in 5.4 %);
  SuperMimic's three pass. Clip by clip SuperTrack has more steps at a limit than the reference in all 34 clips.
- **Subjects 1 to 4, and subject 5 held out:** return 0.833 ± 0.001 / 0.911 ± 0.004 and success 0.940 ± 0.016 / 0.978 ±
  0.037 on the 28 training clips; 0.633 ± 0.017 / 0.796 ± 0.029 and 0.653 ± 0.019 / 0.821 ± 0.037 on subject 5's six.
- **All 40 clips, seed 3:** return 0.747 / 0.861, success 0.834 / 0.934; on the six `fallAndGetUp` clips the success is
  0.281 / 0.750.
- **Training time and plateau:** 32.8 ± 0.5 / 36.8 ± 0.6 min; between 14,000 and 16,000 iterations every one of the 14
  runs changes by less than 0.01 (at most 0.008).

**Their tuning** (seeds 0-2; 34 clips, 16,000 iterations, 64 rollouts per clip). The starting configurations: `--horizon
32 --pi_batch 4096 --lr 4e-4 --start_gamma 0.99` with Adam and the Go2's values of each algorithm's own options,
`--action_noise` among them (`--st_fail_w 2 --st_imag_noise 0.2 --action_noise 0.1` / `--gamma 0.95 --bptt_decay 0.95
--action_noise 0.3`); SuperTrack's loss without the two penalty terms. Each on seeds 0, 1 and 2, and on seed 0 twice
more:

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

One round of ten runs per algorithm on seed 0, one change of its starting configuration per run. A change is adopted
if its return is at least 0.02 above its algorithm's reference (the mean of the three runs of seed 0: 0.791 / 0.761)
and its success at most 0.040 below it (0.882 / 0.747); the three runs span 0.009 / 0.004 in the return and 0.020 /
0.013 in the success.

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
  optimizer options alone, so that round's selected configuration has HOI's optimizer options only.
- **SuperMimic:** four changes are adopted, two of them values of one option (`--gamma 0.97` and `0.99`); the run of
  all adopted changes has 0.99, the one with the higher return. Its return of 0.893 is above the best single change's
  (0.850), so it is selected.
- **The two penalty terms in SuperTrack's loss:** the run with `--action_noise 0.1` of the round with 32 steps (its
  shared options' table) has exactly these SuperTrack starting options and the two terms at the task's weights (the
  saved options differ in `--action_rate_w 1 --joint_limit_w 1` only). On seed 0 its return is 0.864 and its success
  0.904, against 0.791 and 0.882 here (the mean of the three runs), above the bounds here (0.811 and 0.842).
- Between these starting configurations and those of the round with 32 steps SuperTrack's loss gains the two penalty
  terms and `--action_noise` goes from 0.1 / 0.3 to 0.2: on seed 0 the starting configurations' return is 0.791 /
  0.761 here and 0.860 / 0.756 there.

### Before the shared options were made equal

In the runs below SuperTrack's imagined window is 32 or 48 steps and SuperMimic's rollout 16 (`--horizon`),
SuperTrack's policy batch is 2048 and SuperMimic's 4096 unless stated, and the start sampling's discount is the
trainer's `--gamma` (0.99 with SuperTrack, SuperMimic's own with SuperMimic).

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
- In every run on all 40 clips of the two tables here no rollout of a `fallAndGetUp` clip completes, for either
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
  by up to 0.013 in the return and 0.050 in the success (the two reference configurations of "Tuning", 64 rollouts per
  clip). Two evaluations of one checkpoint with the same evaluation seed differ by up to 0.004 in the return and 0.011
  in the success (an RTX 6000 Ada, SuperMimic's seven 8,000-iteration runs of "Earlier runs", 64 rollouts per clip,
  evaluated twice); the 4-rollout and the 64-rollout evaluation of a last checkpoint differ by up to 0.001 and 0.012
  (the eighteen runs of the selected configurations), and two 4-rollout evaluations of one by up to 0.004 in the
  return (the same runs; up to 0.023 in the runs of "Tuning").
- **GPUs:** the runs of the selected configurations, of "Tuning" and of "Diagnostics" ran each as a job with one H200
  of its own, as did the 16,000-iteration runs of "Earlier runs". The 8,000-iteration runs of "Earlier runs" used an
  RTX 6000 Ada; some of them shared it with other jobs for part of their training, which changes how long they took
  and not what they computed, and no time is reported from them.
- **Runs:** every run of "Tuning", of "Diagnostics" and of the selected configurations finished at its first
  submission; none was repeated or left out. Each run's saved options (`args.json`) equal its planned command's, the
  two algorithms' runs of one row differ only in the options the trainer lists as an algorithm's own, and each
  single-change run differs from its reference configuration in the named option only.
- **The order of the tuning's stages:** the shared options are selected with both algorithms' own options at their
  starting values, and each algorithm's own options at the selected shared ones; the shared options were not tuned
  again at the selected own options. The window's 48 steps were set before both stages of this round, after the
  round with 32 steps was complete ("Earlier runs"), and not by the tuning's rule.
- **Not measured:** the times on an A100; a time to a target (no target was fixed before the runs); a mean over more
  than three seeds (the selected options with 32 steps ran on seven seeds of the 34 clips, each mean over three:
  return 0.908 ± 0.002 / 0.920 ± 0.002 on seeds 6-8, 0.907 ± 0.002 / 0.919 ± 0.002 on seeds 9-11, and single runs on
  seed 0); with the selected options, a window other than 32 and 48 steps, except 16 steps in the two runs on seed 0
  of "Earlier runs" (34 clips): no other window up to 48 steps (such as 24 or 40) and none above 48; a budget beyond
  16,000 iterations on the 34 clips; domain randomization, observation noise and anything on a robot.
- **The 34 clips** are chosen by name. The split by the reference's pelvis ("The clips that fail") changes no number of
  the other sections.
- **Seeds:** 0, 1 and 2 are the tuning's (the stages ran on seed 0); seeds 3 to 5 and 6 to 8 carried the results of
  the configurations before the selected ones ("Earlier runs"); the selected configurations are reported on seeds 9,
  10 and 11, which no earlier run used.
- **The 1 m/s and 2 m/s pushes** are in the same directions for both algorithms and all seeds (push seed 0).
- **The Go2 task's evaluation,** which shares its code with this task's, gives the same numbers before and after this
  task. The check: one Go2 checkpoint per algorithm, the last one of `python -m ndm_gym.train_quadruped --config
  go2-supertrack --seed 0 --log_dir <run>` (and `go2-supermimic`; all 65 clips) with the code before this task (main
  at `a79224b`), on one H200; then `python -m ndm_gym.evaluate_quadruped --ckpt <run>/last.pt --out <dir> --push 1 2`
  (evaluation seed 0 and push seed 0, the defaults) twice with the code before and twice with this task's. All four
  evaluations give the same success (0.9935 / 1.0000), the same failed clips (7 / 0) and the same failed clips under
  the pushes (52 and 61 / 30 and 60); the return (0.97204 / 0.98561) differs by at most 2e-6 and the trunk's error
  (13.00 / 12.10 mm) by less than 0.001 mm, between the two codes as between two evaluations with one. The checkpoints
  are not in this repository.
