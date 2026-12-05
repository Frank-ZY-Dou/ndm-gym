# Human-object interaction: results

SuperTrack and SuperMimic train one G1 policy per task on HDMI's 13 human-object interaction tasks, in a world model that also
predicts the contact forces; the policies run in the simulator ([the task](../../docs/tasks/hoi.md)).

## Setup

- **Tasks:** HDMI's 13 tasks with its observations, rewards, terminations and randomization, on Isaac Lab 3 with MuJoCo-Warp and
  multi-point contacts.
- **Runs:** both algorithms on every task with training seeds 6, 7 and 8: 78 runs, each on one H100 80GB, with the MLP world
  model. A run trains at most 9,000 iterations, with a checkpoint every 250, and stops at the first checkpoint whose success
  reaches 0.995 at evaluation seed 0. traverse_door trains all 9,000.
- **Result:** each run's best checkpoint by those evaluations (the highest success, then the largest share of the clip reached,
  then the later iteration), evaluated again with seed 1. The success and the keypoint error below are this evaluation's.
- **Evaluation:** as HDMI evaluates a policy: 2,048 environments, each episode from the clip's first frame, deterministic
  actions; the first episode of each environment is scored.
- **Measures:** success is the share of episodes that reach the end of their clip without a termination. The keypoint error is
  the mean over the 16 keypoints of the world-frame position error against the reference, averaged over the episode and the
  environments.
- **traverse_door:** its clip (1,463 frames) outlasts its 1,000-step episodes, so it cannot succeed. It is read as the share of
  episodes that reach the 1,000-step limit.
- **Statistics:** mean ± sample standard deviation over the three seeds; the difference of the means, SuperTrack minus
  SuperMimic, with its Welch 95% interval.
- **Code:** the runs' code computed SuperTrack's two keypoint position errors in the other order, so runs of this library's code
  match them only up to rounding.

## Results

| task | success ↑: SuperTrack | success ↑: SuperMimic | difference [95%] | keypoint error ↓ (mm): SuperTrack | keypoint error ↓ (mm): SuperMimic | difference (mm) [95%] |
|---|---|---|---|---|---|---|
| carry_and_place_bread_box | 1.0000 ± 0.0000 | 0.9997 ± 0.0003 | +0.0003 [-0.0004, +0.0010] | 39.6 ± 2.7 | 98.5 ± 16.0 | -59.0 [-97.3, -20.7] |
| carry_box_over_shoulder | 0.9966 ± 0.0022 | 0.9964 ± 0.0030 | +0.0002 [-0.0060, +0.0063] | 31.8 ± 0.7 | 85.3 ± 8.4 | -53.5 [-74.1, -32.9] |
| move_foam | 0.9998 ± 0.0003 | 0.9987 ± 0.0018 | +0.0011 [-0.0033, +0.0056] | 27.5 ± 0.4 | 68.7 ± 17.1 | -41.2 [-83.7, +1.3] |
| move_stool-climb | 0.9985 ± 0.0010 | 0.9966 ± 0.0018 | +0.0020 [-0.0017, +0.0056] | 38.7 ± 1.4 | 130.9 ± 2.3 | -92.3 [-97.0, -87.6] |
| move_suitcase | 0.9984 ± 0.0024 | 0.9987 ± 0.0018 | -0.0003 [-0.0053, +0.0047] | 78.4 ± 4.8 | 106.5 ± 11.3 | -28.1 [-52.1, -4.0] |
| open_door-feet | 0.9984 ± 0.0016 | 0.9976 ± 0.0022 | +0.0008 [-0.0038, +0.0054] | 26.8 ± 2.0 | 67.5 ± 17.6 | -40.7 [-83.6, +2.3] |
| open_foldchair-sit | 1.0000 ± 0.0000 | 0.9982 ± 0.0023 | +0.0018 [-0.0039, +0.0075] | 47.2 ± 0.9 | 109.6 ± 4.0 | -62.4 [-71.9, -52.9] |
| push_box | 0.9998 ± 0.0003 | 0.9989 ± 0.0020 | +0.0010 [-0.0038, +0.0057] | 48.8 ± 2.0 | 87.8 ± 24.7 | -39.0 [-99.7, +21.6] |
| push_door-hand | 0.9971 ± 0.0051 | 0.9994 ± 0.0007 | -0.0023 [-0.0145, +0.0100] | 42.6 ± 2.2 | 94.5 ± 12.6 | -51.9 [-82.1, -21.6] |
| roll_ball-hand | 0.9969 ± 0.0017 | 0.9964 ± 0.0010 | +0.0005 [-0.0030, +0.0040] | 55.8 ± 0.3 | 125.1 ± 22.8 | -69.3 [-126.0, -12.6] |
| topple_wood_board_and_cross | 0.9979 ± 0.0012 | 0.9971 ± 0.0030 | +0.0008 [-0.0055, +0.0072] | 49.9 ± 2.0 | 130.1 ± 3.8 | -80.2 [-88.0, -72.4] |
| truman | 0.9971 ± 0.0022 | 0.9951 ± 0.0037 | +0.0020 [-0.0056, +0.0095] | 54.4 ± 0.3 | 138.9 ± 17.3 | -84.5 [-127.4, -41.7] |
| traverse_door (episodes at the limit) | 0.9920 ± 0.0042 | 0.9795 ± 0.0110 | +0.0125 [-0.0114, +0.0364] | 87.0 ± 1.3 | 152.1 ± 26.4 | -65.1 [-130.3, +0.1] |

- **Success is level.** On the twelve tasks that can succeed, the mean success is 0.9984 (SuperTrack) and 0.9977 (SuperMimic),
  and all 12 intervals contain zero. On traverse_door, 0.9920 and 0.9795 of the episodes reach the limit,
  +0.0125 [-0.0114, +0.0364], an interval that also contains zero.
- **Keypoint error.** SuperTrack's configuration has the lower keypoint error on all 13 tasks. The interval excludes zero on 9 of
  the 12 tasks that can succeed; it contains zero on open_door-feet, push_box and move_foam, and on traverse_door
  (-65.1 [-130.3, +0.1] mm).

## Iterations to the target

The iteration of each run's first checkpoint whose success reaches 0.995 (evaluation seed 0, a checkpoint every 250
iterations). These are training iterations; this page compares no training time.

| task | SuperTrack, seeds 6 / 7 / 8 | SuperMimic, seeds 6 / 7 / 8 |
|---|---|---|
| carry_and_place_bread_box | 1,250 / 1,250 / 1,250 | 1,500 / 1,750 / 1,500 |
| carry_box_over_shoulder | 1,500 / 1,500 / 1,500 | 1,500 / 1,500 / 1,750 |
| move_foam | 1,500 / 1,500 / 1,500 | 2,000 / 1,500 / 1,750 |
| move_stool-climb | 3,500 / 2,000 / 2,250 | 3,500 / 2,500 / 2,750 |
| move_suitcase | 1,250 / 1,250 / 1,250 | 1,500 / 1,500 / 1,250 |
| open_door-feet | 1,500 / 1,750 / 1,750 | 1,750 / 2,250 / 2,250 |
| open_foldchair-sit | 1,250 / 1,250 / 1,250 | 1,250 / 1,250 / 1,250 |
| push_box | 1,250 / 1,250 / 1,250 | 1,750 / 1,500 / 1,500 |
| push_door-hand | 1,250 / 1,250 / 1,250 | 1,250 / 1,250 / 1,500 |
| roll_ball-hand | 9,000 / not reached / 9,000 | 4,250 / 1,750 / 4,500 |
| topple_wood_board_and_cross | 4,500 / 3,500 / 4,000 | 2,500 / 4,000 / 2,250 |
| truman | 7,500 / 5,750 / 7,000 | not reached / not reached / 6,250 |
| traverse_door | no target | no target |

SuperMimic's configuration reaches the target in fewer iterations on roll_ball-hand and topple_wood_board_and_cross.
SuperTrack's reaches it in fewer on eight of the other ten tasks (the three seeds' mean). On open_foldchair-sit every run reaches
it at 1,250. Three runs do not reach it: SuperMimic's seeds 6 and 7 on truman and SuperTrack's seed 7 on roll_ball-hand.

## Every seed

Each run's best checkpoint, evaluated with seed 1; on traverse_door, the share of episodes at the limit (the task has no
target).

| task | seed | success: SuperTrack | success: SuperMimic | keypoint error (mm): SuperTrack | keypoint error (mm): SuperMimic | to the target: SuperTrack | to the target: SuperMimic | best checkpoint: SuperTrack | best checkpoint: SuperMimic |
|---|---|---|---|---|---|---|---|---|---|
| carry_and_place_bread_box | 6 | 1.00000 | 0.99951 | 40.9 | 112.1 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 7 | 1.00000 | 0.99951 | 36.5 | 80.9 | 1,250 | 1,750 | 1,250 | 1,750 |
|  | 8 | 1.00000 | 1.00000 | 41.3 | 102.6 | 1,250 | 1,500 | 1,250 | 1,500 |
| carry_box_over_shoulder | 6 | 0.99707 | 0.99707 | 32.1 | 77.5 | 1,500 | 1,500 | 1,500 | 1,500 |
|  | 7 | 0.99414 | 0.99902 | 32.2 | 94.1 | 1,500 | 1,500 | 1,500 | 1,500 |
|  | 8 | 0.99854 | 0.99316 | 31.0 | 84.2 | 1,500 | 1,750 | 1,500 | 1,750 |
| move_foam | 6 | 0.99951 | 1.00000 | 27.8 | 54.8 | 1,500 | 2,000 | 1,500 | 2,000 |
|  | 7 | 1.00000 | 0.99658 | 27.1 | 87.8 | 1,500 | 1,500 | 1,500 | 1,500 |
|  | 8 | 1.00000 | 0.99951 | 27.5 | 63.4 | 1,500 | 1,750 | 1,500 | 1,750 |
| move_stool-climb | 6 | 0.99951 | 0.99609 | 38.2 | 132.9 | 3,500 | 3,500 | 3,500 | 3,500 |
|  | 7 | 0.99854 | 0.99512 | 40.2 | 128.4 | 2,000 | 2,500 | 2,000 | 2,500 |
|  | 8 | 0.99756 | 0.99854 | 37.6 | 131.5 | 2,250 | 2,750 | 2,250 | 2,750 |
| move_suitcase | 6 | 0.99951 | 1.00000 | 75.7 | 100.0 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 7 | 0.99561 | 0.99951 | 83.9 | 99.9 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 8 | 1.00000 | 0.99658 | 75.6 | 119.5 | 1,250 | 1,250 | 1,250 | 1,250 |
| open_door-feet | 6 | 0.99951 | 0.99561 | 29.0 | 85.1 | 1,500 | 1,750 | 1,500 | 1,750 |
|  | 7 | 0.99902 | 1.00000 | 26.4 | 67.5 | 1,750 | 2,250 | 1,750 | 2,250 |
|  | 8 | 0.99658 | 0.99707 | 25.1 | 49.9 | 1,750 | 2,250 | 1,750 | 2,250 |
| open_foldchair-sit | 6 | 1.00000 | 0.99902 | 47.3 | 109.0 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 7 | 1.00000 | 0.99561 | 48.0 | 105.9 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 8 | 1.00000 | 1.00000 | 46.3 | 113.9 | 1,250 | 1,250 | 1,250 | 1,250 |
| push_box | 6 | 1.00000 | 1.00000 | 46.6 | 62.9 | 1,250 | 1,750 | 1,250 | 1,750 |
|  | 7 | 1.00000 | 1.00000 | 49.1 | 88.3 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 8 | 0.99951 | 0.99658 | 50.6 | 112.2 | 1,250 | 1,500 | 1,250 | 1,500 |
| push_door-hand | 6 | 1.00000 | 0.99854 | 42.5 | 84.0 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 7 | 0.99121 | 1.00000 | 40.5 | 90.9 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 8 | 1.00000 | 0.99951 | 44.8 | 108.5 | 1,250 | 1,500 | 1,250 | 1,500 |
| roll_ball-hand | 6 | 0.99707 | 0.99609 | 55.6 | 130.9 | 9,000 | 4,250 | 9,000 | 4,250 |
|  | 7 | 0.99512 | 0.99561 | 55.6 | 144.4 | not reached | 1,750 | 8,500 | 1,750 |
|  | 8 | 0.99854 | 0.99756 | 56.1 | 99.9 | 9,000 | 4,500 | 9,000 | 4,500 |
| topple_wood_board_and_cross | 6 | 0.99902 | 0.99902 | 47.8 | 128.2 | 4,500 | 2,500 | 4,500 | 2,500 |
|  | 7 | 0.99658 | 0.99365 | 50.1 | 134.4 | 3,500 | 4,000 | 3,500 | 4,000 |
|  | 8 | 0.99805 | 0.99854 | 51.7 | 127.6 | 4,000 | 2,250 | 4,000 | 2,250 |
| truman | 6 | 0.99756 | 0.99170 | 54.1 | 150.8 | 7,500 | not reached | 7,500 | 9,000 |
|  | 7 | 0.99463 | 0.99463 | 54.7 | 146.8 | 5,750 | not reached | 5,750 | 6,250 |
|  | 8 | 0.99902 | 0.99902 | 54.3 | 119.1 | 7,000 | 6,250 | 7,000 | 6,250 |
| traverse_door | 6 | 0.9951 | 0.9854 | 86.4 | 144.2 | — | — | 8,500 | 8,000 |
|  | 7 | 0.9873 | 0.9863 | 88.5 | 181.5 | — | — | 7,750 | 8,750 |
|  | 8 | 0.9937 | 0.9668 | 86.1 | 130.6 | — | — | 9,000 | 8,250 |

## Configurations

The runs' options besides `--task` and `--seed`. `--config hoi-supertrack` and `--config hoi-supermimic` (`ndm_gym/configs.py`)
set each algorithm's options below; the tasks' additions go beside them, for example
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m ndm_gym.train_hoi --config hoi-supermimic --task traverse_door --rew_contact_w 8`.

- **Both algorithms:** `--priv_obs --lr 4e-4 --pi_lr_mult 2 --pi_opt muon --wm_opt muon --pi_ema 0.995 --lr_decay_by 1400
  --lr_decay_len 300 --fail_reset 0.3 --bin_fix --horizon 64 --reset_frame0 0.2 --wm_obj_rel_w 0.1 --sim_contact_manifold
  --iterations 9000 --ckpt_every 250 --last_every_min 10 --no_sync --fused_adam --update_graphs --graph_early --collect_graph
  --reset_masked --ckpt_light`.
- **SuperTrack:** `--algo supertrack --st_fail_w 2 --st_contact_force --st_imag_noise 0.2 --st_ref_replay 0.4 --st_fail_instant
  --st_vel_terms --st_fail_run_long --st_fail_contact_soft --st_task_weights --st_task_penalties --st_contact_w 2
  --sim_solid_props`. roll_ball-hand also `--st_contact_all`; traverse_door also `--st_contact_lead 32 --st_obj_w 4
  --st_obj_tail 64 --st_fail_contact_frc 5 --st_explore_shift 0.3 --st_explore_dir object`.
- **SuperMimic:** `--algo supermimic --action_noise 0.3 --gamma 0.995 --bptt_decay 0.95`. traverse_door also
  `--rew_contact_w 8`; topple_wood_board_and_cross also `--sim_solid_props`.

`--sim_solid_props` gives topple_wood_board_and_cross's two platforms depth and changes no other task, so both algorithms train
on the same scenes.

Memory and compile time at the first policy update (iteration 500), which takes `--pi_batch` (4,096) imagined rollouts of 64 steps:

- **The runs:** H100 80GB cards (81,559 MiB), SuperMimic's with PyTorch's allocator option
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **The earlier round:** 42 runs on A100 40GB cards of 40,960 MiB, both algorithms' traverse_door and topple_wood_board_and_cross
  among them, and 36 on cards of 39,936 MiB (SuperTrack's on seven tasks, SuperMimic's on five). In the 42, that update raised
  PyTorch's reserve from about 9 GB to 26-27 GB (SuperTrack) and 31-32 GB (SuperMimic).
- **Compile:** that update compiles first, with no log row meanwhile: 2.4-7.9 min on the A100 runs; with one compile thread
  (`TORCHINDUCTOR_COMPILE_THREADS=1`), 13-17 min.

## Selection

- **The last round before these runs:** one rule for both algorithms. Each candidate change ran with training seeds 0, 1 and 2 on
  H100 80GB GPUs, on truman and traverse_door (SuperMimic's last five also on roll_ball-hand and topple_wood_board_and_cross). It
  joined its configuration only if, against that configuration's three-seed means, no task's mean (traverse_door: the share at the
  limit) fell by more than 0.005 and either the mean keypoint error fell by 5 % or more or traverse_door's share rose by 0.01 or
  more. SuperTrack had
  one candidate (`--wm_batches 20`) and SuperMimic six (`--wm_batches 20`, `--critic_epochs 10`, `--critic_minibatches 8`,
  `--pi_ema 0.99`, `--lam 0.98`, `--wm_contact_feats`). None joined.
- **Before it:** a round of single changes for SuperMimic and a re-screen of both algorithms' settings, each change on training
  seed 0. Earlier rounds had tried more of SuperTrack's settings than SuperMimic's.
- **The exploration offset** (`--st_explore_shift 0.3 --st_explore_dir object`, an option of either algorithm's collection): in a
  quarter of the training environments the policy reads its robot displaced by a slowly varying offset (0.3 m RMS, at most 0.4 m)
  pointing away from the object, faded out around contact phases. Correcting for it, that robot steps towards the object, so the
  world model's data also hold states off the reference, such as a body in the door's way. By the same rule on six training seeds
  (3, 4, 5, 9, 10 and 11; H100 80GB), it joined SuperTrack's traverse_door configuration (0.9881 of the episodes at the limit,
  0.8209 without it) and not SuperMimic's (0.9929 against 0.9875, a rise under the rule's 0.01, with a 17.4 % higher keypoint
  error). It was not run on the other tasks. In development runs on A100 40GB GPUs (training seeds 0-2), the offset gave
  SuperTrack's traverse_door 0.9492, 0.9941 and 0.4111 at the limit, and SuperMimic's 0.9951, 0.9917 and 0.9883.

## An earlier round: training seeds 3-5, A100 40GB SXM4

The same configurations on training seeds 3, 4 and 5, each run on one A100 40GB SXM4, with the same stop, result checkpoint and
evaluation, except that SuperTrack's traverse_door configuration ran without the exploration offset. All 78 runs ended normally.

| task | success ↑: SuperTrack | success ↑: SuperMimic | difference [95%] | keypoint error ↓ (mm): SuperTrack | keypoint error ↓ (mm): SuperMimic | to the target, seeds 3 / 4 / 5: SuperTrack | to the target, seeds 3 / 4 / 5: SuperMimic |
|---|---|---|---|---|---|---|---|
| carry_and_place_bread_box | 1.0000 ± 0.0000 | 0.9972 ± 0.0018 | +0.0028 [-0.0018, +0.0074] | 42 ± 4 | 106 ± 18 | 1,250 / 1,250 / 1,250 | 1,500 / 1,500 / 1,500 |
| carry_box_over_shoulder | 0.9976 ± 0.0020 | 0.9969 ± 0.0003 | +0.0007 [-0.0043, +0.0056] | 29 ± 2 | 81 ± 12 | 1,500 / 2,000 / 1,750 | 1,500 / 1,500 / 2,000 |
| move_foam | 1.0000 ± 0.0000 | 0.9976 ± 0.0017 | +0.0024 [-0.0018, +0.0066] | 27 ± 1 | 69 ± 16 | 1,500 / 1,500 / 1,500 | 1,750 / 1,500 / 2,000 |
| move_stool-climb | 0.9966 ± 0.0030 | 0.9992 ± 0.0010 | -0.0026 [-0.0106, +0.0054] | 41 ± 3 | 128 ± 4 | 2,500 / 2,000 / 2,000 | 3,500 / 2,500 / 7,250 |
| move_suitcase | 0.9976 ± 0.0008 | 0.9969 ± 0.0030 | +0.0007 [-0.0071, +0.0084] | 82 ± 3 | 123 ± 10 | 1,250 / 1,250 / 1,250 | 1,250 / 1,500 / 1,250 |
| open_door-feet | 0.9966 ± 0.0030 | 0.9956 ± 0.0026 | +0.0010 [-0.0064, +0.0083] | 30 ± 6 | 83 ± 30 | 1,500 / 3,000 / 1,250 | 1,750 / 1,500 / 1,750 |
| open_foldchair-sit | 1.0000 ± 0.0000 | 0.9964 ± 0.0015 | +0.0036 [-0.0001, +0.0073] | 47 ± 1 | 114 ± 8 | 1,250 / 1,250 / 1,250 | 1,250 / 1,250 / 1,250 |
| push_box | 0.9995 ± 0.0005 | 0.9995 ± 0.0000 | +0.0000 [-0.0012, +0.0012] | 48 ± 6 | 80 ± 5 | 1,250 / 1,250 / 1,250 | 1,750 / 1,750 / 1,750 |
| push_door-hand | 0.9998 ± 0.0003 | 0.9976 ± 0.0034 | +0.0023 [-0.0062, +0.0108] | 42 ± 1 | 114 ± 13 | 1,250 / 1,250 / 1,250 | 1,250 / 1,000 / 1,500 |
| roll_ball-hand | 0.9950 ± 0.0006 | 0.9954 ± 0.0010 | -0.0005 [-0.0026, +0.0016] | 56 ± 1 | 136 ± 13 | not reached / 6,750 / not reached | 6,750 / 2,500 / 4,250 |
| topple_wood_board_and_cross | 0.9958 ± 0.0018 | 0.9959 ± 0.0042 | -0.0002 [-0.0115, +0.0111] | 48 ± 2 | 135 ± 6 | 4,000 / 4,500 / 3,250 | 2,250 / 2,250 / 2,500 |
| truman | 0.9961 ± 0.0027 | 0.9967 ± 0.0033 | -0.0007 [-0.0084, +0.0071] | 55 ± 1 | 137 ± 11 | 7,250 / 6,250 / 4,500 | not reached / 4,500 / 8,250 |
| traverse_door (episodes at the limit) | 0.8250 ± 0.0029 | 0.9857 ± 0.0031 | -0.1606 [-0.1684, -0.1528] | 86 ± 4 | 137 ± 9 | no target | no target |

- **Success:** on the twelve tasks that can succeed, 0.9979 (SuperTrack) and 0.9971 (SuperMimic), every interval containing zero.
- **traverse_door:** SuperTrack's configuration ran here without the exploration offset. 0.8250 of its episodes reached the limit,
  against SuperMimic's 0.9857, -0.1606 [-0.1684, -0.1528].
- **Keypoint error:** the tasks' means 27-86 mm (SuperTrack) and 69-137 mm (SuperMimic), SuperTrack's the lower on every task.
- **Iterations to the target:** by the three seeds' mean, SuperTrack's configuration reaches it in fewer on five tasks and
  SuperMimic's on three; two are level. On roll_ball-hand every SuperMimic run reaches the target and SuperTrack's seeds 3 and 5 do not; on truman
  every SuperTrack run reaches it and SuperMimic's seed 3 does not.

Every seed: each run's best checkpoint, evaluated with seed 1; on traverse_door, the share of episodes at the limit (the task has no
target).

| task | seed | success: SuperTrack | success: SuperMimic | keypoint error (mm): SuperTrack | keypoint error (mm): SuperMimic | to the target: SuperTrack | to the target: SuperMimic | best checkpoint: SuperTrack | best checkpoint: SuperMimic |
|---|---|---|---|---|---|---|---|---|---|
| carry_and_place_bread_box | 3 | 1.00000 | 0.99512 | 46.2 | 123.6 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 4 | 1.00000 | 0.99805 | 37.8 | 88.5 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 5 | 1.00000 | 0.99854 | 42.0 | 105.1 | 1,250 | 1,500 | 1,250 | 1,500 |
| carry_box_over_shoulder | 3 | 0.99951 | 0.99707 | 31.1 | 89.9 | 1,500 | 1,500 | 1,500 | 1,500 |
|  | 4 | 0.99756 | 0.99707 | 27.2 | 84.4 | 2,000 | 1,500 | 2,000 | 1,500 |
|  | 5 | 0.99561 | 0.99658 | 27.8 | 67.5 | 1,750 | 2,000 | 1,750 | 2,000 |
| move_foam | 3 | 1.00000 | 0.99854 | 26.1 | 62.8 | 1,500 | 1,750 | 1,500 | 1,750 |
|  | 4 | 1.00000 | 0.99561 | 27.7 | 86.7 | 1,500 | 1,500 | 1,500 | 1,500 |
|  | 5 | 1.00000 | 0.99854 | 27.2 | 56.9 | 1,500 | 2,000 | 1,500 | 2,000 |
| move_stool-climb | 3 | 0.99756 | 0.99951 | 41.6 | 122.9 | 2,500 | 3,500 | 2,500 | 3,500 |
|  | 4 | 0.99316 | 0.99805 | 43.1 | 128.5 | 2,000 | 2,500 | 2,000 | 2,500 |
|  | 5 | 0.99902 | 1.00000 | 37.1 | 131.3 | 2,000 | 7,250 | 2,000 | 7,250 |
| move_suitcase | 3 | 0.99658 | 0.99756 | 79.6 | 128.4 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 4 | 0.99805 | 0.99951 | 82.2 | 111.5 | 1,250 | 1,500 | 1,250 | 1,500 |
|  | 5 | 0.99805 | 0.99365 | 85.0 | 130.4 | 1,250 | 1,250 | 1,250 | 1,250 |
| open_door-feet | 3 | 0.99902 | 0.99268 | 28.5 | 56.8 | 1,500 | 1,750 | 1,500 | 1,750 |
|  | 4 | 0.99316 | 0.99756 | 24.9 | 115.5 | 3,000 | 1,500 | 3,000 | 1,500 |
|  | 5 | 0.99756 | 0.99658 | 35.9 | 76.5 | 1,250 | 1,750 | 1,250 | 1,750 |
| open_foldchair-sit | 3 | 1.00000 | 0.99805 | 46.5 | 113.6 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 4 | 1.00000 | 0.99609 | 48.9 | 121.9 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 5 | 1.00000 | 0.99512 | 46.9 | 105.1 | 1,250 | 1,250 | 1,250 | 1,250 |
| push_box | 3 | 1.00000 | 0.99951 | 44.4 | 78.3 | 1,250 | 1,750 | 1,250 | 1,750 |
|  | 4 | 0.99951 | 0.99951 | 54.9 | 75.6 | 1,250 | 1,750 | 1,250 | 1,750 |
|  | 5 | 0.99902 | 0.99951 | 44.9 | 85.4 | 1,250 | 1,750 | 1,250 | 1,750 |
| push_door-hand | 3 | 1.00000 | 0.99902 | 42.7 | 99.7 | 1,250 | 1,250 | 1,250 | 1,250 |
|  | 4 | 0.99951 | 0.99365 | 41.9 | 117.6 | 1,250 | 1,000 | 1,250 | 1,000 |
|  | 5 | 1.00000 | 1.00000 | 41.7 | 124.1 | 1,250 | 1,500 | 1,250 | 1,500 |
| roll_ball-hand | 3 | 0.99561 | 0.99658 | 56.1 | 125.9 | not reached | 6,750 | 9,000 | 6,750 |
|  | 4 | 0.99463 | 0.99512 | 57.4 | 150.4 | 6,750 | 2,500 | 6,750 | 2,500 |
|  | 5 | 0.99463 | 0.99463 | 55.7 | 132.9 | not reached | 4,250 | 8,500 | 4,250 |
| topple_wood_board_and_cross | 3 | 0.99658 | 0.99902 | 47.9 | 135.0 | 4,000 | 2,250 | 4,000 | 2,250 |
|  | 4 | 0.99707 | 0.99756 | 46.6 | 129.0 | 4,500 | 2,250 | 4,500 | 2,250 |
|  | 5 | 0.99365 | 0.99121 | 50.0 | 141.3 | 3,250 | 2,500 | 3,250 | 2,500 |
| truman | 3 | 0.99854 | 0.99951 | 55.6 | 146.4 | 7,250 | not reached | 7,250 | 7,000 |
|  | 4 | 0.99658 | 0.99756 | 55.6 | 140.3 | 6,250 | 4,500 | 6,250 | 4,500 |
|  | 5 | 0.99316 | 0.99316 | 53.8 | 125.4 | 4,500 | 8,250 | 4,500 | 8,250 |
| traverse_door | 3 | 0.8218 | 0.9844 | 84.5 | 133.7 | — | — | 7,500 | 8,750 |
|  | 4 | 0.8262 | 0.9893 | 83.3 | 147.3 | — | — | 8,250 | 9,000 |
|  | 5 | 0.8271 | 0.9834 | 90.9 | 129.9 | — | — | 8,250 | 8,250 |
