# Recommended settings

Each training task's best settings, as measured here, are named configurations (on the hands, and on two human-object interaction
tasks each, with options beside them); both methods are on offer for every task but
the cube reorientation, which has SuperMimic.

- `ndm-train --config NAME` runs one; `train_hoi`, `train_hand`, `train_muscles`, `train_quadrotor`, `train_quadruped`,
  `train_robomimic`, `train_animal` and `train_humanoid` take `--config` too;
  `train_door_full`, `train_adroit`, `train_wuji_reorientation` and the drawer and folding door's study take the options as given in their rows.
- Options given beside it take precedence.
- `--config list` prints the names with what each measured.
- "Transformer" in a row: the world model is a Transformer-based network structure
  (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196); `-rf` in configuration names).

The numbers beside the names are summaries. The full numbers with spreads are on the [leaderboard](leaderboard.md) and on each task's page.

## Humanoids

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **LAFAN1**, MLP world model | lowest pose error, highest return | `lafan1-supertrack-accurate`: root-relative MPJPE 10.8 mm, joint angle 2.10°, return 0.899 (3 h, A100 40GB SXM4, seeds 12-14) | `lafan1-supermimic-accurate`: 16.4 mm, 2.93°, return 0.913 (the same) |
| | fastest, one GPU | `lafan1-supertrack-fast`: return 0.82 in 4.13 min, root-relative MPJPE there 22.4 mm (A100 40GB SXM4) | `lafan1-supermimic-fast`: 3.52 min, 27.0 mm |
| | fastest, four GPUs | `lafan1-supertrack-fast-4gpu`: 1.47 min, 21.9 mm (four A100 40GB SXM4) | `lafan1-supermimic-fast-4gpu`: 1.42 min, 26.9 mm |
| **LAFAN1**, Transformer | lowest pose error, highest return | `lafan1-supertrack-rf-accurate`: root-relative MPJPE 11.4 mm, joint angle 2.09°, return 0.890 (3 h, A100 40GB SXM4, seeds 12-14) | `lafan1-supermimic-rf-accurate`: 17.4 mm, 3.19°, return 0.904 (the same) |
| **H1**, 34 LAFAN1 clips (`train_humanoid`; contributed runs on an H200, not re-verified on an A100) | 16,000 iterations | `h1-supertrack`: return 0.929, success 0.969, MPJPE about the pelvis 16.0 mm; 42.8 min (H200) | `h1-supermimic`: 0.929, 0.975, 22.9 mm; 47.8 min |
| **Two G1s**, MLP world model (add `--motion_dir`) | lowest pose error, highest return | `two-g1-supertrack`: MPJPE 46.2 / 14.1 mm, return 0.8925 (seeds 0-2, 9,396 iterations) | `two-g1-supermimic`: 45.3 / 16.0 mm, return 0.9055 (the same) |
| | fastest, one GPU | `two-g1-supertrack`: return 0.88 in 3.48 ± 0.49 min, root-relative MPJPE there 16.8 mm (seeds 0-3, A100 40GB SXM4) | `two-g1-supermimic`: 2.70 ± 0.27 min, 20.5 mm |
| | fastest, three GPUs (`--layout AWL`) | `two-g1-supertrack-3gpu`: 1.63 ± 0.15 min, 16.1 mm (seeds 0-2, three A100 40GB SXM4) | `two-g1-supermimic-3gpu`: 1.48 ± 0.16 min, 20.6 mm |
| **Two G1s**, Transformer | | `two-g1-supertrack-rf`: 0.894 ± 0.002, 47.2 / 14.7 mm (0.5 h, 4,373 iterations) | `two-g1-supermimic-rf`: 0.904 ± 0.001, 45.8 / 17.0 mm (0.5 h, 5,718 iterations) |
| **Two G1s holding hands**, seven dances, MLP world model (add `--motion_dir`, a clip joined by `tools/join_hands.py`) | highest hold share, lowest pose error (world frame) | `two-g1-hold-supertrack`: hold share 86.6 ± 5.5 † %, global MPJPE 133.4 ± 13.6 † mm (seeds 6-8, A100 80GB SXM4) | `two-g1-hold-supermimic`: 93.4 ± 1.1 † %, 156.5 ± 12.7 † mm (the same) |
| **Human-object interaction**, HDMI's 13 tasks (`train_hoi`, add `--task`; two tasks each take [more options](../benchmarks/hdmi_hoi/results.md#configurations)) | most accurate | `hoi-supertrack`: keypoint error 26.8-87.0 mm, mean success 0.9984 on the twelve tasks that can succeed (seeds 6-8, H100 80GB) | `hoi-supermimic`: 67.5-152.1 mm, 0.9977 (the same) |

**†** not final: runs in it reached the cap of 15,000 iterations before the stop rule stopped them.

## Muscles

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **Muscles**, MLP world model (`train_muscles`) | | `muscles-supertrack`: MPJPE 38.1 mm | `muscles-supermimic`: 65.6 mm |
| **Muscles**, Transformer | | `muscles-supertrack-rf`: MPJPE 34.9 mm | `muscles-supermimic-rf`: 60.2 mm |

## Hands

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **XHand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000`: object 2.9 / 1.6 / 2.3 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`: 3.6 / 2.2 / 3.8 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.7 / 0.8 / 1.3 min (mean 0.93, 18.4 it/s), object 2.5 mm; outside the motion check (its targets' change 2.01 times the reference's) | `hand-supermimic-fast --wm_batches 2 --target_rate_w 4 --sm_reuse_input`: 0.8 / 0.8 / 1.0 min (mean 0.86, 19.5 it/s), 3.5 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.5 / 0.6 / 0.8 min (mean 0.62, 39.4 it/s), object 2.2 mm; outside the motion check (2.03 times) | `hand-supermimic-fast --wm_batches 2 --target_rate_w 4 --sm_reuse_input`: 0.6 / 0.7 / 0.8 min (mean 0.69, 30.4 it/s), 3.4 mm |
| **Allegro hand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000`: object 2.6 / 1.5 / 2.6 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`: 3.7 / 3.3 / 3.7 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 1.0 / 1.0 / 3.2 min (mean 1.72, 17.8 it/s), object 2.0 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --sm_reuse_input`: 1.0 / 0.9 / 1.2 min (mean 1.02, 15.2 it/s), 3.3 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.6 / 0.6 / 1.5 min (mean 0.91, 39.6 it/s), object 2.1 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --sm_reuse_input`: 0.7 / 0.7 / 0.9 min (mean 0.76, 29.6 it/s), 3.2 mm |
| **Inspire hand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 20000`: object 2.5 / 1.4 / 2.8 mm | `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25`: 4.9 / 2.9 / 3.6 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --st_no_imag_r`: the target in 0.9 / 0.8 / 1.5 min (mean 1.04, 18.4 it/s), object 2.5 mm | `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 0.95 --iterations 6000 --ckpt_every 200 --sm_reuse_input`: 1.5 / 1.1 / 3.6 min (mean 2.09, 15.5 it/s), 3.9 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --st_no_imag_r`: the target in 0.7 / 0.5 / 0.8 min (mean 0.68, 39.8 it/s), object 2.5 mm | `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 1 --sm_reuse_input`: 0.9 / 0.7 / 2.2 min (8 of 9 runs, mean 1.40, 31.1 it/s), 3.7 mm |
| **Adroit door**, door and latch up to 0.3 rad open (`train_door_full --door-latch-offset 0.3`) | most accurate | `--method supertrack --residual-scale 0.2`: opened 99.3 %, return 8.165 | `--method supermimic`: 99.5 %, 7.927 |
| | time to the target, not engineered | `--method supertrack --lr 8e-4`: 99 % open in 35.5 min, the runs ending at 91.1 % | `--method supermimic`: 13.1 min, ending at 99.5 % |
| **Adroit Pen, Hammer, Relocate** (`train_adroit`; contributed runs on an L40S, not re-verified on an A100) | most accurate, Pen | `--method supertrack`: native final success 96.7 %, normalized tracking RMSE 0.0519 | `--method supermimic`: 79.4 %, 0.2380 |
| | most accurate, Hammer | `--method supertrack`: 100.0 %, 0.0485 | `--method supermimic --nail-tracking-std .001`: 73.0 %, 0.0762 |
| | most accurate, Relocate | `--method supertrack`: 100.0 %, 0.0508 | `--method supermimic`: 100.0 %, 0.2059 |
| **Wuji Hand 2 cube reorientation** (`train_wuji_reorientation`; contributed runs on an RTX 6000D, not re-verified on an A100) | most accurate | not measured | the defaults: five targets without a reset 96.83 %, official success 98.17 % |
| **Wuji piano** (`benchmarks/wuji_piano/run.sh`) | most accurate, horizon 3 | `supertrack --horizon 3 --st-reg 0.01`: Eden F1 0.903 (A100 40GB) | `supermimic --horizon 3 --gamma 0.95 --bptt-decay 0.95`: 0.833 |
| | horizon 8 | `supertrack --horizon 8 --st-imag-noise 0.1 --st-reg 0.01`: 0.801 | `supermimic --horizon 8 --gamma 0.95 --bptt-decay 0.95 --critic-epochs 10`: 0.820 |

## Arms

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **Manipulation**, smooth targets, one demonstration (`train_robomimic`, add `--task`) | most accurate, and time to the target | `robomimic-supertrack`: object 0.25 / 0.86 / 2.05 mm at a success rate of 100 / 100 / 100 % (Lift / Square / Transport); the target in 1.03 / 2.12 / 7.90 min (A100 40GB SXM4) | `robomimic-supermimic`: 0.58 / 1.97 / 2.68 mm at 100 / 100 / 99.9 %; 1.11 / 4.53 / 21.93 min |
| **Bimanual manipulation**, smooth targets, one demonstration (`train_robomimic`, add `--target_rate_w 400 --iterations 24000` and `--task aloha_transfer_cube --demo 0` or `--task aloha_insertion --demo 4`) | most accurate, and time to the target | `aloha-supertrack`: object 1.16 / 1.30 mm (Transfer Cube / Insertion); success 100 % in 3 of 3 / 8 of 10 runs, 0 % in the others; to the target: 1.0 min, every run / 19.7 min, 8 of 10 runs (seeds 0-2 / 3-12, A100 40GB SXM4) | `aloha-supermimic`: 1.83 / 5.85 mm; 100 % in 3 of 3 / 0 of 10 runs, 0 % in the others; to the target: 11.2 min, every run / not reached |
| **Drawer and folding door**, without imitation (`benchmarks.folding_doors.online_study run`; on CPU, Xeon Platinum 8357B) | fewest online transitions, drawer | `--fixtures drawer`: 5,000 / 5,000 / 5,000 transitions (actor rate 0.00003, seeds 0-2) | `--fixtures drawer --velocity mean --end-on-failure`: 10,000 / 15,000 / 5,000 (0.00003) |
| | fewest online transitions, door | `--fixtures trifold`: 5,000 / 10,000 / 10,000 transitions (0.00003) | `--fixtures trifold --velocity mean`: 10,000 / 20,000 / 5,000 (0.00003) |

## Quadrupeds and animals

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **Stick insect**, smooth targets, clips 0-9 (`train_animal`) | most accurate | `stick-supertrack`: bodies 0.256 mm, held-out clips 0.552 mm, no episode ended (seeds 13-15, A100 40GB SXM4) | `stick-supermimic`: 0.283 mm, held-out 0.644 mm with 3.3 % ended |

## Drones

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **Quadrotor** (`train_quadrotor`, add `--flight`) | most accurate | `quadrotor-supertrack-accurate`: position 3.06 / 1.89 / 1.98 mm (A100 40GB SXM4) | `quadrotor-supermimic-accurate`: 5.71 / 3.95 / 4.08 mm |
| | time to the target, not engineered | `quadrotor-supertrack-fast`: the target in 0.38 / 0.32 / 0.36 min (A100 40GB SXM4) | `quadrotor-supermimic-fast`: 0.71 / 0.69 / 0.67 min |
