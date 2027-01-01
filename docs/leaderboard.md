# Leaderboard

SuperTrack and SuperMimic on the same tasks, with the same data and evaluation. SuperTrack minimizes the tracking errors, with no reward
and no critic. SuperMimic maximizes the imagined reward, with a critic beyond the horizon.

- **Cells**: mean ± standard deviation over the training seeds, or the mean alone where the study gives no spread.
- **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.
- **Arrows**: ↓ lower is better, ↑ higher is better.
- **GPU**: an A100 unless the text above a table says otherwise. Below each table, a collapsible section holds the configurations and seeds.

**RWM on LAFAN1,** from its authors' code with this library's task, seeds 6-8: return 0.578 ± 0.001, 16.0 ± 0.6 of 40 clips failed and
a root-relative MPJPE of 52.0 ± 2.4 mm after 3 h. The same runs trained on to 7.7 ± 0.5 h: 0.607 ± 0.007, 14.4 ± 0.8 and 54.9 ± 3.1 mm
([details](tasks/lafan1.md#rwm-beside-supertrack-and-supermimic)).

Which configuration to run: [recommended settings](settings.md).

## Humanoids

MLP world models, unless a row names the Transformer: a Transformer-based network structure (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196); `-rf` in configuration names). The H1's runs are contributed, on an
H200, not re-verified on an A100. Human-object interaction ran on an H100 80GB.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **[LAFAN1 on a G1](tasks/lafan1.md)** |  |  |
| <sub>minutes to return 0.82, one GPU&nbsp;↓</sub> | 4.13<br><sub>± 0.18</sub> | **3.52**<br><sub>± 0.30</sub> |
| <sub>minutes to return 0.82, four GPUs&nbsp;↓</sub> | 1.47<br><sub>± 0.05</sub> | 1.42<br><sub>± 0.09</sub> |
| <sub>MPJPE, root-relative, mm&nbsp;↓</sub> | **10.8**<br><sub>± 0.2</sub> | 16.4<br><sub>± 0.3</sub> |
| <sub>joint angle error, deg&nbsp;↓</sub> | **2.10**<br><sub>± 0.07</sub> | 2.93<br><sub>± 0.04</sub> |
| <sub>return&nbsp;↑</sub> | 0.899<br><sub>± 0.003</sub> | **0.913**<br><sub>± 0.002</sub> |
| **LAFAN1 on a G1, Transformer** |  |  |
| <sub>MPJPE, root-relative, mm&nbsp;↓</sub> | **11.4**<br><sub>± 0.1</sub> | 17.4<br><sub>± 0.3</sub> |
| <sub>joint angle error, deg&nbsp;↓</sub> | **2.09**<br><sub>± 0.03</sub> | 3.19<br><sub>± 0.01</sub> |
| <sub>return&nbsp;↑</sub> | 0.890<br><sub>± 0.003</sub> | **0.904**<br><sub>± 0.002</sub> |
| **[LAFAN1 on an H1](tasks/humanoid.md)** |  |  |
| <sub>MPJPE, root-relative, mm&nbsp;↓</sub> | **16.0**<br><sub>± 0.4</sub> | 22.9<br><sub>± 0.5</sub> |
| <sub>success&nbsp;↑</sub> | 0.969<br><sub>± 0.022</sub> | 0.975<br><sub>± 0.023</sub> |
| <sub>return&nbsp;↑</sub> | 0.929<br><sub>± 0.003</sub> | 0.929<br><sub>± 0.002</sub> |
| **[Two G1s, a two-person clip](tasks/two_g1s.md)** |  |  |
| <sub>minutes to return 0.88, one GPU&nbsp;↓</sub> | 3.48<br><sub>± 0.49</sub> | **2.70**<br><sub>± 0.27</sub> |
| <sub>minutes to return 0.88, three GPUs&nbsp;↓</sub> | 1.63<br><sub>± 0.15</sub> | 1.48<br><sub>± 0.16</sub> |
| <sub>MPJPE, root-relative, mm&nbsp;↓</sub> | **14.1**<br><sub>± 0.2</sub> | 16.0<br><sub>± 0.7</sub> |
| <sub>return&nbsp;↑</sub> | 0.8925<br><sub>± 0.0011</sub> | **0.9055**<br><sub>± 0.0011</sub> |
| **[Two G1s holding hands, seven dances](tasks/g1_partner_dance.md)** |  |  |
| <sub>hold share, %&nbsp;↑</sub> | 86.6<br><sub>± 5.5 †</sub> | 93.4<br><sub>± 1.1 †</sub> |
| <sub>global MPJPE, mm&nbsp;↓</sub> | 133.4<br><sub>± 13.6 †</sub> | 156.5<br><sub>± 12.7 †</sub> |
| **[Human-object interaction](tasks/hoi.md)** |  |  |
| <sub>keypoint error over 13 tasks, mm&nbsp;↓</sub> | 26.8 to 87.0 | 67.5 to 152.1 |
| <sub>success on twelve tasks&nbsp;↑</sub> | 0.9984 | 0.9977 |

LAFAN1 trained on Steel instead of MuJoCo Warp: [its own page](tasks/lafan1_steel.md).
Hold share: of the frames in which the reference holds hands, those in which the robots' hands are within 5 cm.
**†** not final: runs in it reached the cap of 15,000 iterations before the stop rule stopped them. Values with † have no bold.

<details markdown="1">
<summary>Humanoids: configurations, seeds and full results</summary>

**[LAFAN1 tracking](tasks/lafan1.md)**, 40 clips, MLP world model

- **🚀 fastest, one GPU:** `lafan1-supertrack-fast` and `lafan1-supermimic-fast` ([BlinkMimic's
  recipe](blinkmimic.md), both with the lean options)<br>
  return 0.82 after 4.13 ± 0.18 and 3.52 ± 0.30 min, root-relative MPJPE there 22.4 ± 0.7 and 27.0 ± 1.0 mm, on an A100
  40GB SXM4 (seeds 0-2)
- **🎯 lowest pose error:** `lafan1-supertrack-accurate`, 3 h on an A100 40GB SXM4<br>
  root-relative MPJPE 10.8 ± 0.2 mm, joint angle 2.10 ± 0.07°, return 0.899 ± 0.003 (seeds 12-14);
  `lafan1-supermimic-accurate` 16.4 ± 0.3 mm, 2.93 ± 0.04°
- **📈 highest return:** `lafan1-supermimic-accurate`, 3 h on an A100 40GB SXM4<br>
  return 0.913 ± 0.002, root-relative MPJPE 16.4 ± 0.3 mm (seeds 12-14); `lafan1-supertrack-accurate` 0.899 ± 0.003

**LAFAN1 tracking**, 40 clips, MLP world model, four GPUs

- **🚀 fastest:** `lafan1-supertrack-fast-4gpu` and `lafan1-supermimic-fast-4gpu` ([XMimic](algorithms/xmimic.md)'s
  layout AWL: actor, world model, policy and probe sweeps on a GPU each; the kinematics as fused kernels)<br>
  return 0.82 after 1.47 ± 0.05 and 1.42 ± 0.09 min, root-relative MPJPE there 21.9 ± 0.5 and 26.9 ± 0.4 mm, on four
  A100 40GB SXM4 (seeds 3-5); XMimic's own code, run here on the same GPUs with its evaluator: 1.81 ± 0.13 min (not
  ranked)

**LAFAN1 tracking**, Transformer world model

- **🎯 lowest pose error:** `lafan1-supertrack-rf-accurate` (the small Transformer: one token per anatomical joint, width
  128, 2 blocks), 3 h on an A100 40GB SXM4<br>
  root-relative MPJPE 11.4 ± 0.1 mm, joint angle 2.09 ± 0.03°, return 0.890 ± 0.003 (seeds 12-14);
  `lafan1-supermimic-rf-accurate` 17.4 ± 0.3 mm, 3.19 ± 0.01°
- **📈 highest return:** `lafan1-supermimic-rf-accurate`, 3 h on an A100 40GB SXM4<br>
  return 0.904 ± 0.002, root-relative MPJPE 17.4 ± 0.3 mm (seeds 12-14); `lafan1-supertrack-rf-accurate` 0.890 ± 0.003

**[LAFAN1 tracking, trained on Steel](tasks/lafan1_steel.md)**, 40 clips, MLP world model, one GPU

- **⏱ time to the target, not engineered:** `lafan1-supertrack-fast` and `lafan1-supermimic-fast` on Steel's fastest
  passing setting, merged inertia corrected, without the options Steel's training simulator lacks
  ([which](../benchmarks/steel/results.md#training-on-steel))<br>
  return 0.82 on the task's simulator after 3.9 (3.7-4.0) and 3.7 (3.4-4.0) min, root-relative MPJPE there 20.6
  (20.2-21.0) and 25.7 (25.2-26.5) mm; trained on MuJoCo Warp 4.8 (4.6-4.9) and 4.1 (3.7-4.6) min, 20.5 and 25.9 mm; at
  Steel's task physics 5.0 (4.9-5.2) and 4.5 (4.3-4.6) min, 19.7 and 25.4 mm (an A100 40GB PCIe, seeds 0-2)

**[Humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md)**, a Unitree H1, one policy on
34 LAFAN1 clips; contributed runs on an H200, not re-verified on an A100

- **🎯 most accurate:** `h1-supertrack` and `h1-supermimic`<br>
  return 0.929 ± 0.003 / 0.929 ± 0.002, success 0.969 ± 0.022 / 0.975 ± 0.023, MPJPE about the pelvis 16.0 ± 0.4 / 22.9
  ± 0.5 mm (SuperTrack / SuperMimic, seeds 9-11, 16,000 iterations, 42.8 / 47.8 min on an H200)

**[Two G1s](tasks/two_g1s.md)**, one two-person clip

- **🚀 fastest, one GPU:** `two-g1-supertrack` and `two-g1-supermimic` (each algorithm's [fused
  kernels](tasks/two_g1s.md) and a halved policy batch)<br>
  return 0.88 after 3.48 ± 0.49 and 2.70 ± 0.27 min, root-relative MPJPE there 16.8 ± 0.9 and 20.5 ± 0.4 mm, on an A100
  40GB SXM4 (MLP world model, seeds 0-3)
- **🚀 fastest, three GPUs:** `two-g1-supertrack-3gpu` and `two-g1-supermimic-3gpu` (the same with layout AWL: actor,
  world model and policy on a GPU each)<br>
  return 0.88 after 1.63 ± 0.15 and 1.48 ± 0.16 min, level within the seeds' spread; root-relative MPJPE there 16.1 ±
  0.3 and 20.6 ± 0.5 mm, on three A100 40GB SXM4 (seeds 0-2)
- **🎯 lowest pose error (root-relative):** `two-g1-supertrack`<br>
  root-relative MPJPE 14.1 ± 0.2 mm (MLP world model, seeds 0-2, 9,396 iterations)
- **📈 highest return:** `two-g1-supermimic`<br>
  return 0.9055 ± 0.0011 (MLP world model, seeds 0-2, 9,396 iterations)

**[Two G1s holding hands](tasks/g1_partner_dance.md)**, seven two-person dances, one policy each

- **🎯 highest hold share:** `two-g1-hold-supertrack` and `two-g1-hold-supermimic`, level by the benchmark's rule<br>
  hold share 86.6 ± 5.5 † and 93.4 ± 1.1 † % (SuperTrack / SuperMimic, MLP world model, seeds 6-8, A100 80GB SXM4)
- **🎯 lowest pose error (world frame):** `two-g1-hold-supertrack` and `two-g1-hold-supermimic`, level by the benchmark's
  rule<br>
  global MPJPE 133.4 ± 13.6 † and 156.5 ± 12.7 † mm (the same runs)

**[Human-object interaction](tasks/hoi.md)**, HDMI's 13 tasks

- **🎯 most accurate:** `hoi-supertrack`, with `--task` ([two tasks take more
  options](../benchmarks/hdmi_hoi/results.md#configurations))<br>
  keypoint error 26.8-87.0 mm over the 13 tasks, the lower on every task, at a mean success rate of 0.9984 on the twelve
  that can succeed (seeds 6-8, H100 80GB); `hoi-supermimic` 67.5-152.1 mm at 0.9977, success level

</details>

[NablaMimic](algorithms/nablamimic.md) (∇Mimic) trains through a differentiable simulator, without a world model.
Its authors' code, unmodified, with its own evaluation (seeds 0-2), first reaches return 0.82 after 14.48 ± 4.31 min
with its published configuration on an A100 80GB SXM4, and after 18.48 ± 1.72 min with a reduced-memory one on an A100
40GB SXM4. Not ranked with the table: the evaluators differ ([details](tasks/lafan1_speed.md)).

## Muscles

[A character with 284 muscles](tasks/muscles.md), three seeds, 3 h of training on an A100 40GB PCIe.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **Transformer** |  |  |
| <sub>MPJPE, root frame, mm&nbsp;↓</sub> | **34.9**<br><sub>± 0.7</sub> | 60.2<br><sub>± 2.0</sub> |
| <sub>MPJPE, heading frame, mm&nbsp;↓</sub> | 35.1<br><sub>± 0.7</sub> | 38.5<br><sub>± 3.4</sub> |
| <sub>joint angle error, deg&nbsp;↓</sub> | 10.1<br><sub>± 0.3</sub> | **8.7**<br><sub>± 0.4</sub> |
| **MLP** |  |  |
| <sub>MPJPE, root frame, mm&nbsp;↓</sub> | **38.1**<br><sub>± 1.0</sub> | 65.6<br><sub>± 8.1</sub> |
| <sub>MPJPE, heading frame, mm&nbsp;↓</sub> | **38.5**<br><sub>± 1.1</sub> | 45.7<br><sub>± 2.5</sub> |
| <sub>joint angle error, deg&nbsp;↓</sub> | 10.6<br><sub>± 1.1</sub> | 9.7<br><sub>± 0.4</sub> |

<details markdown="1">
<summary>Muscles: configurations, seeds and full results</summary>

**[Muscles](tasks/muscles.md)**, MuscleVAE's character

- **🎯 most accurate:** `muscles-supertrack-rf` (the body-token Transformer, width 128, 2 blocks), 3 h on an A100 40GB
  PCIe<br>
  MPJPE 34.9 ± 0.7 mm in the root frame, episodes ended 0.0004 ± 0.0008 (seeds 1-3); `muscles-supermimic-rf` 60.2 ± 2.0
  mm (heading frame: 35.1 ± 0.7 and 38.5 ± 3.4 mm), with the lower joint error, 8.7 ± 0.4 against 10.1 ± 0.3 deg; with
  the MLP, `muscles-supertrack` 38.1 ± 1.0 mm and `muscles-supermimic` 65.6 ± 8.1 mm, joint error 10.6 ± 1.1 and 9.7 ±
  0.4 deg (four tuning rounds to the Transformer's nine)
- **🚀 fastest:** not compared yet

</details>

## Hands

**Hands with an object**: the mean over an apple, a spray bottle and a can. The target is a success rate of 0.99 with the object within 10
mm.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **[XHand](tasks/hand.md)** |  |  |
| <sub>minutes to the target, one GPU&nbsp;↓</sub> | 0.93 † | 0.86 |
| <sub>minutes to the target, three GPUs&nbsp;↓</sub> | 0.62 † | 0.69 |
| <sub>object error, mm&nbsp;↓</sub> | 2.27 | 3.20 |
| **Allegro hand** |  |  |
| <sub>minutes to the target, one GPU&nbsp;↓</sub> | 1.72 | 1.02 |
| <sub>minutes to the target, three GPUs&nbsp;↓</sub> | 0.91 | 0.76 |
| <sub>object error, mm&nbsp;↓</sub> | 2.24 | 3.57 |
| **Inspire hand** |  |  |
| <sub>minutes to the target, one GPU&nbsp;↓</sub> | 1.04 | 2.09 |
| <sub>minutes to the target, three GPUs&nbsp;↓</sub> | 0.68 | 1.40 ‡ |
| <sub>object error, mm&nbsp;↓</sub> | 2.23 | 3.80 |

† Outside the [motion check](tasks/hand.md): per step, SuperTrack's position targets change 2.01 times as much as the reference's on one GPU
and 2.03 times on three. The bound is 2.<br>
‡ 8 of 9 runs; the ninth does not reach the target and counts at its whole training time.

**Adroit and Wuji hands.** Pen, Hammer and Relocate are contributed runs on an L40S, not re-verified on an A100. Cube reorientation is
contributed too, on an RTX 6000D, not re-verified on an A100. It uses HandSuperMimic with a task-specific model. The dash marks an
unmeasured configuration.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **[Adroit Door](tasks/adroit_door.md)** |  |  |
| <sub>minutes to 99 % open, not engineered&nbsp;↓</sub> | 35.5<br><sub>± 13.6</sub> | **13.1**<br><sub>± 7.9</sub> |
| <sub>door angle error, rad&nbsp;↓</sub> | 0.1403<br><sub>± 0.0054</sub> | 0.1320<br><sub>± 0.0060</sub> |
| <sub>door opened, %&nbsp;↑</sub> | 99.3<br><sub>± 0.8</sub> | 99.5<br><sub>± 0.9</sub> |
| <sub>return&nbsp;↑</sub> | **8.165**<br><sub>± 0.054</sub> | 7.927<br><sub>± 0.066</sub> |
| **[Adroit Pen](tasks/adroit_suite.md)** |  |  |
| <sub>tracking error, normalized&nbsp;↓</sub> | **0.0519**<br><sub>± 0.0043</sub> | 0.2380<br><sub>± 0.1386</sub> |
| <sub>final success, %&nbsp;↑</sub> | 96.7<br><sub>± 1.2</sub> | 79.4<br><sub>± 28.5</sub> |
| **Adroit Hammer** |  |  |
| <sub>tracking error, normalized&nbsp;↓</sub> | 0.0485<br><sub>± 0.0231</sub> | 0.0762<br><sub>± 0.0155</sub> |
| <sub>final success, %&nbsp;↑</sub> | 100.0<br><sub>± 0.0</sub> | 73.0<br><sub>± 45.0</sub> |
| **Adroit Relocate** |  |  |
| <sub>tracking error, normalized&nbsp;↓</sub> | **0.0508**<br><sub>± 0.0027</sub> | 0.2059<br><sub>± 0.0255</sub> |
| <sub>final success, %&nbsp;↑</sub> | 100.0<br><sub>± 0.0</sub> | 100.0<br><sub>± 0.0</sub> |
| **[Wuji Hand 2, cube rotation](tasks/wuji_reorientation.md)** |  |  |
| <sub>five goals without a reset, %&nbsp;↑</sub> | – | 96.83<br><sub>± 3.01</sub> |
| <sub>official success, %&nbsp;↑</sub> | – | 98.17<br><sub>± 2.02</sub> |
| **[Two Wuji hands, piano](tasks/wuji_piano.md)** |  |  |
| <sub>Eden F1 of the notes&nbsp;↑</sub> | 0.903<br><sub>± 0.015</sub> | 0.833<br><sub>± 0.079</sub> |

<details markdown="1">
<summary>Hands: configurations, seeds and full results</summary>

**Hand-object tracking**, XHand, three clips, smooth targets (`--target_rate_w 4`)

- **🚀 fastest, one GPU:** `hand-supermimic-fast --wm_batches 2` with the [speed options](tasks/hand.md)<br>
  0.8 / 0.8 / 1.0 min, every run, mean 0.86 min, object 3.5 mm (an A100 40GB, seeds 0-2); `hand-supertrack-fast
  --st_cost_mean` mean 0.93 min, 2.5 mm, outside the [motion check](tasks/hand.md) (its targets' change 2.01
  times the reference's)
- **🚀 fastest, three GPUs:** `hand-supermimic-fast --wm_batches 2` with the speed options and `--layout AWL`<br>
  0.6 / 0.7 / 0.8 min, every run, mean 0.69 min, object 3.4 mm (three A100 40GB, seeds 0-2); `hand-supertrack-fast
  --st_cost_mean` 0.62 min, 2.2 mm, outside the motion check (2.03 times)
- **🎯 most accurate:** `hand-supertrack-fast --st_cost_mean --iterations 20000`<br>
  object position 2.9 / 1.6 / 2.3 mm at a success rate of 100 % (seeds 0-2, A100 40GB); `hand-supermimic-fast
  --action_noise 0.2 --iterations 20000` 3.6 / 2.2 / 3.8 mm

**Hand-object tracking**, Allegro hand, three clips, smooth targets (`--target_rate_w 4`)

- **🚀 fastest, one GPU:** `hand-supermimic-fast --action_noise 0.2` with the [speed options](tasks/hand.md)<br>
  1.0 / 0.9 / 1.2 min, every run, mean 1.02 min, object 3.3 mm (an A100 40GB, seeds 32-34; the fastest of four
  candidates timed per algorithm); `hand-supertrack-fast --st_fail_w 5 --st_cost_mean` mean 1.72 min with the lower
  object error, 2.0 mm
- **🚀 fastest, three GPUs:** `hand-supermimic-fast --action_noise 0.2` with the speed options and `--layout AWL`<br>
  0.7 / 0.7 / 0.9 min, every run, mean 0.76 min, object 3.2 mm (three A100 40GB, seeds 32-34; the fastest of four
  candidates timed per algorithm); `hand-supertrack-fast --st_fail_w 5 --st_cost_mean` 0.91 min with the lower object
  error, 2.1 mm
- **🎯 most accurate:** `hand-supertrack-fast --st_fail_w 5 --st_cost_mean --iterations 20000`<br>
  object position 2.6 / 1.5 / 2.6 mm at a success rate of 99.6-100 % (seeds 0-2 and 17-19, A100 40GB);
  `hand-supermimic-fast --action_noise 0.2 --iterations 20000` 3.7 / 3.3 / 3.7 mm at 99.7-100 %

**[Hand-object tracking](tasks/hand.md)**, Inspire hand, three clips, smooth targets (`--target_rate_w 12.5`)

- **🚀 fastest, one GPU:** `hand-supertrack-fast --st_cost_mean --noise_free_frac 0.25` with the [speed
  options](tasks/hand.md)<br>
  0.9 / 0.8 / 1.5 min, every run, mean 1.04 min, object 2.5 mm (an A100 40GB, seeds 0-2; the fastest of four candidates
  timed per algorithm); `hand-supermimic-accurate` with HOI's optimizer options, `--noise_free_frac 0.25 --bptt_decay
  0.95 --ckpt_every 200` 2.09 min, 3.9 mm
- **🚀 fastest, three GPUs:** `hand-supertrack-fast --st_cost_mean --noise_free_frac 0.25` with the speed options and
  `--layout AWL`<br>
  0.7 / 0.5 / 0.8 min, every run, mean 0.68 min, object 2.5 mm (three A100 40GB, seeds 0-2; the fastest of four
  candidates timed per algorithm); `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --noise_free_frac 0.25
  --bptt_decay 1` 1.40 min, 3.7 mm
- **🎯 most accurate:** `hand-supertrack-fast --st_imag_noise 0.1 --st_cost_mean --noise_free_frac 0.25 --iterations
  20000`<br>
  object position 2.5 / 1.4 / 2.8 mm at a success rate of 99.9-100 % (seeds 20-22, A100 40GB);
  `hand-supermimic-accurate` with [HOI's optimizer
  options](../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty) and
  `--noise_free_frac 0.25` 4.9 / 2.9 / 3.6 mm at 100 %

**[Adroit Door tracking](tasks/adroit_door.md)**, door and latch started up to 0.3 rad open

- **🎯 most accurate:** `train_door_full --door-latch-offset 0.3` with `--method supertrack --residual-scale 0.2` and
  with `--method supermimic`, openings level<br>
  the door open on 99.3 ± 0.8 % and 99.5 ± 0.9 % of 256 starts (the demonstration's controls: 65.2 %); return 8.165 ±
  0.054 and 7.927 ± 0.066, door RMSE 0.1403 ± 0.0054 and 0.1320 ± 0.0060 rad (seeds 0-2, A100 40GB)
- **⏱ time to the target, not engineered:** `train_door_full --door-latch-offset 0.3` with `--method supertrack --lr
  8e-4` and `--method supermimic`<br>
  99 % open after 35.5 ± 13.6 and 13.1 ± 7.9 min of training, ending at 91.1 ± 6.4 % and 99.5 ± 0.9 % open (seeds 0–2,
  A100 40GB)

**[Adroit Pen, Hammer and Relocate tracking](tasks/adroit_suite.md)**, one demonstration each;
contributed runs on an L40S, not re-verified on an A100

- **🎯 most accurate, Pen:** `train_adroit --method supertrack`<br>
  native final success 96.7 ± 1.2 %, normalized tracking RMSE 0.0519 ± 0.0043; `--method supermimic` 79.4 ± 28.5 %,
  0.2380 ± 0.1386; the demonstration's controls alone 58.6 %, 0.4024 (seeds 0-2, L40S)
- **🎯 most accurate, Hammer:** `train_adroit --method supertrack`<br>
  100.0 ± 0.0 %, 0.0485 ± 0.0231; `--method supermimic --nail-tracking-std .001` 73.0 ± 45.0 %, 0.0762 ± 0.0155; the
  demonstration's controls alone 51.2 %, 0.0389 (seeds 0-2, L40S)
- **🎯 most accurate, Relocate:** `train_adroit --method supertrack`<br>
  100.0 ± 0.0 %, 0.0508 ± 0.0027; `--method supermimic` 100.0 ± 0.0 %, 0.2059 ± 0.0255; the demonstration's controls
  alone 100.0 %, 0.0316 (seeds 0-2, L40S)

**[Wuji Hand 2 cube reorientation](tasks/wuji_reorientation.md)**, one cube, successive targets;
contributed runs on an RTX 6000D, not re-verified on an A100

- HandSuperMimic with 32 imagined steps, training seeds 42–44, one RTX 6000D per seed.
  The last checkpoints at 20,545,536 transitions completed 581/600 five-goal sequences in Warp and
  589/600 targets in official Wuji evaluation. Evaluation seeds 43100 and 43200.
  [All seeds and checkpoints](../benchmarks/wuji_reorientation/README.md#three-training-seeds).

**[Wuji Hand piano](tasks/wuji_piano.md)**, two hands, Eden's *Ode to Joy*

- **🎯 most accurate:** `run.sh supertrack --horizon 3 --st-reg 0.01`<br>
  Eden F1 0.903 ± 0.015 on 256 held-out starts, SuperMimic's `--horizon 3 --gamma 0.95 --bptt-decay 0.95` 0.833 ± 0.079
  (seeds 0-2, A100 40GB); in an earlier set of finals with the same configurations, seeds and GPU type, 0.804 ± 0.140
  and 0.708 ± 0.115, with SuperTrack's horizon-8 configuration the most accurate (0.888 ± 0.092)

</details>

## Arms

[Pandas on robomimic's demonstrations](tasks/robomimic.md) and [ALOHA's two arms](tasks/aloha.md) on demonstrations of ACT's scripted
policies. The target is a success rate of 0.99 with the object within 10 mm. The times are not engineered.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **Lift** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **1.03**<br><sub>± 0.00</sub> | 1.11<br><sub>± 0.01</sub> |
| <sub>object error, mm&nbsp;↓</sub> | **0.25**<br><sub>± 0.00</sub> | 0.58<br><sub>± 0.07</sub> |
| **Square** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | 2.12<br><sub>± 0.01</sub> | 4.53<br><sub>± 3.08</sub> |
| <sub>object error, mm&nbsp;↓</sub> | **0.86**<br><sub>± 0.13</sub> | 1.97<br><sub>± 0.32</sub> |
| **Transport, two arms** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **7.90**<br><sub>± 4.45</sub> | 21.93<br><sub>± 7.10</sub> |
| <sub>object error, mm&nbsp;↓</sub> | 2.05<br><sub>± 0.14</sub> | 2.68<br><sub>± 0.52</sub> |
| <sub>success, %&nbsp;↑</sub> | 100 | 99.9<br><sub>± 0.2</sub> |
| **ALOHA, Transfer Cube** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **1.0**<br><sub>± 0.2</sub> | 11.2<br><sub>± 2.2</sub> |
| <sub>object error, mm&nbsp;↓</sub> | 1.16<br><sub>± 0.14</sub> | 1.83<br><sub>± 0.70</sub> |
| <sub>success per seed, %&nbsp;↑</sub> | 100 / 100 / 100 | 100 / 100 / 100 |
| **ALOHA, Insertion** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | 19.7 ± 4.1, 8 of 10 runs | not reached |
| <sub>object error, mm&nbsp;↓</sub> | **1.30**<br><sub>± 0.06</sub> | 5.85<br><sub>± 1.38</sub> |
| <sub>success, %&nbsp;↑</sub> | 100 in 8 of 10 runs, 0 in 2 | 0 in all ten |

[A drawer and a folding door](tasks/folding_doors.md): online transitions on CPU. Both methods are on that page.

[A KUKA arm with a Sharpa hand on DexToolBench's hammers](tasks/sharpa_tool.md), at 41M simulator steps, seed 0, one
GPU per run: an L40S with the strike, a 45 GB MIG slice of a B200 without. Goals within DexToolBench's 1 cm, and within
4.5 cm, where a tool that nobody touches reaches none; with the strike, the strike goals struck at 4.5 cm:

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **claw hammer, `swing_down` with the strike** |  |  |
| <sub>goals within 1 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| <sub>goals within 4.5 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| <sub>strike goals struck, of 30&nbsp;↑</sub> | 0 | 0 |
| **claw hammer, `swing_side`** |  |  |
| <sub>goals within 1 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| <sub>goals within 4.5 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| **mallet, `swing_down` with the strike** |  |  |
| <sub>goals within 1 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| <sub>goals within 4.5 cm, %&nbsp;↑</sub> | 0.0 | 3.1 |
| <sub>strike goals struck, of 20&nbsp;↑</sub> | 0 | 0 |
| **mallet, `swing_side`** |  |  |
| <sub>goals within 1 cm, %&nbsp;↑</sub> | 0.0 | 0.0 |
| <sub>goals within 4.5 cm, %&nbsp;↑</sub> | 0.0 | 2.2 |

<details markdown="1">
<summary>Arms: configurations, seeds and full results</summary>

**[Manipulation demonstration tracking](tasks/robomimic.md)**, one or two Pandas, robomimic's Lift /
Square / Transport

- **⏱ time to the target, not engineered:** `robomimic-supertrack`<br>
  1.03 / 2.12 / 7.90 min on Lift / Square / Transport, every run, at an object error of 0.58 / 5.02 / 4.69 mm there
  (seeds 10-12, A100 40GB SXM4; `robomimic-supermimic` 1.11 / 4.53 / 21.93 min at 2.68 / 5.34 / 2.73 mm)
- **🎯 most accurate:** `robomimic-supertrack`<br>
  object position 0.25 / 0.86 / 2.05 mm at a success rate of 100 / 100 / 100 % (seeds 10-12, A100 40GB SXM4;
  `robomimic-supermimic` 0.58 / 1.97 / 2.68 mm at 100 / 100 / 99.9 %)

**[Bimanual demonstration tracking](tasks/aloha.md)**, ALOHA's two arms, ACT's Transfer Cube /
Insertion

- **⏱ time to the target, not engineered:** `aloha-supertrack` with `--target_rate_w 400`<br>
  Transfer Cube: 1.0 min, every run; Insertion: 19.7 ± 4.1 min, 8 of 10 runs (seeds 0-2 / 3-12, A100 40GB SXM4;
  `aloha-supermimic` with the same weight: 11.2 min, every run; not reached, 0 of 10 runs)
- **🎯 most accurate:** `aloha-supertrack` with `--target_rate_w 400`<br>
  object position 1.16 / 1.30 mm; success 100 % in 3 of 3 / 8 of 10 runs and 0 % in the others (seeds 0-2 / 3-12, A100
  40GB SXM4; `aloha-supermimic` with the same weight 1.83 / 5.85 mm, 100 % in 3 of 3 / 0 of 10 runs and 0 % in the
  others; on Insertion ACT's reward reaches 3 or more (3: the peg touches the socket; 4: it touches the pin) in every
  rollout of 8 of 10 runs and in none of the others, for each algorithm; the demonstration's recorded targets alone: 100
  / 100 %)

**[Tool use with a Sharpa hand](tasks/sharpa_tool.md)**, a KUKA iiwa14 with a left Sharpa HA4 hand, DexToolBench's four
hammer tasks

- **41M simulator steps:** `python -m ndm_gym.train_sharpa --num_envs 2048 --iterations 20000 --lr_decay_iters 20000`,
  `--strike` on `swing_down`<br>
  no goal within 1 cm for either method on any task; within 4.5 cm, SuperTrack 0.0 to 7.0 % (the claw hammer's
  `swing_down` without the strike) and SuperMimic 0.0 to 3.1 % (the mallet's `swing_down` with it); no strike goal struck
  (seed 0; an L40S with `--strike`, a 45 GB MIG slice of a B200 without); SimToolReal's recipe reaches no goal within
  1 cm at 133M frames, and 77.8 / 99.7 % of the mallet's at 8.53G

</details>

## Quadrupeds and animals

[A stick insect](tasks/animals.md) on ten clips. Tracking on the [Go2](tasks/quadruped.md) is not reported here.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **Stick insect** |  |  |
| <sub>body position error, mm&nbsp;↓</sub> | **0.256**<br><sub>± 0.001</sub> | 0.283<br><sub>± 0.001</sub> |
| <sub>joint angle error, deg&nbsp;↓</sub> | 7.98<br><sub>± 0.05</sub> | **4.84**<br><sub>± 0.04</sub> |
| **Stick insect, held-out clips** |  |  |
| <sub>body position error, mm&nbsp;↓</sub> | **0.552**<br><sub>± 0.009</sub> | 0.644<br><sub>± 0.029</sub> |
| <sub>episodes ended, %&nbsp;↓</sub> | 0 | 3.3<br><sub>± 3.3</sub> |

<details markdown="1">
<summary>Stick insect: configurations, seeds and full results</summary>

**[Animal motion tracking](tasks/animals.md)**, MIMIC-MJX's stick insect, ten clips, smooth targets

- **🎯 most accurate:** `stick-supertrack`<br>
  bodies 0.256 mm with no episode ended, held-out clips 0.552 mm with none ended (seeds 13-15, A100 40GB SXM4);
  `stick-supermimic` 0.283 mm, held-out 0.644 mm with 3.3 % ended
- **⏱ time to the target:** not measured

</details>

## Drones

[A racing quadrotor](tasks/quadrotor.md) on three tracks. The target is a success rate of 0.99 with the position within 20 mm. The times are
not engineered.

|  | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| **Ellipse** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **0.38**<br><sub>± 0.04</sub> | 0.71<br><sub>± 0.03</sub> |
| <sub>position error, mm&nbsp;↓</sub> | **3.06**<br><sub>± 0.01</sub> | 5.71<br><sub>± 0.15</sub> |
| **Lemniscate** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **0.32**<br><sub>± 0.02</sub> | 0.69<br><sub>± 0.02</sub> |
| <sub>position error, mm&nbsp;↓</sub> | **1.89**<br><sub>± 0.01</sub> | 3.95<br><sub>± 0.09</sub> |
| **Race track** |  |  |
| <sub>minutes to the target&nbsp;↓</sub> | **0.36**<br><sub>± 0.00</sub> | 0.67<br><sub>± 0.00</sub> |
| <sub>position error, mm&nbsp;↓</sub> | **1.98**<br><sub>± 0.01</sub> | 4.08<br><sub>± 0.05</sub> |
| **One policy, 18 flights** |  |  |
| <sub>position error, mm&nbsp;↓</sub> | **2.31**<br><sub>± 0.00</sub> | 4.94<br><sub>± 0.12</sub> |

<details markdown="1">
<summary>Quadrotor: configurations, seeds, the piloted flights and full results</summary>

**[Quadrotor trajectory tracking](tasks/quadrotor.md)**, a racing quadrotor, three tracks

- **⏱ time to the target, not engineered:** `quadrotor-supertrack-fast`<br>
  0.38 / 0.32 / 0.36 min on the autonomous flights, every run (an A100 40GB SXM4, mean of seeds 0-2);
  `quadrotor-supermimic-fast` 0.71 / 0.69 / 0.67 min
- **🎯 most accurate:** `quadrotor-supertrack-accurate`<br>
  position 3.06 / 1.89 / 1.98 mm on the autonomous flights, 1.11 / 0.99 / 2.75 mm on the piloted ones, at a success rate
  of 100 % (seeds 0-2, A100 40GB SXM4); `quadrotor-supermimic-accurate` 5.71 / 3.95 / 4.08 mm and 4.48 / 4.00 / 6.63 mm

</details>

## Objects, cloth, soft bodies

These tasks compare world models, not policies. All of them side by side: [Transformer or MLP?](rigidformer_and_mlp.md)

|  | <sub>Transformer</sub> | <sub>MLP</sub> |
|---|---:|---:|
| **[8 dominoes](multibody_contact.md)** |  |  |
| <sub>error after 32 frames, mm&nbsp;↓</sub> | **28.517**<br><sub>± 2.150</sub> | 76.989<br><sub>± 3.825</sub> |
| **A pile of 8 objects** |  |  |
| <sub>error after 32 frames, mm&nbsp;↓</sub> | 59.932<br><sub>± 28.459</sub> | 75.853<br><sub>± 2.027</sub> |
| **Pushing among 6 blocks** |  |  |
| <sub>error after 32 frames, mm&nbsp;↓</sub> | **50.586**<br><sub>± 7.528</sub> | 118.650<br><sub>± 5.535</sub> |
| **Planned pushing, 10 blocks** |  |  |
| <sub>success, %&nbsp;↑</sub> | **66.67**<br><sub>± 6.12</sub> | 0.33<br><sub>± 0.75</sub> |

The scenes simulated with [libuipc](libuipc.md) have their table on their page. The [deformable interaction](nedo.md) study compares a
learned solver with Newton's.

<details markdown="1">
<summary>Objects, cloth, soft bodies: configurations, seeds and full results</summary>

**[Multi-body contact & CEM MPC](multibody_contact.md)**, dominoes / a pile / clutter (8 / 8 / 6 objects, fixed
order)

- **🎯 most accurate:** Transformer (0.55 m contact cutoff); both models train until their validation error
  stops falling, seeds 0–4, 1× A100 40GB SXM4<br>
  32-frame position RMSE 28.517 ± 2.150 / 59.932 ± 28.459 / 50.586 ± 7.528 mm, MLP 76.989 ± 3.825 / 75.853 ±
  2.027 / 118.650 ± 5.535 mm. On the pile 2 of 5 seeds are above the MLP. 4.50 / 4.37 / 4.41× the MLP's time per
  training step; the MLP reaches its own final validation error before the Transformer does on 12 of 15 seeds (time to
  the target, not engineered).
- **🎯 most accurate, planning success:** CEM MPC on the Transformer trained and tested on 10 blocks, 60 episodes,
  seeds 0–4, 1× A100 40GB SXM4<br>
  66.67 ± 6.12 %, on the MLP 0.33 ± 0.75 %. Trained on 6 blocks, the Transformer reaches 46.33 ± 10.63 % at 10 and
  36.00 ± 6.93 % at 14 blocks. On the same episodes CEM on MuJoCo reaches 98.33 % and the CPU heuristic 20.00 % (10
  blocks).

**[Multiphysics IPC](libuipc.md)**, four `libuipc` scenes (five variants: rods, ABD+FEM stack base and
floor channel, robot hand grasping apple, cloth draping on bunny), one A100 40GB PCIe

- **🎯 most accurate:** token-level Transformer (`UipcWorldModel` and Patch-NDM `BunnyClothWorldModel`, 0.62–1.41M
  params) beside flattened `MLP` (0.85–6.10M params), each run at its own stop<br>
  32-frame open-loop RMSE (`rods` / `stack base` / `stack floor` / `hand+apple` / `bunny_cloth`, seeds 10–15):
  Transformer 3.78 / 39.04 / 38.73 / 61.94 / 37.97 mm beside MLP 29.03 / 71.59 / 69.56 / 65.55 / 66.71 mm (8-frame 0.79
  / 6.10 / 6.08 / 5.57 / 14.00 beside 5.79 / 13.46 / 13.49 / 6.47 / 16.60 mm; the Transformer lower on all 30 seed pairs
  with 1.4–4.3× fewer parameters; [results](libuipc.md))
- **⏱ time to the target, not engineered:** both networks, trained with `--no-sync --fused-adamw --amp bf16 --compile
  --cuda-graph`<br>
  training time to the weaker network's best validation error (the same arms and seeds): MLP 4.1 / 14.2 / 12.9 / 1.3 /
  16.8 s, Transformer 3.0 / 30.5 / 25.4 / 2.2 / 2.8 s. At equal training time the Transformer's 32-frame error is 75.2%
  lower on the rods, 21.4 / 15.5% higher on the two stacks, 5.9% lower on the hand and 43.0% lower on the cloth
  ([results](libuipc.md#equal-training-time))

**[Deformable interaction](nedo.md)**, a learned inner-update optimizer (NeDO†) beside Newton's block-descent
solver (VBD) on four base and four high-resolution Newton scenes (a fifth not measured), and NeDO alone on two
standalone cloth scenes, one A100 40GB

- **⏱ time to the target, not engineered:** lowest 4/4 passing (substeps × iterations) cell per solver: NeDO† 2×5 / 2×5
  / 2×5 / 5×8, VBD 5×6 / – / 2×5 / 2×5; standalone `zhojyu/nedo` `infer.py` (`2026-12-05.pt`)<br>
  lowest passing ms/frame (`grasp_soft` / `grasp_cloth` / `cloth_on_boxes` / `box_on_soft`; passing cells differ in dt):
  NeDO† 3.27 / 5.53 / 5.39 / 11.14, VBD 5.47 / none / 5.58 / 1.30; at equal settings VBD is lower in 18 of 24 cells;
  standalone `franka` 2.31× and `two-layers` 0.91× real time ([results](nedo.md))
- **⏱ time to the target, not engineered (4,225–10,201-vertex stiff & two-layer cloth drapes):** lowest 4/4 passing cell
  on the 7-cell grid per solver: NeDO `2×5` / `2×10` / `2×5`, VBD `5×10` / `5×20` / `5×10` (1× A100 40GB)<br>
  lowest passing ms/frame (`cloth_drape_4k_stiff` / `cloth_drape_10k_stiff` / `multilayer_cloth_5k`, not engineered):
  NeDO 4.76 / 13.85 / 6.17, VBD 11.40 / 30.33 / 19.15 (VBD/NeDO 2.40× / 2.19× / 3.11× on this grid). At equal settings
  VBD takes 0.57–0.91× NeDO's time; `grasp_cloth_4k_stiff` 0/4 both; `soft_beam_4k_stiff` not measured (NeDO's TF32
  check at `64911417` stops it; VBD not run;
  [results](nedo.md#high-resolution-high-stiffness-and-multi-layer-newton-scenes-422510201-vertices))

*† NeDO's rigid bodies use upstream's experimental learned rigid optimizer.*

</details>

## Planning and simulation on a world model

[Planning time](speed.md#planning) counts the search for an action. [Simulation time](speed.md#one-simulation-step) counts one model step.

With mbrl-lib, SuperTrack and SuperMimic each reached the return threshold on 28 of 30 pusher plans.
[RWM with a state adapter](tasks/mbrl.md#planning-with-a-state-adapter) reached it on 7 of 30.
All three reached it on all 30 cart-pole plans.

## How the numbers were made

For each task, the tables show the fastest and most accurate configurations in this repository (LAFAN1: by pose error and by return). Each
task's page has its settings table and results. Hands: apple / spray bottle / can; the target is a success rate of 0.99 with the object
within 10 mm.

Quadrotor: ellipse / lemniscate / race track; the target is a success rate of 0.99 with the position within 20 mm.
Adroit Pen, Hammer and Relocate: native final success and normalized tracking RMSE over 256 starts, from contributed
runs on an L40S, not re-verified on an A100.
Cube reorientation: per training seed 1,000 targets in MuJoCo Warp and 200 in Wuji's own evaluation, from contributed runs on an
RTX 6000D, not re-verified on an A100.

Manipulation: Lift / Square / Transport; the target is the hand task's, a success rate of 0.99 (robosuite's test at the
last frame, a tracking proxy) with the object within 10 mm.

Bimanual manipulation: Transfer Cube (seeds 0-2) / Insertion (seeds 3-12), smooth targets. The target is the same, with
success as ACT's reward of 4 read off the simulator's contacts. Each run trains until it settles, when its last five
checkpoints agree (from 12,000 iterations on, cap 24,000). All 26 runs settled.

In each run, every rollout succeeds or none does, so the table counts the runs. The motion check passes for SuperTrack
on both tasks and for SuperMimic on Insertion, but not on Transfer Cube. On Insertion's first three seeds (0-2, [beside
the ten](tasks/aloha.md)), it passes for SuperTrack and not for SuperMimic.

In tuning, on another demonstration of each task, it passed for both algorithms on Transfer Cube and for neither on
Insertion. Commands: [Recommended settings](settings.md), each task's page and [how the numbers were
made](#how-the-numbers-were-made).

SuperTrack and SuperMimic share each task's simulator, data, networks and evaluation.

- **Selection:** LAFAN1's tuning rounds gave both algorithms the same budget and rule (12 runs each); its named
  configurations come from its rounds for speed.

    Where the two algorithms' rounds, options or trials differ, these pages say so: [training speed](tasks/lafan1_speed.md),
    [two G1s](tasks/two_g1s.md), [muscles](tasks/muscles.md),
    [quadrotor](tasks/quadrotor.md), [Adroit door](tasks/adroit_door.md), [Adroit pen, hammer and
    relocate](tasks/adroit_suite.md), [Wuji piano](tasks/wuji_piano.md), [human-object
    interaction](tasks/hoi.md), [NDMs as simulators](tasks/hoi.md#the-world-model-as-the-simulator),
    [RoboKit](tasks/robokit.md) and [mbrl-lib](tasks/mbrl.md). The [fastest
    configurations](tasks/lafan1_speed.md) come from rounds of single changes.

- **SuperTrack** and **SuperMimic** here are this library's re-implementations; their numbers may differ from the authors' code.
  SuperMimic's was written before its [official code](https://github.com/HybridRobotics/supermimic) was released.
- **World models:** MLP for tracking and training speed, apart from the Transformer's tracking results on LAFAN1, the two
  G1s and the muscles.
- **Not reported here:** tracking on the Go2, SuperTrack on the cube reorientation, and the Transformer's time to a target return.
- **Return:** the evaluation's undiscounted reward sum over its maximum. ↑: higher is better; ↓: lower is better.

Each task's page opens with its settings table and a one-line conclusion; the results follow.

## What the errors mean

MPJPE is the mean distance between the tracked bodies and the reference bodies. Tasks align the poses differently before computing MPJPE, so
compare it only within one task.

| name | removed before the distance is taken | tasks |
|---|---|---|
| MPJPE, root-relative | each side's root position | LAFAN1, H1, two G1s, the partner dance |
| MPJPE, root frame | each side's root position and rotation | muscles |
| MPJPE, heading frame | each side's root position and yaw | muscles |
| global MPJPE | nothing | H1, two G1s, the partner dance |

Root-relative keeps the root's rotation; the H1's root is its pelvis. In the root frame a tilt of the root moves every body.
