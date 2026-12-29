# LAFAN1 motion tracking

One policy on the G1 tracks all 40 LAFAN1 clips, retargeted to the robot; training and evaluation use all 40.

**SuperTrack has the lower pose error and SuperMimic the higher return, with either world model.** The two world models
are an MLP and a Transformer-based network structure (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196); the suffix -RF).

| goal | configuration | result |
|---|---|---|
| lowest pose error | `lafan1-supertrack-accurate` | 10.8 ± 0.2 mm |
| highest return | `lafan1-supermimic-accurate` | 0.913 ± 0.002 |
| lowest pose error, Transformer | `lafan1-supertrack-rf-accurate` | 11.4 ± 0.1 mm |
| highest return, Transformer | `lafan1-supermimic-rf-accurate` | 0.904 ± 0.002 |
| fewest failed clips under pushes, Transformer | `lafan1-supermimic-rf-accurate` | 3.0 and 12.3 of 40 |
| fastest, one GPU | `lafan1-supertrack-fast`, `lafan1-supermimic-fast` | 4.13 ± 0.18 and 3.52 ± 0.30 min |
| fastest, four GPUs | `lafan1-supertrack-fast-4gpu`, `lafan1-supermimic-fast-4gpu` | 1.47 ± 0.05 and 1.42 ± 0.09 min |

- `--config` takes the name.
- **Accurate:** 3 h on one A100 40GB SXM4, seeds 12-14. The pose error is the root-relative MPJPE. The pushes are 1 and 2 m/s.
- **Fastest:** the time to return 0.82 on A100 40GB SXM4 GPUs, seeds 0-2 on one, 3-5 on four (with four GPUs visible).

More on this task: [training speed](lafan1_speed.md), [the world models beside Steel](lafan1_steel.md),
[ablations](../ablations.md).

## Results

Root-relative MPJPE is the mean distance of the tracked bodies to the reference after each side's root position is removed; the
root's rotation stays ([all measures](../leaderboard.md#what-the-errors-mean)). The study's files call it `mpjpe_l` and
MPJPE-local.

**In short:** SuperTrack has the lower pose error (10.8 against 16.4 mm) and SuperMimic the higher return (0.913 against
0.899), both with the MLP.

With the Transformer the order is the same (11.4 against 17.4 mm, 0.904 against 0.890); in the same 3 h it runs 70 and
39 % of the MLP's iterations and scores 0.009 below it in return (the table below). Under 2 m/s pushes SuperTrack-RF
fails fewer clips than SuperTrack's MLP (14.7 against 21.7 of 40) and is level with SuperMimic-RF.

For speed, the fast configurations take 4.13 and 3.52 min on one GPU, and 1.47 and 1.42 min on four. Where return 0.82 is first reached,
SuperTrack's root-relative MPJPE is lower (22.4 against 27.0 mm on one GPU, 21.9 against 26.9 mm on four).

### The most accurate configurations, MLP

The most accurate configurations with the MLP world model: seeds 12-14, 3 h on one A100 40GB SXM4 each. Each is its
algorithm's configuration for the time to return 0.82 (SuperMimic's MLP with action noise 0.1), trained 3 h with the
learning rate's cosine over the 3 h ([how they were
chosen](../../benchmarks/g1_lafan1_tracking/results.md#the-most-accurate-configurations); every seed:
[results](../../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).

The last column gives Welch 95% intervals of the difference. The two differ where the interval excludes 0. **Bold**: the better value, where
the two ranges (mean ± standard deviation) do not overlap.

| MLP world model | SuperTrack | SuperMimic | SuperTrack - SuperMimic |
|---|---|---|---|
| normalized return | 0.899 ± 0.003 | **0.913 ± 0.002** | -0.015 [-0.020, -0.009] |
| failed clips (of 40) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| MPJPE, root-relative (mm) | **10.8 ± 0.2** | 16.4 ± 0.3 | -5.6 [-6.2, -5.0] |
| joint-angle error (deg) | **2.10 ± 0.07** | 2.93 ± 0.04 | -0.83 [-0.96, -0.70] |
| failed clips under root pushes of 1 m/s every 2 s | 2.7 ± 0.6 | 3.0 ± 1.0 | -0.3 [-2.4, +1.7] |
| failed clips under root pushes of 2 m/s every 2 s | 21.7 ± 0.6 | **11.7 ± 1.5** | +10.0 [+6.7, +13.3] |
| iterations in 3 h | 63,284-63,381 | 66,912-66,946 | |

Checkpoints of these configurations' runs on seeds 7-9: [Hugging Face](https://huggingface.co/frankzydou/ndm-gym)
(`g1_lafan1_tracking/supertrack-mlp-accurate/`, `supermimic-mlp-accurate/`; non-commercial use, as LAFAN1).

### RWM beside SuperTrack and SuperMimic

RWM is the Robotic World Model ([Li et al., 2025](https://arxiv.org/abs/2501.10100)). It runs its authors' code,
[leggedrobotics/rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm/tree/5d9688892099b10b30a2860e2179d5b74f867a8a) at
commit `5d9688892` of 7 December 2026, unmodified. The tag `rwm-v2.0` has moved to a newer commit since. This library adds the
task through that code's own extension points. The simulator, the data and the scoring are the same. The added code is not in
this repository yet.

Its world model is a recurrent network with an ensemble of five heads. No gradient passes through it into the policy. The policy
first learns in the simulator, 1.6 h, while the model is fitted. In the second part it learns from rollouts that the model
imagines, with a third of its samples still from the simulator.

One A100 40GB SXM4 a run. SuperTrack's and SuperMimic's configurations are the MLP's above, seeds 12-14; RWM has seeds 6-8 ([every
seed](../../benchmarks/g1_lafan1_tracking/results.md#rwm-beside-supertrack-and-supermimic)). **Bold**: the best value, where its
range (mean ± standard deviation) overlaps no other.

| | SuperTrack | SuperMimic | RWM | RWM, trained on |
|---|---|---|---|---|
| training time | 3 h | 3 h | 3 h | 7.7 ± 0.5 h |
| normalized return | 0.899 ± 0.003 | **0.913 ± 0.002** | 0.578 ± 0.001 | 0.607 ± 0.007 |
| failed clips (of 40) | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.0 ± 0.6 | 14.4 ± 0.8 |
| MPJPE, root-relative (mm) | **10.8 ± 0.2** | 16.4 ± 0.3 | 52.0 ± 2.4 | 54.9 ± 3.1 |
| joint-angle error (deg) | **2.10 ± 0.07** | 2.93 ± 0.04 | 7.33 ± 0.11 | 7.91 ± 0.14 |

- **How the numbers are read:** SuperTrack's and SuperMimic's are the mean of three evaluations of each run's last checkpoint.
  RWM's checkpoints, one every 500 iterations of the second part, are evaluated four times each. Its numbers after 3 h lie on the
  straight line between the checkpoints before and after that time; where its runs stop, they are the mean of the last
  checkpoint's four evaluations.
- **RWM's two columns** are the same three runs and belong together. Its setting was chosen at 6.2 h of training, not at 3 h. In
  the last column it had more time than the other two methods.
- **Where RWM's runs stop:** at the first checkpoint, from iteration 3,500 of the second part on, at which the best return so far
  had gained less than 0.01 in the last 1,500 iterations. The rule was fixed beforehand.
- **From 3 h on** RWM's return rises and fewer clips fail, but the mean pose error grows from 52.0 to 54.9 mm. None of its three
  runs reaches return 0.82; the best checkpoint has 0.619.
- **Tuning:** SuperTrack had 17 long runs and SuperMimic 18, of 3 h or a little less. RWM had 21 of about 6.2 h, four of them with
  the state it reports, and a shorter one. In the other 17 its network also read the robot's position and heading, which its
  authors' examples leave out. SuperTrack and SuperMimic also had 64 and 63 short runs, tests with several seeds, a new start from
  BlinkMimic's released recipe, and faster code: their 3 h hold about five times the iterations of their own earlier code.
- **What the numbers say:** they describe these implementations at these budgets on the training clips. They do not rank the
  algorithms. A failed clip's pose and joint-angle errors are means up to the failure.

<a name="the-rigidformer-beside-the-mlp"></a>

### The Transformer beside the MLP

Transformer: the small Transformer's configurations, 3 h each on one A100 40GB SXM4, seeds 12-14, beside the MLP's; the four
ran at once on one node ([how they were chosen](../../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).

Each algorithm's MLP stands beside its Transformer. **Bold**: the better value, where the two ranges
(mean ± standard deviation) do not overlap.

| 3 h, seeds 12-14 | SuperTrack, MLP | SuperTrack-RF | SuperMimic, MLP | SuperMimic-RF |
| --- | --- | --- | --- | --- |
| normalized return | **0.899 ± 0.003** | 0.890 ± 0.003 | **0.913 ± 0.002** | 0.904 ± 0.002 |
| failed clips (of 40) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| MPJPE, root-relative (mm) | **10.8 ± 0.2** | 11.4 ± 0.1 | **16.4 ± 0.3** | 17.4 ± 0.3 |
| joint-angle error (deg) | 2.10 ± 0.07 | 2.09 ± 0.03 | **2.93 ± 0.04** | 3.19 ± 0.01 |
| failed clips under root pushes of 1 m/s every 2 s | 2.7 ± 0.6 | 3.3 ± 2.1 | 3.0 ± 1.0 | 3.0 ± 1.0 |
| failed clips under root pushes of 2 m/s every 2 s | 21.7 ± 0.6 | **14.7 ± 2.3** | 11.7 ± 1.5 | 12.3 ± 2.9 |
| iterations in 3 h | 63,284-63,381 | 44,142-44,346 | 66,912-66,946 | 26,168-26,282 |

Transformer minus MLP (Welch 95% intervals): return -0.009 [-0.016, -0.002] (SuperTrack) and -0.009 [-0.014, -0.004]
(SuperMimic); MPJPE +0.6 mm [+0.2, +0.9] and +1.0 mm [+0.4, +1.6]. SuperTrack-RF's joint angle is level with its MLP's
(-0.01° [-0.15, +0.13]).

Under 2 m/s pushes SuperTrack-RF fails fewer clips than SuperTrack's MLP: -7.0 [-12.3, -1.7] of 40. SuperTrack-RF minus
SuperMimic-RF: return -0.014 [-0.021, -0.008], MPJPE -6.0 mm [-6.6, -5.5], 2 m/s pushes +2.3 clips [-3.7, +8.4] (level).

### The tuning rounds' configurations

The table below: the configurations selected by the tuning rounds (SuperMimic's with action noise 0.3), seeds 1-3, 3 h
on one A100 without the speed options; mean ± std over seeds, each seed the average of three standard evaluations (push
rows: one push test). H100 results and diagnostics: [`results.md`](../../benchmarks/g1_lafan1_tracking/results.md).

Checkpoints: [Hugging Face](https://huggingface.co/frankzydou/ndm-gym) (`g1_lafan1_tracking/`; non-commercial use, as
LAFAN1).

<!-- results:begin -->
| | SuperTrack | SuperMimic |
|---|---|---|
| normalized return | 0.832 ± 0.009 | 0.824 ± 0.013 |
| failed clips (of 40) | 0.9 ± 0.8 | 1.2 ± 1.2 |
| MPJPE, root-relative (mm) | **20.0 ± 0.7** | 28.4 ± 0.5 |
| joint-angle error (deg) | **2.32 ± 0.06** | 4.89 ± 0.03 |
| root-orientation error (rad) | 0.059 ± 0.003 | **0.051 ± 0.004** |
| body-velocity error (m/s) | 0.224 ± 0.006 | **0.203 ± 0.003** |
| failed clips under root pushes of 1 m/s every 2 s | 7.7 ± 2.3 | **1.7 ± 0.6** |
| failed clips under root pushes of 2 m/s every 2 s | 24.7 ± 1.2 | **9.3 ± 1.2** |
| iterations in 3 h | 12,670 | 13,540 |
<!-- results:end -->

**Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

## Clips

<!-- videos:begin -->
<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/final/grid.webp" alt="SuperTrack tracking six LAFAN1 clips, with the MLP world model and with the Transformer" width="773"/></p>
<p align="center"><i>SuperTrack: MLP, the tuning rounds' configuration, seed 2; Transformer, every speed option, seed 8 (12,677 iterations).<br>3 h checkpoints on an A100; one clip per motion category, its 10 s with the most motion. Blue ghost: the reference.</i></p>
<!-- videos:end -->
<p align="center"><sub>Renders of LAFAN1 motions (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0; <a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">https://github.com/ubisoft/ubisoft-laforge-animation-dataset</a>), retargeted to the G1 (LAFAN1 Retargeting Dataset), resampled, cut to 10 s and rendered. For non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## Commands

```bash
bash tools/download_data.sh    # LAFAN1 G1 retargets (CC BY-NC-ND 4.0) and the G1 description, checked against tools/download_data.sha256
ndm-train --algo supertrack --log_dir logs/st
ndm-eval --run_dir logs/st --watch
```

```bash
# the most accurate configurations: each fastest configuration (the Training speed page) trained 3 h with the learning
# rate's cosine over the 3 h; SuperMimic's MLP with action noise 0.1 in place of 0.3 (with 0.3 its return falls late)
H3="--max_hours 3 --iterations 1000000 --ckpt_every 2000 --lr_decay_hours 3"
ndm-train --config lafan1-supertrack-fast $H3                      # --config lafan1-supertrack-accurate, about 63,320 iterations in 3 h
ndm-train --config lafan1-supermimic-fast --action_noise 0.1 $H3   # --config lafan1-supermimic-accurate, about 66,930
# the Transformer world model: the small Transformer's configurations, 3 h with the cosine over the 3 h (ndm-train --config list prints them)
ndm-train --config lafan1-supertrack-rf-accurate                  # about 44,260 iterations in 3 h
ndm-train --config lafan1-supermimic-rf-accurate                  # about 26,230
```

Training, evaluation, videos and offline fits step by step: [Quickstart](../quickstart.md).

## Setup

The Unitree G1 (29 DoF, `ndm_gym/robots/g1.py`) tracks 40 retargeted LAFAN1 clips using SuperMimic's setup
(`ndm_gym/tasks/tracking.py`). SuperTrack and SuperMimic train the policy through imagined rollouts of the learned world
model. The simulator and world models share observations, analytic reward and terminations.

Domain randomization covers friction, joint calibration and the torso's center of mass. `--clips` selects clips from a
file (one name per line); `--motion_dir` reads another directory of retargeted CSVs.

Records: [`results.md`](../../benchmarks/g1_lafan1_tracking/results.md),
[ablations](../../benchmarks/g1_lafan1_tracking/ablations.md). The world models as the simulator, timed beside Steel and
MuJoCo Warp: [results](../../benchmarks/steel/results.md). Training on Steel in MuJoCo Warp's place:
[results](../../benchmarks/steel/results.md#training-on-steel). On clips not seen in training, the MLP and the
Transformer show no significant difference for either algorithm (3 h, seeds 7-9):
[every seed](../../benchmarks/g1_lafan1_tracking/results.md#unseen-motions-the-four-accurate-configurations-at-3-h).
