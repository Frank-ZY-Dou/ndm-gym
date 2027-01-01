# Hand-object tracking

Contributed by [Dechen Gao](https://github.com/gaodechen) ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
[#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
[#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18), [#23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)): the task
with SuperMimic on it, three hands (the XHand, the Allegro hand and the Inspire hand) and eight tasks, one of them with
two hands at once, the five more tasks' results, and the task for NablaPO on NablaEngine.

A floating hand tracks human grasp-and-lift demonstrations on MuJoCo-Warp: the XHand, the Allegro hand and the Inspire
hand, each on an apple, a spray bottle and a can. The reference is [SPIDER](https://github.com/facebookresearch/spider)'s
kinematic retarget of the captured hand and of the object's pose.

**SuperTrack has the lower object error on all three hands. The fastest configuration depends on the hand.**

| goal | configuration | apple | spray bottle | can |
|---|---|---:|---:|---:|
| **Inspire** | | | | |
| most accurate: object error, mm | `hand-supertrack-fast` | 2.5 | 1.4 | 2.8 |
| fastest, one GPU: min | `hand-supertrack-fast` | 0.9 | 0.8 | 1.5 |
| fastest, three GPUs: min | `hand-supertrack-fast` | 0.7 | 0.5 | 0.8 |
| **Allegro** | | | | |
| most accurate: object error, mm | `hand-supertrack-fast` | 2.6 | 1.5 | 2.6 |
| fastest, one GPU: min | `hand-supermimic-fast` | 1.0 | 0.9 | 1.2 |
| fastest, three GPUs: min | `hand-supermimic-fast` | 0.7 | 0.7 | 0.9 |
| **XHand** | | | | |
| most accurate: object error, mm | `hand-supertrack-fast` | 2.9 | 1.6 | 2.3 |
| fastest, one GPU: min | `hand-supermimic-fast` | 0.8 | 0.8 | 1.0 |
| fastest, three GPUs: min | `hand-supermimic-fast` | 0.6 | 0.7 | 0.8 |

`--config` of `train_hand` takes the name, and `--clip` takes the clip. Each row adds options of its own, listed here. All rows train with
smooth targets.

<details markdown="1">
<summary>Every option of these configurations, with the other algorithm's results</summary>

| hand | goal | configuration (`train_hand`, add `--clip`) | result: apple / spray bottle / can |
|---|---|---|---|
| Inspire | most accurate | `--config hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 20000` | object 2.5 / 1.4 / 2.8 mm at 99.9-100 %; `hand-supermimic-accurate` with [HOI's optimizer options](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), `--target_rate_w 12.5 --noise_free_frac 0.25`, 4.9 / 2.9 / 3.6 mm at 100 % |
| | fastest, one GPU | `--config hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25` with the speed options | 0.9 / 0.8 / 1.5 min, every run, mean 1.04 min, object 2.5 mm; `hand-supermimic-accurate` with HOI's optimizer options and `--target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 0.95 --ckpt_every 200` mean 2.09 min, 3.9 mm |
| | fastest, three GPUs | `--config hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25` with the speed options and `--layout AWL` | 0.7 / 0.5 / 0.8 min, every run, mean 0.68 min, object 2.5 mm; `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 1` mean 1.40 min, 3.7 mm |
| Allegro | most accurate | `--config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000` | object 2.6 / 1.5 / 2.6 mm at 99.6-100 %; `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000` 3.7 / 3.3 / 3.7 mm at 99.7-100 % |
| | fastest, one GPU | `--config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4` with the speed options | 1.0 / 0.9 / 1.2 min, every run, mean 1.02 min, object 3.3 mm; `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean` mean 1.72 min with the lower object error, 2.0 mm |
| | fastest, three GPUs | `--config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4` with the speed options and `--layout AWL` | 0.7 / 0.7 / 0.9 min, every run, mean 0.76 min, object 3.2 mm; `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean` mean 0.91 min with the lower object error, 2.1 mm |
| XHand, smooth targets | most accurate | `--config hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000` | object 2.9 / 1.6 / 2.3 mm at 100 %; `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000` 3.6 / 2.2 / 3.8 mm |
| | fastest, one GPU | `--config hand-supermimic-fast --wm_batches 2 --target_rate_w 4` with the speed options | 0.8 / 0.8 / 1.0 min, every run, mean 0.86 min, object 3.5 mm; `hand-supertrack-fast --st_cost_mean --target_rate_w 4` mean 0.93 min, 2.5 mm, outside the motion check (2.01 times) |
| | fastest, three GPUs | `--config hand-supermimic-fast --wm_batches 2 --target_rate_w 4` with the speed options and `--layout AWL` | 0.6 / 0.7 / 0.8 min, every run, mean 0.69 min, object 3.4 mm; `hand-supertrack-fast --st_cost_mean --target_rate_w 4` mean 0.62 min, 2.2 mm, outside the motion check (2.03 times) |

</details>

## Results

**In short:** SuperTrack's configurations have the lower object error on all three hands. The fingertip error is lower
with SuperTrack on four of the nine pairs of hand and clip and with SuperMimic on five; its mean rises with the penalty
for both algorithms on every hand (the smooth-targets table below).

With the speed options, the lower mean time to the target over the nine runs, among the rows that pass the motion check,
is:

- XHand: SuperMimic's on one GPU and on three (0.86 and 0.69 min), the only timed rows that pass. SuperTrack's took 0.93
  and 0.62 min; its targets' change is 2.01 and 2.03 times the reference's, over the bound of 2.
- Inspire hand: SuperTrack's on one GPU (1.04 against 2.09 min) and on three (0.68 against 1.40 min).
- Allegro hand: SuperMimic's on one GPU (1.02 against 1.72 min) and on three (0.76 against 0.91 min); SuperTrack's object
  error is the lower there (2.0 against 3.3 mm and 2.1 against 3.2 mm).

The mean time to the target over the nine runs of a hand (a run that does not reach it counts at its whole training time), and the object
error at 6,000 iterations:

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **minutes to the target, one GPU&nbsp;↓** | | |
| Inspire | 1.04 | 2.09 |
| Allegro | 1.72 | 1.02 |
| XHand | 0.93 | 0.86 |
| **minutes to the target, three GPUs&nbsp;↓** | | |
| Inspire | 0.68 | 1.40 |
| Allegro | 0.91 | 0.76 |
| XHand | 0.62 | 0.69 |
| **object error, one GPU, mm&nbsp;↓** | | |
| Inspire | 2.5 | 3.9 |
| Allegro | 2.0 | 3.3 |
| XHand | 2.5 | 3.5 |
| **object error, three GPUs, mm&nbsp;↓** | | |
| Inspire | 2.5 | 3.7 |
| Allegro | 2.1 | 3.2 |
| XHand | 2.2 | 3.4 |

The most accurate configurations, hand by hand (mean ± SD over the training seeds):

### XHand

|  | reference's targets | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **object position error, mm&nbsp;↓** | | | |
| apple | 20.0 | **2.9 ± 0.0** | 3.6 ± 0.2 |
| spray bottle | 198.5 | **1.6 ± 0.0** | 2.2 ± 0.1 |
| can | 105.0 | **2.3 ± 0.1** | 3.8 ± 0.2 |
| **fingertip error, mm&nbsp;↓** | | | |
| apple | 26.6 | **5.2 ± 0.4** | 6.3 ± 0.6 |
| spray bottle | 29.8 | 6.0 ± 0.1 | **5.8 ± 0.1** |
| can | 32.9 | 7.7 ± 1.0 | 7.2 ± 0.4 |
| **success, %&nbsp;↑** | | | |
| apple |  | 100.0 | 100.0 |
| spray bottle |  | 100.0 | 100.0 |
| can |  | 100.0 | 100.0 |

Seeds 0-2. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

### Allegro hand

|  | reference's targets | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **object position error, mm&nbsp;↓** | | | |
| apple | 98.3 | **2.6 ± 0.1** | 3.7 ± 0.2 |
| spray bottle | 135.7 | **1.5 ± 0.0** | 3.3 ± 0.3 |
| can | 173.6 | **2.6 ± 0.4** | 3.7 ± 0.6 |
| **fingertip error, mm&nbsp;↓** | | | |
| apple | 20.1 | **6.7 ± 0.3** | 9.0 ± 1.7 |
| spray bottle | 19.5 | 9.4 ± 0.4 | **7.7 ± 0.2** |
| can | 21.4 | **7.6 ± 0.3** | 8.4 ± 0.3 |
| **success, %&nbsp;↑** | | | |
| apple |  | 100.0 | 100.0 |
| spray bottle |  | 100.0 | 99.9 |
| can |  | 99.6 | 99.7 |

Seeds 0-2 and 17-19.

### Inspire hand

|  | reference's targets | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **object position error, mm&nbsp;↓** | | | |
| apple | 97.1 | **2.5 ± 0.0** | 4.9 ± 0.5 |
| spray bottle | 29.9 | **1.4 ± 0.0** | 2.9 ± 0.4 |
| can | 160.2 | **2.8 ± 0.2** | 3.6 ± 0.1 |
| **fingertip error, mm&nbsp;↓** | | | |
| apple | 13.9 | 8.7 ± 0.6 | 10.8 ± 2.1 |
| spray bottle | 17.2 | 6.0 ± 0.0 | 5.7 ± 0.4 |
| can | 18.3 | 10.4 ± 0.9 | **6.7 ± 1.1** |
| **success, %&nbsp;↑** | | | |
| apple |  | 100.0 | 100.0 |
| spray bottle |  | 100.0 | 100.0 |
| can |  | 99.9 | 100.0 |

Seeds 20-22.

### How the numbers were made

Means over the training seeds (XHand and its time rows 0-2, Allegro 0-2 and 17-19 and its time rows 32-34, Inspire 20-22
and its time rows 0-2) on A100 40GB GPUs, each timed run alone on its GPU or its three GPUs.

Object: position error over 256 perturbed starts once converged, at the first checkpoint from 6,000 iterations on (every
1,000) with a success rate of at least 0.99 and an object error less than 3 % better than 2,000 iterations earlier, both
read on 64 other starts, at most 20,000 iterations (the runs' stops: [results](../../benchmarks/xhand_tracking/results.md)).

Time: minutes to a success rate of 0.99 with the object within 10 mm, with the speed options and a warm compile cache (a
configuration's first run on a machine compiles for about 3 minutes more): `--compile_updates --elementwise_3x3
--combo_kernels --wm_palm_fk --compile_collect --autotune_gemm`, SuperMimic also `--sm_reuse_input`, SuperTrack also
`--st_no_imag_r`; the time rows give the object error at 6,000 iterations.

The table's configuration has the lower mean over its runs among those that pass the motion check (below).

On the Allegro hand and the Inspire hand each algorithm had four candidates timed per layout, a fast configuration and
its most accurate one, each with `--bptt_decay` 1 and 0.95; its row is the fastest of the four that passes the motion
check. Every row trains with smooth targets (below). Per phase and every run:
[results](../../benchmarks/xhand_tracking/results.md).

- **Reference targets:** the reference's joint positions as the position targets, from the policies' perturbed starts.
- **XHand:** SuperTrack `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000`, SuperMimic
  `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, each run at its stop checkpoint.
- **Allegro:** SuperTrack `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000`, SuperMimic
  `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, each run at its stop checkpoint.
- **Inspire:** SuperTrack `hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25
  --iterations 20000`, SuperMimic `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25`,
  each run at its stop checkpoint.

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/grid.webp" alt="The XHand, the Allegro hand and the Inspire hand tracking the apple, the spray bottle and the can with SuperTrack and SuperMimic; the Inspire hand's can and SuperTrack's XHand apple are empty" width="100%"/></p>
<p align="center"><i>Three hands on the apple, the spray bottle and the can, with SuperTrack and with SuperMimic, trained with smooth targets (half speed, the reference in blue).<br>From the unperturbed start, a tile holding its last frame; the Inspire hand's can and SuperTrack's XHand apple have no animation (<a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/xhand_tracking/results.md#the-readmes-animations">which runs, and why</a>).</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retargets of HRDexDB, OakInk and DexYCB demonstrations, with their object meshes and SPIDER's models of the XHand, the Allegro hand and the Inspire hand, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

### More tasks

The mustard bottle and the mug on the three hands, stir beaker and pour tube (OakInk2's `hold` of a tube) on the XHand,
and making tea with two of each hand in one state.

With `ALGO`, `run.sh` takes an algorithm's arguments for a hand and a task from
[`settings.json`](../../benchmarks/xhand_tracking/settings.json): on the apple, the spray bottle and the can its one-GPU time
configuration of the [recommended settings](../settings.md), without the speed options; on the five more tasks
each pair's reported configuration: both algorithms from each hand's configuration of record with the target-rate
penalty and one kept single change, from a tuning round of the same size for both (four changes of options they share,
four of each one's own), read on seeds other than the reported ones
([results](../../benchmarks/xhand_tracking/results.md#more-tasks)).

Their commands appear under [Hands](#hands).

| goal | configuration (`train_hand`, add `--clip`) | result: of the 11 hand-task pairs |
|---|---|---|
| every seed at a success rate of 0.99, a run within the motion check's bounds | SuperTrack: [`settings.json`](../../benchmarks/xhand_tracking/settings.json)'s `supertrack` | every seed at 0.99 or more on 7; a run within the bounds on 8 |
| | SuperMimic: [`settings.json`](../../benchmarks/xhand_tracking/settings.json)'s `supermimic` | every seed at 0.99 or more on 8; a run within the bounds on 9 |

Training seeds 0-2, last checkpoint, 256 perturbed starts, L40S GPUs.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/more_tasks.webp" alt="The XHand, the Allegro hand and the Inspire hand on the mustard bottle and the mug with SuperTrack and SuperMimic" width="76%"/>
<img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/tool_use.webp" alt="The XHand stirring a beaker and holding a tube with SuperTrack and SuperMimic" width="76%"/>
<img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/tea.webp" alt="Two XHands, two Allegro hands and two Inspire hands making tea with SuperTrack and SuperMimic" width="76%"/></p>
<p align="center"><i>The five more tasks with their reported configurations (half speed, the reference in blue, from the unperturbed start): per cell the run with the lowest object error among those within the motion check's bounds, or where none is, among those that succeed. Outside the bounds, though succeeding: XHand SuperTrack stir beaker; XHand SuperMimic stir beaker; Allegro SuperTrack mug; Inspire SuperTrack mug; Inspire SuperMimic mug.</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retargets of DexYCB, OakInk2 (CC BY-SA 4.0) and GigaHands (CC BY-NC 4.0) demonstrations, with their object meshes and SPIDER's models of the three hands; the OakInk2 renders under CC BY-SA 4.0, the others for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## Why smooth targets

A policy's action is an offset about the next reference pose. Nothing in SuperTrack's loss, and only a weak term in SuperMimic's reward
(`w_action_rate`, 0.05 times the actions' mean squared change), tied one step's offset to the next. As a result, the fingers' position
targets could jump back and forth at every control step.

The target-rate penalty (`--target_rate_w`) charges each step's change of the policy's offsets, each joint's over its
tracking kernel's width, squared: a jump costs, following the reference does not.

SuperTrack's loss takes the cost as its mean over the imagined window (`--st_cost_mean`), the scale of its tracking
terms, so that it weighs against them as in the reward. The weight is 4 on the XHand and on the Allegro hand and 12.5 on
the Inspire hand, whose reference moves its joints least per step (0.0075 rad against 0.0133 and 0.0135).

On the Inspire hand a quarter of the worlds collects without the exploration noise (`--noise_free_frac 0.25`), so that
the states the policy reaches without it are in the replay and among the imagined rollouts' starts.

The three measures without and with the penalty:

| | without | with | reference |
|---|---:|---:|---:|
| **share of finger-joint velocity power above 5 Hz, %&nbsp;↓** | | | |
| XHand, SuperTrack | 35.0 | 3.2 | 2.4 |
| XHand, SuperMimic | 37.3 | 1.4 | 2.4 |
| Allegro, SuperTrack | 30.5 | 3.8 | 2.3 |
| Allegro, SuperMimic | 28.3 | 3.6 | 2.3 |
| Inspire, SuperTrack | 43.0 | 2.4 | 3.1 |
| Inspire, SuperMimic | 36.1 | 3.1 | 3.1 |
| **object error, mm&nbsp;↓** | | | |
| XHand, SuperTrack | 2.01 | 2.27 | |
| XHand, SuperMimic | 3.21 | 3.20 | |
| Allegro, SuperTrack | 2.09 | 2.24 | |
| Allegro, SuperMimic | 4.68 | 3.57 | |
| Inspire, SuperTrack | 1.91 | 2.23 | |
| Inspire, SuperMimic | 4.13 | 3.80 | |
| **fingertips, mm&nbsp;↓** | | | |
| XHand, SuperTrack | 5.39 | 6.28 | |
| XHand, SuperMimic | 6.00 | 6.42 | |
| Allegro, SuperTrack | 7.13 | 7.90 | |
| Allegro, SuperMimic | 7.96 | 8.38 | |
| Inspire, SuperTrack | 6.16 | 8.37 | |
| Inspire, SuperMimic | 6.30 | 7.73 | |

The share is the mean of the finger joints' shares (without: seed 0 of each clip; with: all the row's runs). Without:
the same configuration without the penalty (the Inspire hand's also without the noise-free worlds), nine runs, seeds
0-2, stopped by the same rule.

Every row of the table passes the motion check: the finger joints' share, their jerk and the targets' change per step at
most 2, 1.5 and 2 times the reference's (`tools/hand_motion_check.py`; on the Allegro and the Inspire hand the share
weighted by the joints' power, the mean of the joints' shares beside,
[results](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)).

Of the XHand's time rows SuperTrack's do not pass (its targets' change 2.01 and 2.03 times the reference's) and
SuperMimic's do.

## The runs

- **Hands:** the XHand; with the same code, the Allegro hand (16 finger joints, four fingers) and the Inspire hand
  (12 finger joints), from SPIDER's retargets to them, read from their scenes (`ndm_gym/robots/hands.py`).
- **Runs:** 2,048 worlds on one A100 40GB, until converged for accuracy and 6,000 iterations for time; the checkpoint at the stop
  (the last one of the timed runs) plays 256 rollouts of the whole clip from perturbed starts.
- **XHand:** SuperTrack with `--lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights`, SuperMimic with its
  defaults, each chosen from its own tuning runs by the same rule ([results](../../benchmarks/xhand_tracking/results.md)). With
  smooth targets, each algorithm's configuration with the lowest object error among its candidates, the same rule for
  both, and the penalty ([with the penalty](../../benchmarks/xhand_tracking/results.md#the-xhand-with-the-target-rate-penalty)).
- **Allegro and Inspire:** each algorithm trained its two XHand configurations (fast and accurate) and the changes that a
  screen of four single changes of its own chose by the same rules ([more hands](../../benchmarks/xhand_tracking/results.md#more-hands));
  with smooth targets, each algorithm's configuration with the lowest object error among its candidates
  ([which](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)), the same rule for
  both, and the penalty (the Inspire hand's also with `--noise_free_frac 0.25`).

## Training speed

### Why the speed options are fast

About 90 % of an iteration is the GPU work of two update graphs, the world model's
and the policy's. Outside their matrix products, that time is the number of kernels, not their arithmetic. The speed
options:

- compile the updates' remaining eager parts and the collection step into fewer fused kernels (the collection's 1,130
  kernels become 347), and launch small independent kernels together;
- time cuBLAS against compiled matrix products per shape and keep the faster;
- give the world model the palm's kinematics alone, the only part of them it reads.

Results are equal up to rounding; each option is off by default ([options](#systems-options)). Per
iteration on the Allegro hand's apple, without the penalty (one A100 40GB, ms):

| phase | SuperTrack | SuperTrack, speed options | SuperMimic | SuperMimic, speed options |
|---|---|---|---|---|
| collection | 9.0 | 7.8 | 10.8 | 8.3 |
| world model's updates | 42.7 | 24.7 | 42.9 | 25.2 |
| policy's update (SuperMimic's with the critic's) | 41.2 | 24.8 | 61.8 | 33.9 |
| iterations/s | 10.6 | 17.2 | 8.6 | 14.7 |

On this clip the iterations/s rise 1.6x (SuperTrack) and 1.7x (SuperMimic). The time rows with smooth targets use the speed
options ([every run](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty));
times before them, without the penalty: the [XHand](../../benchmarks/xhand_tracking/results.md#training-time) and the
[Allegro and Inspire hand](../../benchmarks/xhand_tracking/results.md#time-to-the-target-6000-iterations).

**Three GPUs** (`--layout AWL`): the collection with the simulator, the world model's updates and the policy's update
run at once, each on its own GPU and on the others' results of the previous iteration. An iteration then takes about as
long as its slowest step instead of their sum.

Per phase on the Allegro hand's apple, without the penalty, three A100 40GB (ms, the phases timed one after another):

| phase | SuperTrack | SuperMimic |
|---|---|---|
| collection | 12.3 | 13.2 |
| world model's updates | 24.9 | 26.8 |
| policy's update (SuperMimic's with the critic's) | 24.6 | 33.3 |
| exchange between the GPUs | 1.5 | 1.4 |
| iterations/s, the steps at once | 39.6 | 29.6 |

Reading the previous iteration's results changes the training, so a configuration's runs on three GPUs differ from its runs on
one ([the time rows](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)
give each layout's).

### Training through an exact simulator

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO) has no hand task.
[`benchmarks/xhand_tracking/nablapo/`](../../benchmarks/xhand_tracking/nablapo/) adds one, `dexhand`, as a task family that its
unmodified trainer loads: this task written again for NablaEngine, whose analytic gradients of the step the trainer uses.

Minutes to the target, not engineered:

| | apple | spray bottle | can |
|---|---:|---:|---:|
| XHand | 0.25 | 0.25 | 0.57 |
| Allegro | 0.27 | 0.48 | 13.80 |
| Inspire† | 0.57 | 0.47 | 5.26 |

- **Configuration:** the learner from NablaPO's interaction demo with named changes, one configuration per hand
  ([`configs/`](../../benchmarks/xhand_tracking/nablapo/configs/)). Mean of the 3 seeds 0-2 on one GH200 120GB.
- **Target:** a success rate of 0.99 or more with the object within 10 mm over 256 perturbed starts, read at the first evaluation from which
  every later one stays there. A run that never stays there counts at its full training time.
- **First time at the target:** 0.22-1.40 min in all 27 runs.

This is the time on the trainer's clock, from its first update with the evaluations outside it, not an engineered path.

On the can the target is reached early (mean 0.90 min on the Allegro hand, 1.20 min on the Inspire hand) but not held:
the Allegro hand's seeds hold it from 13.78 and 3.61 min and one never does (it ends at 98.8 %), and one Inspire seed
from 13.14 min. †The Inspire hand's runs are outside the motion check (their targets change 1.76-3.27 times the
reference's); the XHand's and the Allegro hand's 18 runs pass it.

The policies are trained in NablaEngine, so the minutes stand beside the table and are not ranked with it; scored by
`ndm_gym.evaluate_hand` itself on MuJoCo Warp, which they never saw, all 27 last actors read a success rate of 99.6 % or
more with the object within 4.8 mm ([details](../../benchmarks/xhand_tracking/results.md#nablapo-on-nablaengine), [the task
beside this library's](../algorithms/nablapo.md#6-the-hand-tasks)).

## Commands

```bash
pip install -e '.[hand]'                               # MuJoCo-Warp
python tools/download_hand_clips.py                    # benchmark clips into data/spider

# one clip: train (SuperTrack, then SuperMimic), evaluate beside the reference targets, render the rollout over the reference
CLIP=data/spider/processed/hrdexdb_24f/xhand/right/apple-0/0
python -m ndm_gym.train_hand --clip $CLIP --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights \
       --log_dir logs/apple_st
python -m ndm_gym.train_hand --clip $CLIP --log_dir logs/apple_sm
python -m ndm_gym.evaluate_hand --ckpt logs/apple_st/last.pt --out logs/apple_st/evaluation
python tools/render_hand.py --clip $CLIP --rollout logs/apple_st/evaluation/rollout.npz --out apple_st.mp4

# a task and seed of the benchmark (benchmarks/xhand_tracking/tasks.json): SuperTrack, then SuperMimic's defaults
benchmarks/xhand_tracking/run.sh apple 0             # train, evaluate and render one task and seed (SuperMimic's defaults)
benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/xhand_st --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights
benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/xhand_sm
```

Another hand of the task list, or two hands at once: [Hands](#hands).

The measured configurations with every option written out:

```bash
HAND_SYSTEMS="--fused_adam --reset_masked --no_sync --compile_eager --collect_graph --update_graphs"
CLIP=data/spider/processed/hrdexdb_24f/xhand/right/apple-0/0
python -m ndm_gym.train_hand --clip $CLIP --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights \
       $HAND_SYSTEMS --seed 0 --log_dir logs/xhand_tracking/apple_st_s0      # seeds 0-2
python -m ndm_gym.train_hand --clip $CLIP $HAND_SYSTEMS --seed 0 --log_dir logs/xhand_tracking/apple_sm_s0   # seeds 0-2
# the XHand with smooth targets, each algorithm's most accurate configuration; the reported runs stopped once converged,
# at 6,000-11,000 iterations (each run's on the results page; --iterations that many stops there)
python -m ndm_gym.train_hand --config hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/xhand_smooth/apple_st_s0   # seeds 0-2
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/xhand_smooth/apple_sm_s0   # seeds 0-2
# the motion check of a run: its evaluation with the targets, then the measures against the reference
python -m ndm_gym.evaluate_hand --ckpt logs/xhand_smooth/apple_st_s0/last.pt --out logs/xhand_smooth/apple_st_s0/evaluation --save_targets
python tools/hand_motion_check.py st=logs/xhand_smooth/apple_st_s0/evaluation
# the Allegro hand: the clip's path chooses the hand; each algorithm's most accurate configuration on it (the Inspire hand's: the table above);
# the reported runs stopped once converged, at 6,000-20,000 iterations (each run's on the results page; --iterations that many stops there)
CLIP=data/spider/processed/hrdexdb_24f/allegro/right/apple-0/0
python -m ndm_gym.train_hand --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/allegro/apple_st_s0   # seeds 0-2 and 17-19
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/allegro/apple_sm_s0   # seeds 0-2 and 17-19
# the time configurations: the speed options, SuperMimic also --sm_reuse_input, SuperTrack also --st_no_imag_r (the XHand's:
# hand-supertrack-fast --st_cost_mean --target_rate_w 4, outside the motion check, and hand-supermimic-fast --wm_batches 2
# --target_rate_w 4; the Inspire hand's: the table above); the Allegro hand's:
HAND_SPEED="--compile_updates --elementwise_3x3 --combo_kernels --wm_palm_fk --compile_collect --autotune_gemm"
python -m ndm_gym.train_hand --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean $HAND_SPEED --st_no_imag_r \
       --clip $CLIP --seed 32 --log_dir logs/allegro/apple_st_fast_s32   # seeds 32-34
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 $HAND_SPEED --sm_reuse_input \
       --clip $CLIP --seed 32 --log_dir logs/allegro/apple_sm_fast_s32   # seeds 32-34
# three GPUs visible: the same with --layout AWL
```

## Setup

A dexterous hand tracks a human hand-object demonstration: a right hand on a position-controlled floating palm (the
XHand, the Allegro hand or the Inspire hand) reaches an object, grasps it and lifts it, or a right and a left hand
handle one object together, on MuJoCo-Warp directly (no Isaac Lab; `ndm_gym/sim/rigid/hand_sim.py`).

The clips and scenes are [SPIDER](https://github.com/facebookresearch/spider)'s demonstrations retargeted to robot
hands, in three task lists of `benchmarks/xhand_tracking/`, each pinned to a revision:

| task list | source | tasks | hands |
|---|---|---|---|
| `tasks.json` | `retarget/retarget_full`: HRDexDB, OakInk and DexYCB | apple, spray bottle, can, mustard bottle, mug | right |
| `tool_tasks.json` | `retarget/retarget_example`: OakInk2 | stir beaker, pour tube (OakInk2's `hold` of a tube; one hand, one object) | right |
| `two_hand_tasks.json` | `retarget/retarget_example`: GigaHands | making tea | right and left |

The reference is SPIDER's **kinematic** retarget of the demonstration (inverse kinematics of the human hand's motion,
`trajectory_kinematic.npz`), resampled to 50 Hz, with the last pose held for 0.5 s. No physics shaped it: the fingers
may float off or cut into the object, as a retargeted humanoid motion's feet do with the floor.

The policy has to find the contacts that make the object follow.

## Hands

A hand is read from its scene (`ndm_gym/robots/hands.py`), so a clip's path chooses it: its joints are the actuated ones
in the actuators' order (the palm's three slides and three hinges, then the fingers' hinges), its keypoints the palm's
site and the fingertip sites it has.

A scene with a right and a left hand has both, in the order of their actuators (in SPIDER's scenes the right's first):
one state, one policy and one world model for the two, the observation in each palm's frame and the termination on
either palm. The task, the world model, the policy and the replay take their sizes from it.

| hand | finger joints | keypoints | clip |
|---|---|---|---|
| XHand | 12 | palm, 5 fingertips | `.../xhand/right/<task>/0` |
| Allegro | 16 | palm, 4 fingertips | `.../allegro/right/<task>/0` |
| Inspire | 12 | palm, 5 fingertips | `.../inspire/right/<task>/0` |
| two hands | twice the hand's | each hand's | `.../<hand>/bimanual/<task>/0` |

```bash
python tools/download_hand_clips.py --robots allegro inspire      # default: every hand of the task list
# each algorithm's time configuration on the Allegro hand, smooth targets
ROBOT=allegro benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/allegro_st --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean
ROBOT=allegro benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/allegro_sm --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4
# two Inspire hands making tea, with each algorithm's arguments for the task (settings.json)
python tools/download_hand_clips.py --tasks benchmarks/xhand_tracking/two_hand_tasks.json --robots inspire
ALGO=supertrack ROBOT=inspire TASKS=benchmarks/xhand_tracking/two_hand_tasks.json benchmarks/xhand_tracking/run.sh tea 0
ALGO=supermimic ROBOT=inspire TASKS=benchmarks/xhand_tracking/two_hand_tasks.json benchmarks/xhand_tracking/run.sh tea 0
```

## Task

| | |
|---|---|
| state | the hand's joint positions and velocities (the palm's 6, then the fingers'; 18 joints in all on the XHand and the Inspire hand, 22 on the Allegro hand, twice that with two hands); the object's position, rotation, linear and angular velocity |
| action | one offset per joint in [-1, 1] about the next reference frame's pose (3 cm palm translation, 0.3 rad palm rotation, 0.4 rad fingers), as position targets |
| observation | the joints, the fingertips and the object in the palm's frame, the previous action |
| goal | the next 5 reference frames about the state: joint offsets, the object's offset and relative rotation |
| reward | tracking kernels on the keypoints (palm and fingertips), the finger joints, the palm's rotation and the object's position and rotation; an action-rate penalty; with `--target_rate_w`, a target-rate penalty ([smooth targets](#smooth-targets)) |
| termination | the object or a palm more than 15 cm from its reference |
| episode | from the reference's first frame (joints and the object's position perturbed) to its last |

Everything is an analytic function of the state and the reference frame (`ndm_gym/tasks/hand_tracking.py`), so the
simulator's transitions and the world model's imagined rollouts share it.

## Method

Both algorithms fit an MLP world model of the hand-object state (`ndm_gym/worldmodels/hand.py`) on 8-step windows of
simulator transitions and train the policy through imagined rollouts of the frozen world model from replayed states,
over `--horizon` steps (`ndm_gym/algos/hand_algos.py`).

Training takes `ndm_gym.train`'s arguments with its own defaults (`ndm_gym.train_hand.HAND_DEFAULTS`); those it does not
implement are refused.

[SuperTrack](../algorithms/supertrack.md) (`--algo supertrack`): the world model predicts the accelerations of the
joints and of the object, integrated over a control step.

The policy minimizes the L1 errors of what the task tracks over the imagined window (the keypoints, the palm's rotation,
the finger joints, the object's position and rotation; the fingertips about the palm with the calibrated weights), plus
a failure penalty on the task's soft termination (`--st_fail_w`) and a regularizer on the actions; no reward, no critic.

| option | the terms' weights |
|---|---|
| default | each term weighs 1 at the first policy update (calibration) |
| `--st_unit_scales` | calibration, terms of one unit sharing a weight: the object's position and the fingertips about the palm per metre as the keypoints, the object's rotation per radian as the palm's |
| `--st_task_weights` | no calibration: each of the task's five quantities weighs the reward's weight over its kernel's width |
| `--st_obj_w k` | the object's two terms weigh `k` times that |
| `--st_vel_terms` | adds the velocities of the joints and of the object (calibrated weights only) |

A clip whose reference pose alone does not lift the object starts with a large error of the object; calibrated by
itself the object then weighs little, and the finger joints, whose first error is small, weigh much. The task's weights
trade the hand's pose against the object as the reward does.

[SuperMimic](../algorithms/supermimic.md) (the default): the world model predicts the increments of the state; the
policy maximizes the imagined tracking return with a soft survival weight and a critic beyond the horizon.

Both take `--bptt_decay lam`: the policy's gradient through every imagined state times `lam`, so a step k steps ahead
reaches the action with `lam` to the power k of its gradient (1, the default, is off; `hand-supermimic-fast` has 0.95).

## Smooth targets

`--target_rate_w w` (both algorithms; 0, the default, is off) adds a cost per step (`HandTask.smooth_cost`): `w` times
the mean over the joints of the change of the policy's part of the position targets since the previous step, each
joint's over its tracking kernel's width (`keypoint_std` for the palm's translation, `palm_ori_std` for its rotation,
`finger_std` for the fingers), squared.

SuperMimic's reward subtracts it. SuperTrack's loss adds it, summed over the imagined window, or with `--st_cost_mean`
(with `--st_task_weights`) as its mean over the window, the scale of the task-weighted tracking terms, so that it weighs
against them as in the reward.

The tables' rows use `--target_rate_w 4` on the XHand and the Allegro hand and 12.5 on the Inspire hand, SuperTrack's
with `--st_cost_mean` (results: [the
XHand](../../benchmarks/xhand_tracking/results.md#the-xhand-with-the-target-rate-penalty), [the other two
hands](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)).

`tools/hand_motion_check.py` measures an evaluation's unperturbed rollout against its clip's references, on the finger
joints: the acceleration and jerk of their positions, the share of their velocity's spectral power above 5 Hz, the
change of their position targets per step (from the start pose on), limit hits, and the slips of the fingertips and of
the object.

It reads what `ndm_gym.evaluate_hand --save_targets` writes; several evaluations under one label give their mean:

```bash
python -m ndm_gym.evaluate_hand --ckpt logs/apple_st/last.pt --out logs/apple_st/evaluation --save_targets
python tools/hand_motion_check.py st=logs/apple_st/evaluation --json motion.jsonl
```

The share is read two ways: the mean over the finger joints of each joint's own share, and power-weighted
(`hf_share_power`), the joints' power above 5 Hz over their total power, so that a joint that barely moves weighs as
little as it moves (a joint held at a limit, whose little motion is mostly above 5 Hz, weighs much in the mean of the
joints' shares).

The motion check: over a configuration's runs, the share above 5 Hz, the jerk and the targets' change per step must be at most 2, 1.5 and 2
times its clips' kinematic references'. The XHand uses the mean of the joints' shares, and the Allegro and Inspire hands use the
power-weighted share (on these two both are reported).

A shown run passes it on its own rollout, on the Allegro hand and the Inspire hand by both shares.

## Noise-free worlds

A step's collection adds exploration noise to the policy's action (`--action_noise`), so the replay and the starts of
the imagined rollouts hold the states the noisy policy reached; the evaluation runs the policy without it.

With `--noise_free_frac f` (both algorithms; 0, the default, is off) the first `round(f N)` worlds collect without the
noise, so that the policy's own states are among them. The other worlds' draws are the default step's. The Inspire
hand's rows in the tables use `--noise_free_frac 0.25`.

## Systems options

Off by default (`ndm_gym/algos/hand_fast.py`); with all of them off the loop and the agents compute what they compute
without them. Each applies to both algorithms.

| option | what it does | what it changes in a run's numbers |
|---|---|---|
| `--fused_adam` | Adam's fused CUDA kernel for every optimizer | rounding |
| `--reset_masked` | ended worlds are reset by masked writes of fixed shapes, the draws made for every world | the random stream |
| `--no_sync` | no host-device synchronization in an iteration: the control step on Warp's stream, the normalizers' freeze test and the skip of a non-finite policy step on the device (needs the two above) | rounding |
| `--collect_graph` | a collection step with its physics, resets and replay write as one CUDA graph (needs `--no_sync`) | the random stream of the replay's sampling |
| `--compile_eager` | the collection step's forward kinematics as a compiled function (needs `--no_sync`) | rounding |
| `--update_graphs` | the iteration's world-model updates as one CUDA graph, its policy (and critic) update as another (needs `--no_sync`) | the random stream of the replay's sampling |
| `--pi_opt muon`, `--wm_opt muon` | Muon on the hidden matrices of the policy's or the world model's MLP, Adam on the rest | the optimizer |
| `--pi_ema d` | a moving average of the policy with decay `d`, stored as the checkpoint's `pi` (the trained policy as `pi_live`) | the policy that is evaluated |
| `--compile_updates` | the updates' parts that otherwise run eagerly between the compiled ones, compiled (needs `--no_sync`) | rounding |
| `--compile_collect` | the collection step's torch work before and after the physics as two compiled functions, captured with the physics (needs `--no_sync`) | rounding |
| `--elementwise_3x3`, `--combo_kernels` | inside compiled functions, products of 3 x 3 matrices and 3-vectors as fused elementwise products; independent small kernels launched together | rounding |
| `--autotune_gemm` | each compiled matrix product from the faster of cuBLAS and compiled Triton templates, timed per shape at compilation (longer compilations) | rounding |
| `--wm_palm_fk` | the world model's fit computes the palm's kinematics alone, the only part of them it reads | none |
| `--sm_reuse_input` | SuperMimic: an imagined step's policy input is the critic's input computed the step before | rounding |
| `--st_no_imag_r` | SuperTrack: the imagined steps without the task's reward, which its loss does not read (the log's `imag_r` is then NaN) | rounding |
| `--layout AL`, `--layout AWL` | the iteration's steps at the same time on the first two or three GPUs the trainer sees, each on the others' results of the previous iteration: AL the actor (simulator, collection, replay, world model) and the policy's learner; AWL also the world model's learner, on a copy of the replay; `--layout_devices` places them otherwise (needs `--no_sync --update_graphs`) | the training: each step reads the others' results of the previous iteration |
| `--pi_lr_mult m` | the policy's learning rate is `--lr` times `m`, ramped to 1 over `--lr_decay_len` iterations from the log row where `sim_r` reaches `--lr_decay_ret`, at the latest from `--lr_decay_by` | the policy's schedule |

The speed options of the fastest configurations are `--compile_updates --elementwise_3x3 --combo_kernels --wm_palm_fk
--compile_collect --autotune_gemm`, with SuperMimic also `--sm_reuse_input` and SuperTrack also `--st_no_imag_r` ([why
they are fast](#training-speed)); a configuration's first run compiles for about 3 minutes. The three-GPU times add
`--layout AWL`.

`--phase_times` writes each iteration's phases (collection, world-model updates, policy update, critic update, log rows,
checkpoints, the host's rest), the device synchronized at every boundary, to `phase_times.csv`. `--amp bf16` (the MLPs'
products in bf16) combines with all of them.

`HAND_PROFILE=1` prints, with every log row, the time of the collection step, the world-model updates and the policy
update, the device synchronized around each.

## Evaluation and videos

`ndm_gym.evaluate_hand` rolls the policy out from the first frame to the last without resets: once from the unperturbed
start (saved for rendering), and from `--num_envs` perturbed starts, each also with the reference pose as the position
targets in the policy's place, from the same start, for comparison.

A rollout succeeds if it never terminates and the object ends within 5 cm of its last reference position.
`--save_targets` also saves the unperturbed rollouts' position targets and the policy's actions at every control step,
for `tools/hand_motion_check.py`; the evaluation is the same.

`tools/render_hand.py` renders a saved rollout in the look of `tools/render.py`, at 1920x1080, 60 fps and half speed:
the simulated hand and object solid, the kinematic reference a translucent ghost, a camera that follows them, the NDM
Gym mark (`--no_mark`: none).

`--source reference_targets` renders the rollout with the reference pose as the targets, `--source reference` the
reference alone; `tools/side_by_side.py` joins two renders. `--look noir` renders on a dark stage, `--brightness` scales
its sky, floor and lights, and `--ghost_overlay` draws the reference over the frame as a blue silhouette.

The animations use `--look noir --brightness 1.6 --orbit 30 --zoom 0.72 --follow_z --elevation -12 --ghost_overlay` (`--zoom 0.9` on the
Allegro hand). `benchmarks/xhand_tracking/scripts/hand_grid.py` tiles the renders (three hands, two algorithms, three clips, with `--none
inspire_supertrack_can inspire_supermimic_can xhand_supertrack_apple` for empty cells) into the Clips grid as one synchronized loop (for
other tasks' grids, see its docstring, with `--none` for runs not shown). Single animations are at
`docs/media/hand/<hand>_<algorithm>_<clip>.webp` (none for the Inspire hand's can or SuperTrack's XHand apple).

On the dark stage a hand darker than mid grey (the Allegro's, the Inspire's) is lifted to graphite.

<details markdown="1">
<summary>Each clip by itself</summary>

The grid's animations one by one (per hand, algorithm and clip one policy, a run with smooth targets that passes the motion check on its own
rollout; which runs these are, why, and why some are missing: [results](../../benchmarks/xhand_tracking/results.md#the-readmes-animations)):

| | apple | spray bottle | can |
|---|---|---|---|
| XHand, SuperTrack | | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_oakink_a01002.webp" alt="XHand, SuperTrack, spray bottle" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_can.webp" alt="XHand, SuperTrack, can" width="320"/> |
| XHand, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_apple.webp" alt="XHand, SuperMimic, apple" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_oakink_a01002.webp" alt="XHand, SuperMimic, spray bottle" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_can.webp" alt="XHand, SuperMimic, can" width="320"/> |
| Allegro, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_apple.webp" alt="Allegro, SuperTrack, apple" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_oakink_a01002.webp" alt="Allegro, SuperTrack, spray bottle" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_can.webp" alt="Allegro, SuperTrack, can" width="320"/> |
| Allegro, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_apple.webp" alt="Allegro, SuperMimic, apple" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_oakink_a01002.webp" alt="Allegro, SuperMimic, spray bottle" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_can.webp" alt="Allegro, SuperMimic, can" width="320"/> |
| Inspire, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supertrack_apple.webp" alt="Inspire, SuperTrack, apple" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supertrack_oakink_a01002.webp" alt="Inspire, SuperTrack, spray bottle" width="320"/> | |
| Inspire, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supermimic_apple.webp" alt="Inspire, SuperMimic, apple" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supermimic_oakink_a01002.webp" alt="Inspire, SuperMimic, spray bottle" width="320"/> | |

The more tasks' animations, from the unperturbed start: per cell the run with the lowest object error among the seeds
whose rollout succeeds and is within the motion check's bounds, or where none is, among those whose rollout succeeds
(marked) ([results](../../benchmarks/xhand_tracking/results.md#more-tasks)):

| | mustard bottle | mug | making tea |
|---|---|---|---|
| XHand, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_mustard_bottle.webp" alt="XHand, SuperTrack, mustard bottle, seed 1" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_mug.webp" alt="XHand, SuperTrack, mug, seed 0" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_tea.webp" alt="XHand, SuperTrack, making tea, seed 0" width="320"/> |
| XHand, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_mustard_bottle.webp" alt="XHand, SuperMimic, mustard bottle, seed 2" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_mug.webp" alt="XHand, SuperMimic, mug, seed 1" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_tea.webp" alt="XHand, SuperMimic, making tea, seed 0" width="320"/> |
| Allegro, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_mustard_bottle.webp" alt="Allegro, SuperTrack, mustard bottle, seed 2" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_mug.webp" alt="Allegro, SuperTrack, mug, seed 1" width="320"/><br>seed 1, outside the motion check's bounds (share above 5 Hz 2.2x, power-weighted share 2.1x, target change 2.4x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supertrack_tea.webp" alt="Allegro, SuperTrack, making tea, seed 0" width="320"/> |
| Allegro, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_mustard_bottle.webp" alt="Allegro, SuperMimic, mustard bottle, seed 2" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_mug.webp" alt="Allegro, SuperMimic, mug, seed 1" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/allegro_supermimic_tea.webp" alt="Allegro, SuperMimic, making tea, seed 0" width="320"/> |
| Inspire, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supertrack_mustard_bottle.webp" alt="Inspire, SuperTrack, mustard bottle, seed 0" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supertrack_mug.webp" alt="Inspire, SuperTrack, mug, seed 2" width="320"/><br>seed 2, outside the motion check's bounds (share above 5 Hz 3.8x, power-weighted share 3.2x, target change 3.1x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supertrack_tea.webp" alt="Inspire, SuperTrack, making tea, seed 1" width="320"/> |
| Inspire, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supermimic_mustard_bottle.webp" alt="Inspire, SuperMimic, mustard bottle, seed 2" width="320"/> | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supermimic_mug.webp" alt="Inspire, SuperMimic, mug, seed 0" width="320"/><br>seed 0, outside the motion check's bounds (share above 5 Hz 3.0x, power-weighted share 3.2x, target change 4.4x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/inspire_supermimic_tea.webp" alt="Inspire, SuperMimic, making tea, seed 0" width="320"/> |

Stir beaker and pour tube, on the XHand alone:

| | stir beaker | pour tube |
|---|---|---|
| XHand, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_stir_beaker.webp" alt="XHand, SuperTrack, stir beaker, seed 2" width="320"/><br>seed 2, outside the motion check's bounds (target change 3.9x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_pour_tube.webp" alt="XHand, SuperTrack, pour tube, seed 2" width="320"/> |
| XHand, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_stir_beaker.webp" alt="XHand, SuperMimic, stir beaker, seed 0" width="320"/><br>seed 0, outside the motion check's bounds (target change 2.9x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_pour_tube.webp" alt="XHand, SuperMimic, pour tube, seed 0" width="320"/> |

</details>

## A G1 with Inspire hands

GigaHands' making tea carried out by a Unitree G1 with the two Inspire hands in place of its rubber hands, after a walk of
4.35 m to the table (LAFAN1's `walk1_subject1` retargeted to the G1): with its whole body, or with its arms and hands alone.

| goal | configuration | success | error |
|---|---|---|---|
| the whole body: walk, lift and pour | `hoi-supertrack` with `--task g1_inspire_walk_tea --pi_batch 2048` | 96.8 ± 3.0 % | keypoints 15.8 ± 0.3 mm |
| | `hoi-supermimic` with the same | 96.8 ± 6.3 % | keypoints 40.5 ± 4.5 mm |
| the arms and hands, the walk replayed | `hand-supertrack-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 --st_cost_mean` | 22.3 / 69.1 / 62.1 % | teapot 45.7 / 26.9 / 26.1 mm |
| | `hand-supermimic-fast --iterations 12000 --lr 2e-4 --target_rate_w 4` | 77.3 / 92.2 / 98.4 % | teapot 25.1 / 16.1 / 8.0 mm |

**With its whole body: with the same budget, success (a proxy: the episode reaches the clip's end) is 96.8 ± 3.0 and
96.8 ± 6.3 % over ten seeds (SuperTrack / SuperMimic), the episodes that also lift the teapot 96.7 ± 3.0 and 67.3 ± 46.3
% (10 and 7 of the ten runs lift it: a median rise of at least half the reference's), the keypoint error 15.8 ± 0.3 and
40.5 ± 4.5 mm, the teapot's position error 25.2 ± 1.2 and 41.9 ± 9.1 mm.**

Last checkpoints. The whole body: mean ± standard deviation over seeds 0-9, on an A100 80GB SXM4. The arms and hands: seeds
0 / 1 / 2, on L40S GPUs; standing at the table instead, over ten seeds, 56.9 ± 24.2 and 99.7 ± 0.6 % ([every
seed](../../benchmarks/xhand_tracking/results.md#a-g1-with-inspire-hands)).

### The whole body

One policy, trained from scratch in one stage in the human-object pipeline (`ndm_gym.train_hoi`, Isaac Lab with
MuJoCo-Warp), drives all 53 joints: it walks, keeps its balance, reaches, lifts the teapot with the left hand and pours with
the right hand on the lid. Its reference is the walk and, from the reach on, the rollout of an arms-and-hands policy ([the
task, the motion beside the reference's, every seed and the
commands](../../benchmarks/xhand_tracking/results.md#the-whole-body)).

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/g1_walk_tea_wholebody.webp" alt="A Unitree G1 with two Inspire hands walking to a table and making tea with its whole body, SuperTrack" width="76%"/></p>
<p align="center"><i>SuperTrack (<code>hoi-supertrack</code>), seed 7, the lowest keypoint error of its ten, from the clip's first frame to its end.</i></p>
<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/g1_walk_tea_wholebody_supermimic.webp" alt="A Unitree G1 with two Inspire hands walking to a table and making tea with its whole body, SuperMimic" width="76%"/></p>
<p align="center"><i>SuperMimic (<code>hoi-supermimic</code>), seed 2, the lowest keypoint error of its ten, the same.</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retarget of a GigaHands demonstration (CC BY-NC 4.0) after LAFAN1's walk1_subject1 (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0) retargeted to the G1, with Unitree's G1 model (BSD-3-Clause) and SPIDER's Inspire hands, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

### The arms and hands

The policy drives each arm's seven hinges and each hand's twelve finger joints
([`build_g1_hand_task.py`](../../tools/build_g1_hand_task.py), [`g1_hands.py`](../../ndm_gym/robots/g1_hands.py)). The arms
are position servos of stiffness 1,000 on joints of armature 1, as SPIDER's floating palms' hinges; the G1's own shapes take
no contacts; the pelvis, the legs and the waist are fixed. Standing at the table, or after the walk, which is replayed from
the reference: the task is the reach and the tea. With `--solid_hands` each link of a hand collides as its mesh's convex
hull; without it (the table's runs) as SPIDER's shapes, which are smaller than the meshes, so that the drawn fingers enter
the teapot.

```bash
TEA=data/spider/processed/gigahand/inspire/bimanual/p36-tea/0
python tools/build_g1_hand_task.py --clip $TEA --out data/g1_hands/tea                    # standing
python tools/build_g1_hand_task.py --clip $TEA --walk data/lafan1_g1/walk1_subject1.csv --stand 3600 --out data/g1_hands/walk_tea
python -m ndm_gym.train_hand --config hand-supertrack-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 --st_cost_mean \
       --clip data/g1_hands/walk_tea/0 --seed 2 --log_dir logs/g1_walk_tea
```

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/g1_walk_tea.webp" alt="A Unitree G1 with two Inspire hands walking to a table and making tea with its arms and hands" width="76%"/></p>
<p align="center"><i>The walk replays the reference; the reach and the tea are the policy's: SuperMimic with <code>--solid_hands</code>, seed 2, from the unperturbed start, the whole body's <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/xhand_tracking/results.md#the-whole-body">prior</a>; it passes the motion check.</i></p>
<p align="center"><sub>A render of a policy tracking SPIDER's retarget of a GigaHands demonstration (CC BY-NC 4.0) after LAFAN1's walk1_subject1 (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0) retargeted to the G1, with Unitree's G1 model (BSD-3-Clause) and SPIDER's Inspire hands, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

Tasks and results: [`benchmarks/xhand_tracking`](../../benchmarks/xhand_tracking/results.md).
