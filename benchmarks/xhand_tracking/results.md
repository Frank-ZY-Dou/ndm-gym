# Hand-object tracking: results

Contributed by [Dechen Gao](https://github.com/gaodechen) ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
[#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
[#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18), [#23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)): the task
with SuperMimic on it, three hands (the XHand, the Allegro hand and the Inspire hand) and eight tasks, one of them with
two hands at once, the five more tasks' results, and the task for NablaPO on NablaEngine.

SuperTrack and SuperMimic, with MLP world models, track human grasp-and-lift clips with a floating right XHand ([the
task](../../docs/tasks/hand.md)); both also with the Allegro hand and the Inspire hand ([more hands](#more-hands)), and five more
tasks, one of them with two hands ([more tasks](#more-tasks)). The task page's rows train with smooth position targets (the
target-rate penalty: [the XHand](#the-xhand-with-the-target-rate-penalty), [the other two
hands](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)).

## Corrections

Three fixes to the evaluation tools, each with a test that fails without it:

- **The targets' change per step** counts the step from the start pose to the first target, as the reference's change counts its
  first step; it left that step out. The target-change ratios move. In the most accurate rows, SuperTrack's go from 1.817 to
  1.990 (XHand), 1.906 to 1.911 (Allegro) and 1.820 to 1.922 (Inspire), SuperMimic's from 1.505 to 1.560, 1.709 to 1.710 and
  1.691 to 1.782; all of these still pass. On the XHand's time rows SuperTrack's go from 1.836 and 1.861 to 2.010 and 2.030 (one
  A100, three), over the bound of 2, SuperMimic's from 1.589 and 1.605 to 1.649 and 1.666. So the XHand's fastest rows that pass
  are SuperMimic's on both layouts, and SuperTrack's apple, whose runs are now at 2.04-2.25, has no animation.
  - The task page's XHand fastest row on three GPUs: SuperTrack's 0.62 min before, SuperMimic's 0.69 min now.
  - The targets' change per step (rad; SuperTrack, SuperMimic): XHand 0.0242 → 0.0265 and 0.0201 → 0.0208 (without the penalty,
    in brackets, 0.184 → 0.185 and 0.128 → 0.130), Allegro 0.0258 → 0.0259 and 0.0232, as before, Inspire 0.0137 → 0.0145 and
    0.0127 → 0.0134.
  - The ratios of single runs and of the animations' runs, in their sections.
- **The high-frequency share** weighs a one-sided spectrum's last bin once when the velocity has an even number of samples; it
  weighed that bin twice against the others. No number of this page moves: its clips have 85, 101 and 105 velocity samples. Four
  shares of the manipulation tracking move ([its motion check](../robomimic_manipulation_tracking/results.md#smooth-motion)).
- **The rows with the reference pose as the targets** now start from the policy's own perturbed starts; before, they drew new
  ones. Their object errors on `apple` / `oakink_a01002` / `can` (mm): XHand 20.0 / 198.3 / 113.3 → 20.0 / 198.5 / 105.0;
  Allegro 98.0 / 134.5 / 175.3 → 98.3 / 135.7 / 173.6; Inspire 97.1 / 29.9 / 161.4 → 97.1 / 29.9 / 160.2. Their success moves on
  two clips: Allegro's `can` 0 → 1 % and Inspire's `oakink_a01002` 99 → 100 %.

The more tasks ([below](#more-tasks)) are measured with the fixed tools.

## Setup

- **Reference:** the kinematic retarget of the captured human hand and of the object's pose
  ([SPIDER](https://huggingface.co/datasets/retarget/retarget_full)'s `trajectory_kinematic.npz`, at the revision in
  `tasks.json`); no physics-optimized trajectory is used.
- **Training:** `ndm_gym.train_hand`, 20,000 iterations in 2,048 worlds, 16 imagined steps, on one A100 40GB, with the
  systems options (`--fused_adam --reset_masked --no_sync --compile_eager --collect_graph --update_graphs`).
- **Evaluation:** `ndm_gym.evaluate_hand` on the last checkpoint: 256 rollouts of the whole clip from perturbed starts
  (evaluation seed 0 for every run, whatever its training seed), without exploration noise. A rollout succeeds if it never
  terminates (the object or the palm
  15 cm from the reference) and the object ends within 5 cm of the reference. Errors are means over the clip's frames
  and the rollouts; mean ± SD over three training seeds. Reference targets: the reference's joint positions as the position
  targets, from the same perturbed starts as the policy's rollouts (SuperTrack's seed-0 evaluation).
- **Data:** SPIDER's clips are downloaded by `tools/download_hand_clips.py` and are not in this repository.

| task | clip | frames (50 Hz) | object lift |
|---|---|---|---|
| `apple` | HRDexDB `apple-0` | 102 | 26.2 cm |
| `oakink_a01002` | OakInk `oakink_0000_right_A01002_00` (a spray bottle) | 86 | 24.3 cm |
| `can` | DexYCB `dexycb_01_right_002_master_chef_can_20200709_141754_00` | 106 | 32.7 cm |
| `mustard_bottle` | DexYCB `dexycb_01_right_006_mustard_bottle_20200709_143211_00` | 106 | 24.1 cm |
| `mug` | DexYCB `dexycb_01_right_025_mug_20200709_150949_00` | 106 | 30.9 cm |

```bash
python tools/download_hand_clips.py                    # the clips of tasks.json into data/spider
SYSTEMS="--fused_adam --reset_masked --no_sync --compile_eager --collect_graph --update_graphs"
# train, evaluate and render a task and seed: SuperTrack, then SuperMimic's defaults
benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/xhand_st --algo supertrack --lr 4e-4 --st_fail_w 2 \
    --st_imag_noise 0.2 --st_task_weights $SYSTEMS
benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/xhand_sm $SYSTEMS
```

## Results

| task | | seeds | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | reference targets | | 100 % | 20.0 mm | 15.2 mm | 26.6 mm | 24.8 cm |
| | SuperTrack | 0, 1, 2 | 100.0 ± 0.0 % | 2.4 ± 0.0 mm | 0.2 ± 0.0 mm | 4.8 ± 0.1 mm | 26.2 ± 0.0 cm |
| | SuperTrack, object terms at half weight | 0, 1, 2 | 100.0 ± 0.0 % | 2.9 ± 0.1 mm | 0.3 ± 0.1 mm | 3.9 ± 0.1 mm | 26.2 ± 0.0 cm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 100.0 ± 0.0 % | 3.3 ± 0.1 mm | 0.7 ± 0.2 mm | 6.0 ± 0.1 mm | 26.2 ± 0.0 cm |
| | SuperMimic, defaults | 0, 1, 2 | 100.0 ± 0.0 % | 3.5 ± 0.1 mm | 1.1 ± 1.0 mm | 6.8 ± 1.7 mm | 26.2 ± 0.1 cm |
| `oakink_a01002` | reference targets | | 0 % | 198.5 mm | 357.3 mm | 29.8 mm | -8.4 cm |
| | SuperTrack | 0, 1, 2 | 100.0 ± 0.0 % | 1.6 ± 0.1 mm | 0.8 ± 0.0 mm | 5.8 ± 0.1 mm | 24.3 ± 0.0 cm |
| | SuperTrack, object terms at half weight | 0, 1, 2 | 99.7 ± 0.2 % | 2.9 ± 0.5 mm | 3.2 ± 0.8 mm | 4.6 ± 0.1 mm | 24.2 ± 0.1 cm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 100.0 ± 0.0 % | 2.7 ± 0.1 mm | 2.1 ± 1.1 mm | 6.1 ± 0.2 mm | 24.3 ± 0.1 cm |
| | SuperMimic, defaults | 0, 1, 2 | 100.0 ± 0.0 % | 2.9 ± 0.4 mm | 3.1 ± 0.9 mm | 6.6 ± 0.7 mm | 24.1 ± 0.2 cm |
| `can` | reference targets | | 0 % | 105.0 mm | 332.7 mm | 32.9 mm | -0.3 cm |
| | SuperTrack | 0, 1, 2 | 99.9 ± 0.2 % | 2.3 ± 0.3 mm | 1.0 ± 0.7 mm | 6.4 ± 0.2 mm | 32.7 ± 0.1 cm |
| | SuperTrack, object terms at half weight | 0, 1, 2 | 100.0 ± 0.0 % | 2.8 ± 0.1 mm | 1.1 ± 0.1 mm | 5.5 ± 0.2 mm | 32.7 ± 0.0 cm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 99.9 ± 0.2 % | 4.3 ± 0.4 mm | 3.7 ± 1.6 mm | 7.6 ± 0.2 mm | 32.7 ± 0.1 cm |
| | SuperMimic, defaults | 0, 1, 2 | 100.0 ± 0.0 % | 3.2 ± 0.1 mm | 1.8 ± 0.0 mm | 6.6 ± 0.6 mm | 32.7 ± 0.1 cm |

| configuration | options beside the systems options |
|---|---|
| SuperTrack | `--algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights` |
| SuperTrack, object terms at half weight | the same with `--st_obj_w 0.5` |
| SuperMimic, HDMI's settings at γ 0.99 | `--lr 4e-4 --action_noise 0.3 --gamma 0.99 --bptt_decay 0.95` |
| SuperMimic, defaults | none |

## The XHand with the target-rate penalty

A policy's action is an offset about the next reference pose. Nothing in SuperTrack's loss, and only a weak term in
SuperMimic's reward (0.05 times the actions' mean squared change), tied one control step's offset to the next, so the
fingers' position targets could jump back and forth at every step. The target-rate penalty (`--target_rate_w`) is a cost per
step on the change of the policy's offsets, each joint's over its tracking kernel's width (the palm's translation over 40 mm,
its rotation and the fingers over 0.4 rad), squared, averaged over the joints: in SuperMimic's reward with a minus sign, in
SuperTrack's loss as it is. A jump costs; following the reference does not. SuperTrack's loss sums its tracking terms over
the imagined window with weights divided by the window's length (`--st_task_weights`, in its presets); with `--st_cost_mean`
it takes the cost's mean over the window too, so that the cost weighs against those terms as in the reward.

**Configurations** (each with `--target_rate_w 4`; the systems options of the presets):

| goal | SuperTrack | SuperMimic |
|---|---|---|
| most accurate | `hand-supertrack-fast --st_cost_mean --iterations 20000` | `hand-supermimic-fast --action_noise 0.2 --iterations 20000` |
| time | `hand-supertrack-fast --st_cost_mean`, the speed options with `--st_no_imag_r` | `hand-supermimic-fast --wm_batches 2`, the speed options with `--sm_reuse_input` |

The speed options: `--compile_updates --elementwise_3x3 --combo_kernels --wm_palm_fk --compile_collect --autotune_gemm`.

**Motion against the reference** (the most accurate configurations; nine runs a row on A100 40GB, training seeds 0-2 by the
three clips; the unperturbed rollout at each run's stop checkpoint; in brackets, the same configuration without the penalty:
its motion from training seed 0, its error and success from its nine runs; `tools/hand_motion_check.py`, finger joints, the
share above 5 Hz per joint then the mean over the joints):

| | share of joint-velocity power above 5 Hz | jerk (rad/s³) | target change per step (rad) | times the kinematic reference (share / jerk / change) | object error | success |
|---|---|---|---|---|---|---|
| SuperTrack | 0.032 (0.350) | 183 (1,687) | 0.0265 (0.185) | 1.336 / 0.426 / 1.990 | 2.27 mm (2.01) | 100.0 % (100.0) |
| SuperMimic | 0.014 (0.373) | 119 (1,282) | 0.0208 (0.130) | 0.589 / 0.277 / 1.560 | 3.20 mm (3.21) | 100.0 % (100.0) |

A row passes the motion check if its finger joints' share of velocity power above 5 Hz, their jerk and the targets' change per
step are at most 2, 1.5 and 2 times its clips' kinematic references' (the mean over its runs against the mean over their
references). Both rows pass; of the time rows below, SuperTrack's do not and SuperMimic's do. The check reads a row's means. On
its own rollout a run's targets change more than 2 times the reference's in five of SuperTrack's nine runs (`apple` 2.04, 2.06
and 2.25, `can` 2.01 and 2.09) and in none of SuperMimic's; no run's share or jerk is over its bound.

**What the penalty leaves.**

- *Slower swings, for both algorithms.* Every run's fingers reverse direction (by more than 0.02 rad) more often than the
  reference's: 8-24 more reversals over the 12 finger joints for SuperTrack, 9-36 for SuperMimic, on 5-10 of the joints. A
  swing of 0.1 rad at 2 Hz moves the target by at most 0.025 rad a step, about the reference's own step (0.012-0.016 rad), so
  the penalty charges it little. The chatter it removed moved the target by 0.13-0.18 rad a step.
- *The fingertips.* The fingertip error rises with the penalty for both algorithms (mean over the nine runs at their stops, without
  → with): 5.39 → 6.28 mm (SuperTrack) and 6.00 → 6.42 mm (SuperMimic).
- *The palm on `apple`'s lift.* The reference lifts the apple at up to 0.75 m/s. The palm's position actuators follow a moving
  target about 0.1 s behind, and the policy's offset of the palm is at most 30 mm. So the palm ends the lift 45 mm below the
  reference with both algorithms, every seed, with the penalty and without; the fingers keep the apple within 18.4 mm of its
  path. The slower lifts of `oakink_a01002` and `can` (up to 0.32 and 0.34 m/s) leave 13-17 mm.

**Most accurate** (mean ± SD over training seeds 0-2). Each run stops once converged: at the first checkpoint from 6,000
iterations on (every 1,000) with a success of at least 0.99 and an object error less than 3 % better than 2,000 iterations
earlier, both read on 64 perturbed starts of another evaluation seed (1); at most 20,000 iterations. That checkpoint is the
run's result, evaluated as in [Setup](#setup).

| task | | stop (seeds 0 / 1 / 2) | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | SuperTrack | 6,000 / 6,000 / 7,000 | 100.0 ± 0.0 % | 2.9 ± 0.0 mm | 0.4 ± 0.0 mm | 5.2 ± 0.4 mm | 26.2 ± 0.0 cm |
| | SuperMimic | 7,000 / 8,000 / 6,000 | 100.0 ± 0.0 % | 3.6 ± 0.2 mm | 1.3 ± 0.3 mm | 6.3 ± 0.6 mm | 26.3 ± 0.0 cm |
| `oakink_a01002` | SuperTrack | 6,000 / 6,000 / 6,000 | 100.0 ± 0.0 % | 1.6 ± 0.0 mm | 0.8 ± 0.0 mm | 6.0 ± 0.1 mm | 24.3 ± 0.0 cm |
| | SuperMimic | 6,000 / 9,000 / 11,000 | 100.0 ± 0.0 % | 2.2 ± 0.1 mm | 1.8 ± 0.3 mm | 5.8 ± 0.1 mm | 24.3 ± 0.0 cm |
| `can` | SuperTrack | 6,000 / 6,000 / 6,000 | 100.0 ± 0.0 % | 2.3 ± 0.1 mm | 0.8 ± 0.2 mm | 7.7 ± 1.0 mm | 32.7 ± 0.0 cm |
| | SuperMimic | 6,000 / 9,000 / 7,000 | 100.0 ± 0.0 % | 3.8 ± 0.2 mm | 1.8 ± 0.2 mm | 7.2 ± 0.4 mm | 32.7 ± 0.1 cm |

**Time to the target.** Minutes: the training wall clock at the first checkpoint (every 200 iterations) from which every
later one has a success of 0.99 or more with the object within 10 mm; the iteration there in brackets. 6,000 iterations a
run, after an untimed warm-up of each configuration on each clip, so every compiled kernel was in the cache. One GPU: one
run per A100 40GB, four at a time on four GPUs of a node, its other GPUs idle. Three GPUs: one run at a time on three A100
40GB of a node, its other GPUs idle. Object: position error at 6,000 iterations.

| GPUs | | `apple`, seeds 0 / 1 / 2 | `oakink_a01002` | `can` | mean of nine | it/s | object |
|---|---|---|---|---|---|---|---|
| one | SuperTrack, outside the motion check | 0.68 (600), 0.68 (600), 0.68 (600) | 0.85 (800), 0.85 (800), 0.67 (600) | 1.39 (1,400), 1.22 (1,200), 1.39 (1,400) | 0.93 min | 18.4 | 2.51 mm |
| | SuperMimic | 0.81 (800), 0.63 (600), 0.81 (800) | 0.78 (800), 0.94 (1,000), 0.77 (800) | 0.94 (1,000), 1.11 (1,200), 0.94 (1,000) | 0.86 min | 19.5 | 3.46 mm |
| three | SuperTrack, outside the motion check | 0.51 (600), 0.51 (600), 0.51 (600) | 0.51 (600), 0.60 (800), 0.60 (800) | 0.77 (1,200), 0.77 (1,200), 0.77 (1,200) | 0.62 min | 39.4 | 2.23 mm |
| | SuperMimic | 0.61 (800), 0.50 (600), 0.73 (1,000) | 0.72 (1,000), 0.61 (800), 0.72 (1,000) | 0.72 (1,000), 0.72 (1,000), 0.84 (1,200) | 0.69 min | 30.4 | 3.37 mm |

- The motion check at 6,000 iterations (share / jerk / change, times the references'): SuperTrack's rows do not pass, its
  targets' change over the bound of 2: 1.241 / 0.430 / 2.010 on one A100 and 1.285 / 0.440 / 2.030 on three. SuperMimic's pass,
  0.516 / 0.300 / 1.649 and 0.549 / 0.305 / 1.666.
- One A100: SuperMimic's mean time is lower by 0.07 min (0.86 against 0.93); SuperTrack has the lower object error (2.51
  against 3.46 mm).
- Three A100s (`--layout AWL`): the fastest row that passes the motion check is SuperMimic's, 0.69 min. SuperTrack's mean time
  is 0.62 min, its object error 2.23 mm (SuperMimic's 3.37 mm).
- On three A100s each algorithm also timed another configuration with the penalty: SuperTrack with `--action_noise 0.2` 2.15 min
  (4 of 9 runs at the target; none on `oakink_a01002`; its targets' change 2.100 times the reference's), SuperMimic without
  `--wm_batches 2` 0.71 min (9 of 9; 1.616).

**Per phase** of the timed paths (ms per iteration over iterations 1,001-3,000 of a 3,000-iteration run, `apple`, training
seed 0, on the timed runs' node; every device synchronized at each phase's boundary, so on three GPUs, where the phases
otherwise run at once, the total is not the layout's running speed):

| GPUs | | collection | world model | policy | exchange | total | iterations/s |
|---|---|---|---|---|---|---|---|
| one | SuperTrack | 5.63 | 24.89 | 24.35 | | 55.79 | 17.9 |
| | SuperMimic | 7.57 | 12.71 | 32.64 | | 53.76 | 18.6 |
| three | SuperTrack | 7.26 | 25.03 | 24.06 | 1.52 | 58.73 | 17.0 |
| | SuperMimic | 9.24 | 15.92 | 32.51 | 1.43 | 60.18 | 16.6 |

## The Allegro hand and the Inspire hand with the target-rate penalty

The same penalty on the other two hands, with the same weight for both algorithms: `--target_rate_w 4` on the Allegro hand and
12.5 on the Inspire hand, SuperTrack's loss with `--st_cost_mean`.

**The weight.** The penalty charges each joint's change per step over its kernel's width, the same widths on every hand. The
motion check compares the targets' change with the reference's own: 0.0133 rad per step on the XHand, 0.0135 on the Allegro
hand and 0.0075 on the Inspire hand. One weight for all would press the Inspire hand's targets least against its reference. So
the weight is 4 times (0.0133 / the hand's change)², in steps of 0.5: 4 on the Allegro hand, 12.5 on the Inspire hand.

**Noise-free worlds, on the Inspire hand** (`--noise_free_frac 0.25`, both algorithms): the first quarter of the worlds collect
without the exploration noise. Otherwise the replay and the starts of the imagined rollouts hold only states the noisy policy
reached, and the evaluation runs the policy without the noise. In development runs on the spray bottle SuperTrack's policy, run
without the noise, drifted from the reference as training went on (at a weight of 10) and failed on some perturbed starts (at
12.5), while its training rollouts, with the noise, kept tracking; SuperMimic's policy did neither. With a quarter of the worlds
noise-free the policy's own states are in the replay and among the starts.

**Configurations** (the systems options of the presets):

| hand | SuperTrack | SuperMimic |
|---|---|---|
| Allegro | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000` | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000` |
| Inspire | `hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 20000` | `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25` |

HOI's optimizer options are `--pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400
--lr_decay_len 300`: both fast presets have them, and the Inspire hand's SuperMimic row adds them to its accurate preset. Both
algorithms take them, `--target_rate_w`, `--noise_free_frac`, `--action_noise` and `--bptt_decay`. `--bptt_decay λ` leaves the
imagined rollouts as they are and scales the gradient that flows back through each imagined state by λ, so an imagined step k
steps ahead reaches the policy's action with λᵏ of its gradient (1, off, by default; at 0.95, about half after 14 steps).
`hand-supermimic-fast` has `--bptt_decay 0.95`; the other configurations of this table have it off.

**How they were chosen.** Without the penalty each algorithm's candidates on a hand were its configuration of record
([more hands](#more-hands)) and, where a screen of further options (six new configurations per hand and algorithm, the same kinds
for both: HOI's optimizer options, the other algorithm's learning rate, other levels of exploration noise) named another one, that
one. The candidate with the lower object error over its nine runs (training seeds 0-2, A100 40GB, stopped by the rule below) is the
row; the penalty is added to it, and on the Inspire hand the noise-free worlds, the same for both algorithms.

| hand | | candidate, without the penalty | object error | success |
|---|---|---|---|---|
| Allegro | SuperTrack | `hand-supertrack-fast --st_fail_w 5` (the row) | 2.09 mm | 99.9 % |
| | | the same with `--action_noise 0.2` | 2.26 mm | 99.9 % |
| | SuperMimic | `hand-supermimic-fast --action_noise 0.2` (the row) | 4.68 mm | 97.1 % |
| Inspire | SuperTrack | `hand-supertrack-fast --st_imag_noise 0.1` (the row) | 1.91 mm | 100.0 % |
| | SuperMimic | `hand-supermimic-accurate` with HOI's optimizer options (the row) | 4.13 mm | 99.7 % |
| | | `hand-supermimic-accurate` | 13.56 mm | 82.4 % |

Each candidate's runs are its own, read at their stops; at the last of 20,000 iterations: [below](#accuracy-20000-iterations).

**Motion against the reference** (the most accurate configurations on A100 40GB; the Allegro hand's rows are 18 runs, training
seeds 0-2 and 17-19 by the three clips, the Inspire hand's nine, training seeds 20-22; the unperturbed rollout at each run's
stop checkpoint; in brackets, the same configuration without the penalty (on the Inspire hand also without the noise-free
worlds): its motion from training seed 0, its error and success from its nine runs, seeds 0-2, stopped by the same rule;
`tools/hand_motion_check.py`, finger joints):

| hand | | share of joint-velocity power above 5 Hz, power-weighted | the same, the mean of the joints' shares | jerk (rad/s³) | target change per step (rad) | times the kinematic reference (power-weighted share / jerk / change) | object error | success |
|---|---|---|---|---|---|---|---|---|
| Allegro | SuperTrack | 0.018 | 0.038 (0.305) | 200 (1,385) | 0.0259 (0.147) | 1.010 / 0.490 / 1.911 | 2.24 mm (2.09) | 99.9 % (99.9) |
| | SuperMimic | 0.011 | 0.036 (0.283) | 156 (1,331) | 0.0232 (0.137) | 0.592 / 0.383 / 1.710 | 3.57 mm (4.68) | 99.9 % (97.1) |
| Inspire | SuperTrack | 0.016 | 0.024 (0.430) | 98 (1,505) | 0.0145 (0.168) | 0.595 / 0.365 / 1.922 | 2.23 mm (1.91) | 100.0 % (100.0) |
| | SuperMimic | 0.005 | 0.031 (0.361) | 73 (996) | 0.0134 (0.101) | 0.195 / 0.272 / 1.782 | 3.80 mm (4.13) | 100.0 % (99.7) |

The share is read in two ways. The power-weighted one is the finger joints' power above 5 Hz over their total power, so a joint
weighs as much as it moves; a joint held at a limit, whose little motion is mostly above 5 Hz, weighs little. The mean of the
joints' shares (the XHand's rows above) weighs every joint alike. A row of this section passes if its power-weighted share, its
jerk and its targets' change per step are at most 2, 1.5 and 2 times its clips' kinematic references' (the mean over its runs
against the mean over their references). Every row passes, also by the mean of the joints' shares (1.612 SuperTrack and 1.521
SuperMimic on the Allegro hand, 0.751 and 0.980 on the Inspire hand), and so does each of the Allegro hand's two sets of seeds.

**What the penalty leaves.**

- *The fingertips.* The fingertip error rises with the penalty on every row (mm, mean over the runs at their stops, without → with):
  on the Allegro hand 7.13 → 7.90 (SuperTrack) and 7.96 → 8.38 (SuperMimic), on the Inspire hand 6.16 → 8.37 and 6.30 → 7.73
  (by clip, apple / spray bottle / can: 8.57 / 5.43 / 4.49 → 8.70 / 6.04 / 10.37 and 8.36 / 5.17 / 5.38 → 10.76 / 5.72 / 6.71). On
  the Inspire hand the lower mean of the two changes from SuperTrack's to SuperMimic's. Over the three hands and clips the
  fingertips are lower with SuperTrack on four of the nine and with SuperMimic on five.
- *Slower swings.* On every run some finger joints reverse direction (by more than 0.02 rad) more often than the reference's: summed
  over those joints, 9-49 more reversals for SuperTrack and 21-55 for SuperMimic on the Allegro hand, 6-23 and 4-22 on the Inspire
  hand.
- *The palm on `apple`'s lift.* The palm's actuators follow a moving target about 0.08 s behind. On the Allegro hand the palm ends
  the lift 24 mm below the reference with both algorithms, every seed; on the Inspire hand 10 mm (SuperTrack) and 12-16 mm
  (SuperMimic).
- *Single runs.* The check reads a row's means. On its own rollout a run's targets change more than 2 times the reference's in
  five of SuperTrack's six Allegro can runs (2.03-2.09) and one of SuperMimic's six Allegro spray bottle runs (2.02), in
  SuperTrack's three Inspire can runs (2.76-2.91) and in three of SuperMimic's nine Inspire runs (`apple` 2.52, can 2.11 and
  2.29). No run's power-weighted share is over 2; by the mean of the joints' shares three of SuperTrack's 18 Allegro runs, five
  of SuperMimic's 18 and one of SuperMimic's nine Inspire runs are.

**Most accurate** (mean ± SD over the training seeds). Each run stops once converged, by the XHand's rule (above), at most 20,000
iterations; two runs reached that cap, each algorithm's Allegro can of training seed 0. The stop checkpoint is the run's result,
evaluated as in [Setup](#setup).

The Allegro hand (training seeds 0 / 1 / 2 / 17 / 18 / 19):

| task | | stop (seeds) | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | SuperTrack | 6,000 / 6,000 / 7,000 / 6,000 / 6,000 / 7,000 | 100.0 ± 0.0 % | 2.6 ± 0.1 mm | 0.2 ± 0.0 mm | 6.7 ± 0.3 mm | 26.2 ± 0.0 cm |
|  | SuperMimic | 7,000 / 7,000 / 8,000 / 6,000 / 7,000 / 6,000 | 100.0 ± 0.0 % | 3.7 ± 0.2 mm | 1.9 ± 0.8 mm | 9.0 ± 1.7 mm | 26.4 ± 0.1 cm |
| `oakink_a01002` | SuperTrack | 8,000 / 6,000 / 6,000 / 6,000 / 6,000 / 6,000 | 100.0 ± 0.0 % | 1.5 ± 0.0 mm | 0.6 ± 0.1 mm | 9.4 ± 0.4 mm | 24.2 ± 0.0 cm |
|  | SuperMimic | 7,000 / 7,000 / 7,000 / 6,000 / 6,000 / 9,000 | 99.9 ± 0.2 % | 3.3 ± 0.3 mm | 3.2 ± 1.4 mm | 7.7 ± 0.2 mm | 24.4 ± 0.2 cm |
| `can` | SuperTrack | 20,000 / 7,000 / 10,000 / 14,000 / 6,000 / 19,000 | 99.6 ± 0.0 % | 2.6 ± 0.4 mm | 1.9 ± 0.5 mm | 7.6 ± 0.3 mm | 32.6 ± 0.0 cm |
|  | SuperMimic | 20,000 / 15,000 / 8,000 / 9,000 / 12,000 / 6,000 | 99.7 ± 0.3 % | 3.7 ± 0.6 mm | 3.5 ± 1.0 mm | 8.4 ± 0.3 mm | 32.6 ± 0.1 cm |

The two sets of seeds, apart: seeds 0-2 read an object error of 2.32 mm (SuperTrack) and 3.43 mm (SuperMimic) at a success of
99.9 % and 100.0 %, seeds 17-19 of 2.16 and 3.70 mm at 99.9 % and 99.8 %.

The Inspire hand (training seeds 20 / 21 / 22):

| task | | stop (seeds) | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | SuperTrack | 6,000 / 6,000 / 6,000 | 100.0 ± 0.0 % | 2.5 ± 0.0 mm | 1.0 ± 0.1 mm | 8.7 ± 0.6 mm | 26.1 ± 0.0 cm |
|  | SuperMimic | 6,000 / 6,000 / 7,000 | 100.0 ± 0.0 % | 4.9 ± 0.5 mm | 6.3 ± 3.9 mm | 10.8 ± 2.1 mm | 26.0 ± 0.2 cm |
| `oakink_a01002` | SuperTrack | 6,000 / 6,000 / 6,000 | 100.0 ± 0.0 % | 1.4 ± 0.0 mm | 0.5 ± 0.0 mm | 6.0 ± 0.0 mm | 24.2 ± 0.0 cm |
|  | SuperMimic | 6,000 / 8,000 / 6,000 | 100.0 ± 0.0 % | 2.9 ± 0.4 mm | 2.7 ± 1.0 mm | 5.7 ± 0.4 mm | 24.2 ± 0.0 cm |
| `can` | SuperTrack | 11,000 / 9,000 / 7,000 | 99.9 ± 0.2 % | 2.8 ± 0.2 mm | 1.3 ± 0.9 mm | 10.4 ± 0.9 mm | 32.6 ± 0.1 cm |
|  | SuperMimic | 11,000 / 9,000 / 7,000 | 100.0 ± 0.0 % | 3.6 ± 0.1 mm | 1.7 ± 0.3 mm | 6.7 ± 1.1 mm | 32.7 ± 0.1 cm |

**Time to the target.** As for the XHand: minutes of training wall clock at the first checkpoint (every 200 iterations) from
which every later one has a success of 0.99 or more with the object within 10 mm, the iteration there in brackets. 6,000
iterations a run, after an untimed warm-up of each configuration on each clip. One GPU: one run per A100 40GB, four at a time on
four GPUs of a node. Three GPUs: one run at a time on three A100 40GB of a node. Object: position error at 6,000 iterations.

Each algorithm had four candidates timed on each hand and layout, all with the penalty and the speed options (SuperTrack also
`--st_no_imag_r`, SuperMimic `--sm_reuse_input`): a fast configuration and its most accurate one above, each with `--bptt_decay`
1 and 0.95 (the two settings timed in two sessions on the same A100 node). Each table row is the fastest of an algorithm's four
that passes the motion check at 6,000 iterations; every candidate is in the table under it.

The Allegro hand (SuperTrack `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean`, SuperMimic
`hand-supermimic-fast --action_noise 0.2 --target_rate_w 4`, each its most accurate configuration, on both layouts):

| GPUs | | `apple`, seeds 32 / 33 / 34 | `oakink_a01002` | `can` | mean of nine | it/s | object |
|---|---|---|---|---|---|---|---|
| one | SuperTrack | 1.28 (1,200), 0.71 (600), 0.90 (800) | 1.06 (1,000), 0.87 (800), 1.06 (1,000) | 2.20 (2,200), 4.63 (4,800), 2.78 (2,800) | 1.72 min | 17.8 | 1.96 mm |
| | SuperMimic | 0.99 (800), 0.96 (800), 0.98 (800) | 0.73 (600), 0.96 (800), 0.95 (800) | 0.97 (800), 1.43 (1,200), 1.20 (1,000) | 1.02 min | 15.2 | 3.32 mm |
| three | SuperTrack | 0.70 (1,000), 0.53 (600), 0.61 (800) | 0.53 (600), 0.61 (800), 0.61 (800) | 1.21 (2,200), 1.82 (3,600), 1.56 (3,000) | 0.91 min | 39.6 | 2.07 mm |
| | SuperMimic | 0.69 (800), 0.69 (800), 0.69 (800) | 0.68 (800), 0.79 (1,000), 0.69 (800) | 0.80 (1,000), 0.92 (1,200), 0.91 (1,200) | 0.76 min | 29.6 | 3.24 mm |

- One A100: SuperMimic's mean time is lower by 0.70 min (1.02 against 1.72); SuperTrack has the lower object error (1.96
  against 3.32 mm).
- Three A100s (`--layout AWL`): SuperMimic's mean time is lower by 0.15 min (0.76 against 0.91); SuperTrack has the lower
  object error (2.07 against 3.24 mm).
- Each row's lead over its algorithm's next candidate that passes is within the spread of the runs' times (the larger standard
  deviation of the two, in brackets): SuperTrack 0.20 min (1.78) on one A100 and 0.28 min (0.86) on three, SuperMimic 0.16 min
  (0.26) on one A100 and 0.13 min (0.35) on three.
- The rows' motion check (share / jerk / change, times the references'): one A100, SuperTrack 1.087 / 0.487 / 1.898 and
  SuperMimic 0.622 / 0.367 / 1.627; three A100s, 1.045 / 0.498 / 1.929 and 0.598 / 0.394 / 1.759.

All the candidates: the mean minutes of nine runs (a run that never reaches the target counted at its whole training time), in
brackets the runs at the target; the table's rows in bold; *outside*: over the motion check's bound, with the targets' change
against the reference's. The most accurate configurations are the rows' (above); the fast ones: SuperTrack `hand-supertrack-fast
--st_fail_w 5 --action_noise 0.2 --st_cost_mean`, SuperMimic `hand-supermimic-fast`.

| GPUs | | most accurate, `--bptt_decay` 1 | the same, 0.95 | fast, 1 | the same, 0.95 |
|---|---|---|---|---|---|
| one | SuperTrack | **1.72 (9)** | 1.92 (9) | 3.26 (5), outside (2.255) | 1.11 (9), outside (2.063) |
| | SuperMimic | 3.00 (8) | **1.02 (9)** | 1.17 (9) | 1.48 (9) |
| three | SuperTrack | **0.91 (9)** | 1.19 (9) | 1.80 (5), outside (2.364) | 1.25 (8) |
| | SuperMimic | 0.93 (9) | **0.76 (9)** | 0.89 (9) | 0.97 (9) |

The Inspire hand (SuperTrack `hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25`, its fast
configuration, on both layouts; SuperMimic on one A100 its most accurate configuration with `--bptt_decay 0.95`,
`hand-supermimic-accurate` with HOI's optimizer options and `--target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 0.95
--iterations 6000 --ckpt_every 200`, on three A100s its fast one with `--bptt_decay 1`, `hand-supermimic-fast --lr 2e-4
--action_noise 0.2 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 1`):

| GPUs | | `apple`, seeds 0 / 1 / 2 | `oakink_a01002` | `can` | mean of nine | it/s | object |
|---|---|---|---|---|---|---|---|
| one | SuperTrack | 0.83 (800), 1.02 (1,000), 0.83 (800) | 0.82 (800), 0.64 (600), 0.82 (800) | 1.17 (1,200), 1.34 (1,400), 1.88 (2,000) | 1.04 min | 18.4 | 2.50 mm |
| | SuperMimic | 1.60 (1,400), 1.39 (1,200), 1.61 (1,400) | 1.14 (1,000), 0.93 (800), 1.36 (1,200) | 6.00 (5,600), 3.24 (3,000), 1.56 (1,400) | 2.09 min | 15.5 | 3.86 mm |
| three | SuperTrack | 0.56 (800), 0.65 (1,000), 0.82 (1,400) | 0.57 (800), 0.48 (600), 0.56 (800) | 0.82 (1,400), 0.82 (1,400), 0.82 (1,400) | 0.68 min | 39.8 | 2.45 mm |
| | SuperMimic | 0.90 (1,200), 0.79 (1,000), 1.01 (1,400) | 0.66 (800), 0.66 (800), 0.77 (1,000) | 0.87 (1,200), -, 3.46 (6,000) | 1.40 min | 31.1 | 3.71 mm |

- One A100: SuperTrack's mean time is lower by 1.06 min (1.04 against 2.09), and so is its object error (2.50 against 3.86 mm).
- Three A100s: SuperTrack's mean time is lower by 0.72 min (0.68 against 1.40), and so is its object error (2.45 against 3.71
  mm). SuperMimic's run on `can` with seed 1 did not reach the target (a success of 0.977 at 6,000 iterations) and counts its
  whole 3.46 min.
- Each row's lead over its algorithm's next candidate that passes is within the spread of the runs' times (the larger standard
  deviation of the two, in brackets): SuperTrack 0.47 min (1.50) on one A100 and 0.13 min (0.40) on three, SuperMimic 0.36 min
  (1.99) on one A100 and 0.04 min (1.17) on three.
- Every candidate passes the motion check. The rows': one A100, SuperTrack 0.509 / 0.311 / 1.765 and SuperMimic
  0.197 / 0.255 / 1.705; three A100s, 0.516 / 0.312 / 1.756 and 0.334 / 0.271 / 1.758.

All the candidates: the mean minutes of nine runs (a run that never reaches the target counted at its whole training time), in
brackets the runs at the target; the table's rows in bold; *outside*: over the motion check's bound, with the targets' change
against the reference's. The fast configurations: SuperTrack's is its rows' (above), SuperMimic's `hand-supermimic-fast --lr
2e-4` on one A100 and with `--action_noise 0.2` on three; the most accurate: SuperTrack's with `--st_imag_noise 0.1`,
SuperMimic's `hand-supermimic-accurate` with HOI's optimizer options.

| GPUs | | most accurate, `--bptt_decay` 1 | the same, 0.95 | fast, 1 | the same, 0.95 |
|---|---|---|---|---|---|
| one | SuperTrack | 2.47 (8) | 2.65 (6) | **1.04 (9)** | 1.51 (9) |
| | SuperMimic | 2.45 (9) | **2.09 (9)** | 2.89 (7) | 2.73 (7) |
| three | SuperTrack | 1.29 (8) | 1.60 (6) | **0.68 (9)** | 0.81 (9) |
| | SuperMimic | 1.85 (9) | 1.44 (8) | **1.40 (8)** | 1.75 (8) |

The rows' `--bptt_decay`: 0.95 in SuperMimic's Allegro rows and in its Inspire row on one A100; 1 (off) in its Inspire row on
three A100s and in SuperTrack's four rows.

**Per phase** of the timed paths (as for the XHand: ms per iteration over iterations 1,001-3,000 of a 3,000-iteration run,
`apple`, training seed 0, on the timed runs' node; every device synchronized at each phase's boundary, so on three GPUs the
total is not the layout's running speed):

| hand | GPUs | | collection | world model | policy | exchange | total | iterations/s |
|---|---|---|---|---|---|---|---|---|
| Allegro | one | SuperTrack | 8.18 | 24.72 | 24.75 |  | 58.28 | 17.2 |
| | | SuperMimic | 8.78 | 25.18 | 33.47 |  | 68.51 | 14.6 |
|  | three | SuperTrack | 10.73 | 24.84 | 24.56 | 1.53 | 62.56 | 16.0 |
| | | SuperMimic | 10.54 | 26.75 | 33.38 | 1.47 | 73.03 | 13.7 |
| Inspire | one | SuperTrack | 7.17 | 24.73 | 24.16 |  | 56.59 | 17.7 |
| | | SuperMimic | 7.46 | 25.41 | 33.11 |  | 66.39 | 15.1 |
|  | three | SuperTrack | 8.91 | 24.79 | 23.92 | 1.54 | 59.78 | 16.7 |
| | | SuperMimic | 9.95 | 26.66 | 31.74 | 1.46 | 70.38 | 14.2 |

## More hands

The Allegro hand (16 finger joints, four fingers) and the Inspire hand (12 finger joints) track the same three clips,
from SPIDER's retargets of the same demonstrations to them. A hand is read from its scene (`ndm_gym/robots/hands.py`: the
actuated joints in the actuators' order, the palm's site and the fingertip sites the hand has), so the task, the world
models, the policies and the options are the XHand's. The two hands and this reading of a scene were contributed in
[pull request 6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6); on the XHand's three scenes the code before and after
it gives the same indices, kinematics, task outputs and training updates bit for bit on the CPU.

- **Training:** both algorithms with the XHand's named configurations, `hand-supertrack-fast` and `hand-supermimic-fast`
  (6,000 iterations, with HOI's optimizer options) and `hand-supertrack-accurate` and `hand-supermimic-accurate` (20,000
  iterations); 2,048 worlds, training seeds 0-2, on A100 40GB GPUs. Then, per hand and algorithm, four single changes
  of its fast configuration on training seed 0, the same kinds for both, and three-seed runs of the changes chosen by the
  same rules ([below](#how-the-two-hands-configurations-were-chosen)): timed at 6,000 iterations, and trained to 20,000
  (untimed).
- **Evaluation:** as above, on the last checkpoint. The 6,000-iteration runs trained alone on a GPU; their checkpoints,
  every 200 iterations, were evaluated after training, as in [training time](#training-time).

Without the penalty, each algorithm's most accurate configurations of record (with it, and the time rows:
[above](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)), on `apple` / `oakink_a01002` / `can` (mean of
training seeds 0-2, object position at 20,000 iterations):

| hand | | SuperTrack | SuperMimic |
|---|---|---|---|
| Inspire | most accurate | `hand-supertrack-fast --st_imag_noise 0.1 --iterations 20000`: object 2.4 / 1.3 / 2.0 mm at a success of 99.7 / 100.0 / 99.9 % | `hand-supermimic-accurate`: 5.2 / 2.5 / 11.2 mm at 99.9 / 100.0 / 93.8 % |
| Allegro | most accurate | `hand-supertrack-fast --st_fail_w 5 --iterations 20000`: object 2.6 / 1.3 / 2.0 mm at a success of 100.0 / 100.0 / 99.7 % | `hand-supermimic-fast --action_noise 0.2 --iterations 20000`: 3.7 / 11.7 / 3.4 mm at 100.0 / 82.7 / 99.6 % |

```bash
python tools/download_hand_clips.py --robots allegro inspire
ROBOT=allegro benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/allegro_st --config hand-supertrack-fast --st_fail_w 5 --iterations 20000
ROBOT=allegro benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/allegro_sm --config hand-supermimic-fast --action_noise 0.2 --iterations 20000
ROBOT=inspire benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/inspire_st --config hand-supertrack-fast --st_imag_noise 0.1 --iterations 20000
ROBOT=inspire benchmarks/xhand_tracking/run.sh <task> <seed> data/spider logs/inspire_sm --config hand-supermimic-accurate
```

### Accuracy, 20,000 iterations

Without the target-rate penalty. The last checkpoint over 256 perturbed starts, mean ± SD over training seeds 0-2. Per hand and algorithm two
configurations trained for 20,000 iterations: its accurate preset and the arm its screen chose (its fast preset or one of
its four changes). The one with the
lower object error over the three clips is its most accurate configuration: Allegro, SuperTrack 2.24 mm (preset) and
1.97 mm, SuperMimic 7.89 and 6.28 mm; Inspire, SuperTrack 2.56 and 1.92 mm, SuperMimic 6.31 and 46.88 mm. Trained on to
20,000 iterations, SuperMimic's fast configuration loses the Inspire hand's can in all three seeds (a success of 2.0,
43.4 and 0.0 %; 100.0, 81.2 and 98.8 % at 6,000 iterations), its return in the simulator falling through training (seed
0: 0.90 at iteration 3,000, 0.78 at 20,000).

**The Allegro hand**

| task | | seeds | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | reference targets | | 0 % | 98.3 mm | 268.9 mm | 20.1 mm | 0.0 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 100.0 ± 0.0 % | 2.4 ± 0.1 mm | 0.3 ± 0.1 mm | 6.2 ± 0.0 mm | 26.2 ± 0.0 cm |
| | SuperTrack, `hand-supertrack-fast --st_fail_w 5 --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 2.6 ± 0.1 mm | 0.3 ± 0.1 mm | 6.1 ± 0.2 mm | 26.2 ± 0.0 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 97.7 ± 4.1 % | 6.0 ± 3.9 mm | 8.3 ± 12.4 mm | 9.8 ± 1.7 mm | 25.7 ± 1.0 cm |
| | SuperMimic, `hand-supermimic-fast --action_noise 0.2 --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 3.7 ± 0.2 mm | 2.0 ± 0.6 mm | 7.6 ± 0.3 mm | 26.3 ± 0.1 cm |
| `oakink_a01002` | reference targets | | 0 % | 135.7 mm | 281.4 mm | 19.5 mm | -2.7 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 100.0 ± 0.0 % | 1.4 ± 0.0 mm | 0.4 ± 0.1 mm | 7.4 ± 0.2 mm | 24.3 ± 0.0 cm |
| | SuperTrack, `hand-supertrack-fast --st_fail_w 5 --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 1.3 ± 0.0 mm | 0.3 ± 0.0 mm | 7.2 ± 0.1 mm | 24.3 ± 0.0 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 84.5 ± 17.4 % | 13.5 ± 12.4 mm | 33.7 ± 35.9 mm | 13.1 ± 6.4 mm | 21.7 ± 3.4 cm |
| | SuperMimic, `hand-supermimic-fast --action_noise 0.2 --iterations 20000` | 0, 1, 2 | 82.7 ± 16.2 % | 11.7 ± 5.1 mm | 29.6 ± 18.9 mm | 12.0 ± 0.3 mm | 22.2 ± 1.7 cm |
| `can` | reference targets | | 1 % | 173.6 mm | 337.3 mm | 21.4 mm | -0.6 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 99.5 ± 0.2 % | 2.8 ± 0.6 mm | 2.2 ± 0.8 mm | 7.9 ± 0.6 mm | 32.5 ± 0.1 cm |
| | SuperTrack, `hand-supertrack-fast --st_fail_w 5 --iterations 20000` | 0, 1, 2 | 99.7 ± 0.2 % | 2.0 ± 0.7 mm | 1.3 ± 0.9 mm | 7.5 ± 0.2 mm | 32.6 ± 0.1 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 99.6 ± 0.0 % | 4.1 ± 0.2 mm | 4.5 ± 0.5 mm | 7.9 ± 0.1 mm | 32.5 ± 0.0 cm |
| | SuperMimic, `hand-supermimic-fast --action_noise 0.2 --iterations 20000` | 0, 1, 2 | 99.6 ± 0.0 % | 3.4 ± 0.2 mm | 3.5 ± 0.5 mm | 7.2 ± 0.4 mm | 32.6 ± 0.1 cm |

**The Inspire hand**

| task | | seeds | success | object position | object position, last frame | fingertips | object lift |
|---|---|---|---|---|---|---|---|
| `apple` | reference targets | | 0 % | 97.1 mm | 264.3 mm | 13.9 mm | -0.1 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 100.0 ± 0.0 % | 2.8 ± 0.0 mm | 1.7 ± 0.1 mm | 8.2 ± 0.6 mm | 26.1 ± 0.0 cm |
| | SuperTrack, `hand-supertrack-fast --st_imag_noise 0.1 --iterations 20000` | 0, 1, 2 | 99.7 ± 0.2 % | 2.4 ± 0.1 mm | 1.5 ± 0.5 mm | 7.9 ± 0.2 mm | 26.1 ± 0.1 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 99.9 ± 0.2 % | 5.2 ± 0.7 mm | 5.4 ± 2.4 mm | 10.2 ± 1.7 mm | 25.8 ± 0.2 cm |
| | SuperMimic, `hand-supermimic-fast --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 4.5 ± 0.1 mm | 4.7 ± 1.1 mm | 8.0 ± 0.3 mm | 25.8 ± 0.1 cm |
| `oakink_a01002` | reference targets | | 100 % | 29.9 mm | 30.4 mm | 17.2 mm | 21.6 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 100.0 ± 0.0 % | 1.7 ± 0.0 mm | 1.0 ± 0.1 mm | 5.2 ± 0.1 mm | 24.3 ± 0.0 cm |
| | SuperTrack, `hand-supertrack-fast --st_imag_noise 0.1 --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 1.3 ± 0.0 mm | 0.7 ± 0.0 mm | 5.6 ± 0.1 mm | 24.2 ± 0.0 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 100.0 ± 0.0 % | 2.5 ± 0.1 mm | 1.8 ± 0.5 mm | 5.0 ± 0.1 mm | 24.3 ± 0.0 cm |
| | SuperMimic, `hand-supermimic-fast --iterations 20000` | 0, 1, 2 | 100.0 ± 0.0 % | 2.5 ± 0.1 mm | 1.8 ± 0.3 mm | 4.8 ± 0.1 mm | 24.3 ± 0.0 cm |
| `can` | reference targets | | 0 % | 160.2 mm | 334.6 mm | 18.3 mm | -0.7 cm |
| | SuperTrack, `hand-supertrack-accurate` | 0, 1, 2 | 99.7 ± 0.2 % | 3.1 ± 0.6 mm | 2.1 ± 0.9 mm | 5.7 ± 0.7 mm | 32.5 ± 0.1 cm |
| | SuperTrack, `hand-supertrack-fast --st_imag_noise 0.1 --iterations 20000` | 0, 1, 2 | 99.9 ± 0.2 % | 2.0 ± 0.5 mm | 1.2 ± 0.9 mm | 4.1 ± 0.1 mm | 32.6 ± 0.1 cm |
| | SuperMimic, `hand-supermimic-accurate` | 0, 1, 2 | 93.8 ± 10.8 % | 11.2 ± 13.7 mm | 25.7 ± 40.9 mm | 6.5 ± 1.4 mm | 30.4 ± 3.9 cm |
| | SuperMimic, `hand-supermimic-fast --iterations 20000` | 0, 1, 2 | 15.1 ± 24.5 % | 133.7 ± 34.9 mm | 324.6 ± 91.8 mm | 22.4 ± 6.9 mm | 2.9 ± 8.6 cm |

### Time to the target, 6,000 iterations

These times are without the target-rate penalty and before the speed options; with the speed options, see
[below](#training-time-with-the-speed-options).

Each run trained alone on a GPU. Minutes: the training wall clock at the first of the run's checkpoints (every 200
iterations) from which every later one has a success of 0.99 or more with the object within 10 mm (-: none within 6,000
iterations); iterations/s are with policy updates (the log's rows 1,000-3,000). Per hand and algorithm two
configurations: its fast preset and its change with the fewest mean iterations to the target among those reaching it on
all three clips (a tie: the lower object error at 6,000). The one with the
lower mean time over its nine runs (a run without the target counted at its whole training time) is its fast
configuration: Allegro, SuperTrack 4.21 min (preset) and 3.90 min, SuperMimic 5.31 and 5.32 min; Inspire, SuperTrack
2.34 and 3.26 min, SuperMimic 4.13 and 3.81 min.

**The Allegro hand**

| task | | seeds | minutes to a success of 0.99 with the object within 10 mm ↓ | iterations/s ↑ | success at 6,000 | object position at 6,000 ↓ | fingertips at 6,000 ↓ |
|---|---|---|---|---|---|---|---|
| `apple` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 1.9, 3.2, 1.3 | 10.6 | 100.0 ± 0.0 % | 2.6 ± 0.1 mm | 6.3 ± 0.2 mm |
|  | SuperTrack, `hand-supertrack-fast --st_fail_w 5` | 0, 1, 2 | 2.2, 1.3, 1.3 | 10.6 | 100.0 ± 0.0 % | 2.6 ± 0.0 mm | 6.1 ± 0.1 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | 1.5, 1.2, 1.5 | 8.7 | 100.0 ± 0.0 % | 3.8 ± 0.1 mm | 7.9 ± 0.2 mm |
|  | SuperMimic, `hand-supermimic-fast --gamma 0.995` | 0, 1, 2 | 1.5, 1.5, 1.9 | 8.7 | 100.0 ± 0.0 % | 4.0 ± 0.1 mm | 8.7 ± 0.4 mm |
| `oakink_a01002` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 2.7, 1.6, 1.3 | 10.9 | 100.0 ± 0.0 % | 1.4 ± 0.1 mm | 8.0 ± 0.4 mm |
|  | SuperTrack, `hand-supertrack-fast --st_fail_w 5` | 0, 1, 2 | 1.6, 1.3, 1.0 | 10.9 | 100.0 ± 0.0 % | 1.4 ± 0.1 mm | 7.6 ± 0.3 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | -, -, - | 8.9 | 91.4 ± 4.7 % | 8.0 ± 2.0 mm | 8.6 ± 1.1 mm |
|  | SuperMimic, `hand-supermimic-fast --gamma 0.995` | 0, 1, 2 | 11.3, -, 10.1 | 8.9 | 98.4 ± 2.4 % | 5.1 ± 2.1 mm | 8.6 ± 1.0 mm |
| `can` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 10.0, 6.8, 9.0 | 10.9 | 99.6 ± 0.0 % | 2.7 ± 0.1 mm | 7.8 ± 0.1 mm |
|  | SuperTrack, `hand-supertrack-fast --st_fail_w 5` | 0, 1, 2 | 9.0, 8.1, 9.3 | 10.9 | 99.5 ± 0.2 % | 3.2 ± 0.3 mm | 7.6 ± 0.3 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | 3.9, 2.3, 1.9 | 8.9 | 99.6 ± 0.0 % | 3.3 ± 0.0 mm | 7.6 ± 0.2 mm |
|  | SuperMimic, `hand-supermimic-fast --gamma 0.995` | 0, 1, 2 | 5.7, 2.3, 2.3 | 8.9 | 99.6 ± 0.0 % | 4.5 ± 0.6 mm | 8.7 ± 0.7 mm |

**The Inspire hand**

| task | | seeds | minutes to a success of 0.99 with the object within 10 mm ↓ | iterations/s ↑ | success at 6,000 | object position at 6,000 ↓ | fingertips at 6,000 ↓ |
|---|---|---|---|---|---|---|---|
| `apple` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 1.5, 0.9, 4.8 | 11.2 | 99.9 ± 0.2 % | 3.0 ± 0.2 mm | 8.2 ± 0.4 mm |
|  | SuperTrack, `hand-supertrack-fast --lr 8e-4` | 0, 1, 2 | 6.3, 2.4, 1.8 | 11.3 | 100.0 ± 0.0 % | 2.9 ± 0.0 mm | 8.3 ± 0.1 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | 3.2, 1.8, 1.8 | 9.2 | 100.0 ± 0.0 % | 4.7 ± 0.2 mm | 8.4 ± 0.9 mm |
|  | SuperMimic, `hand-supermimic-fast --lr 2e-4` | 0, 1, 2 | 1.4, 1.8, 4.3 | 9.2 | 100.0 ± 0.0 % | 4.4 ± 0.3 mm | 8.7 ± 0.8 mm |
| `oakink_a01002` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 2.1, 1.2, 1.2 | 11.7 | 100.0 ± 0.0 % | 1.7 ± 0.0 mm | 5.1 ± 0.0 mm |
|  | SuperTrack, `hand-supertrack-fast --lr 8e-4` | 0, 1, 2 | 1.2, 0.9, 0.9 | 11.6 | 100.0 ± 0.0 % | 1.6 ± 0.0 mm | 5.3 ± 0.0 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | 3.7, 1.0, 1.0 | 9.4 | 100.0 ± 0.0 % | 2.6 ± 0.1 mm | 5.0 ± 0.3 mm |
|  | SuperMimic, `hand-supermimic-fast --lr 2e-4` | 0, 1, 2 | 1.4, 3.5, 1.4 | 9.4 | 100.0 ± 0.0 % | 2.9 ± 0.3 mm | 5.4 ± 0.5 mm |
| `can` | SuperTrack, `hand-supertrack-fast` | 0, 1, 2 | 2.7, 5.5, 1.2 | 11.6 | 100.0 ± 0.0 % | 2.4 ± 0.2 mm | 4.6 ± 0.1 mm |
|  | SuperTrack, `hand-supertrack-fast --lr 8e-4` | 0, 1, 2 | 1.5, 6.9, 7.5 | 11.6 | 99.9 ± 0.2 % | 3.1 ± 0.5 mm | 5.4 ± 0.7 mm |
|  | SuperMimic, `hand-supermimic-fast` | 0, 1, 2 | 3.3, -, - | 9.4 | 93.4 ± 10.5 % | 14.3 ± 16.0 mm | 7.3 ± 1.0 mm |
|  | SuperMimic, `hand-supermimic-fast --lr 2e-4` | 0, 1, 2 | 7.4, -, 2.5 | 9.4 | 97.0 ± 5.2 % | 8.5 ± 6.7 mm | 8.2 ± 1.2 mm |

### The README's animations

Per hand, algorithm and clip the task page's grid shows one run, from the unperturbed start, of that algorithm's most accurate
configuration with smooth targets ([the XHand](#the-xhand-with-the-target-rate-penalty),
[the other two hands](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)): the run at a success of 0.99 or more
whose fingers reverse direction least often against the reference (a tie broken by the lower power of the joints' velocity
between 1 and 5 Hz), among the runs within the motion check's bounds on their own rollouts. The bounds are 2 (share), 1.5 (jerk)
and 2 (change) times the reference's; on the Allegro and the Inspire hand the share is read both ways, power-weighted and in
brackets the mean of the joints' shares. Read (share / jerk / change; `apple`, `oakink_a01002`, `can`):

- *The XHand* (the mean of the joints' shares): SuperTrack none on `apple` (its three runs' targets change 2.04-2.25 times the
  reference's), 1.68 / 0.38 / 1.92 and 1.25 / 0.38 / 1.87; SuperMimic 0.37 / 0.33 / 1.57, 0.44 / 0.18 / 1.32 and 0.82 / 0.34 /
  1.70.
- *The Allegro hand:* SuperTrack 0.53 (0.58) / 0.43 / 1.75, 0.88 (1.66) / 0.44 / 1.84 and 1.03 (1.93) / 0.49 / 1.95; SuperMimic
  0.34 (0.44) / 0.44 / 1.90, 0.70 (1.88) / 0.36 / 1.70 and 0.61 (0.94) / 0.39 / 1.77.
- *The Inspire hand:* SuperTrack 0.30 (0.29) / 0.29 / 1.69 and 0.23 (0.33) / 0.24 / 1.48; SuperMimic 0.05 (1.60) / 0.22 / 1.66
  and 0.12 (1.31) / 0.19 / 1.41. On the can no run of either algorithm is within the bounds with the share read both ways: the
  targets' change is 2.76-2.91 times the reference's in SuperTrack's runs and 1.96-2.29 in SuperMimic's. By the power-weighted
  share alone SuperMimic's run at 1.96 (training seed 20: 0.25 / 0.33 / 1.96) is within them, its mean of the joints' shares at
  2.13; none of SuperTrack's is. The Inspire hand's can has no animation, nor SuperTrack's XHand apple.

Configuration and training seed:

| hand | | `apple` | `oakink_a01002` | `can` |
|---|---|---|---|---|
| XHand | SuperTrack | none | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000`, 1 | the same, 2 |
| | SuperMimic | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, 2 | the same, 1 | the same, 2 |
| Allegro | SuperTrack | its [configuration](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), 17 | the same, 19 | the same, 19 |
| | SuperMimic | its [configuration](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), 19 | the same, 1 | the same, 17 |
| Inspire | SuperTrack | its [configuration](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), 20 | the same, 20 | none |
| | SuperMimic | its [configuration](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), 22 | the same, 21 | none |

### Pull request 6's table, and its configuration here

The pull request reported SuperMimic with `hand-supermimic-fast` from runs with two speed changes that are not part of
its code (the palm's kinematics alone in the world model's rollout, and an imagined state's observation and goal
computed once). Here its code trained as it is, on the same GPU type, beside SuperTrack's fast configuration (6,000
iterations, the last checkpoint, training seeds 0-2):

| hand | task | | seeds | success % | object mm | object, last frame mm | fingertips mm | lift cm |
|---|---|---|---|---|---|---|---|---|
| Allegro | `apple` | SuperTrack here | 0, 1, 2 | 100.0 ± 0.0 | 2.6 ± 0.1 | 0.3 ± 0.1 | 6.3 ± 0.2 | 26.2 ± 0.0 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 100.0 ± 0.0 | 3.8 ± 0.1 | 2.1 ± 0.6 | 7.9 ± 0.2 | 26.3 ± 0.1 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 100.0 ± 0.0 | 3.8 ± 0.2 | 2.1 ± 0.7 | 8.1 ± 0.6 | 26.3 ± 0.2 |
| Allegro | `oakink_a01002` | SuperTrack here | 0, 1, 2 | 100.0 ± 0.0 | 1.4 ± 0.1 | 0.4 ± 0.0 | 8.0 ± 0.4 | 24.3 ± 0.0 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 91.4 ± 4.7 | 8.0 ± 2.0 | 18.2 ± 7.8 | 8.6 ± 1.1 | 23.0 ± 0.6 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 98.8 ± 2.0 | 4.1 ± 0.7 | 5.5 ± 2.3 | 7.6 ± 0.6 | 24.1 ± 0.2 |
| Allegro | `can` | SuperTrack here | 0, 1, 2 | 99.6 ± 0.0 | 2.7 ± 0.1 | 1.9 ± 0.0 | 7.8 ± 0.1 | 32.6 ± 0.0 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 99.6 ± 0.0 | 3.3 ± 0.0 | 3.8 ± 0.3 | 7.6 ± 0.2 | 32.6 ± 0.0 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 99.6 ± 0.0 | 3.5 ± 0.6 | 3.6 ± 0.7 | 7.5 ± 0.1 | 32.6 ± 0.1 |
| Inspire | `apple` | SuperTrack here | 0, 1, 2 | 99.9 ± 0.2 | 3.0 ± 0.2 | 2.1 ± 0.6 | 8.2 ± 0.4 | 26.1 ± 0.1 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 100.0 ± 0.0 | 4.7 ± 0.2 | 5.0 ± 1.3 | 8.4 ± 0.9 | 25.8 ± 0.1 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 100.0 ± 0.0 | 4.6 ± 0.3 | 5.3 ± 0.6 | 8.2 ± 0.4 | 25.8 ± 0.0 |
| Inspire | `oakink_a01002` | SuperTrack here | 0, 1, 2 | 100.0 ± 0.0 | 1.7 ± 0.0 | 1.1 ± 0.1 | 5.1 ± 0.0 | 24.3 ± 0.0 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 100.0 ± 0.0 | 2.6 ± 0.1 | 2.0 ± 0.1 | 5.0 ± 0.3 | 24.2 ± 0.0 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 100.0 ± 0.0 | 2.9 ± 0.5 | 2.5 ± 0.9 | 5.2 ± 0.3 | 24.3 ± 0.0 |
| Inspire | `can` | SuperTrack here | 0, 1, 2 | 100.0 ± 0.0 | 2.4 ± 0.2 | 1.0 ± 0.0 | 4.6 ± 0.1 | 32.7 ± 0.0 |
|  |  | SuperMimic here, the pull request's code | 0, 1, 2 | 93.4 ± 10.5 | 14.3 ± 16.0 | 27.3 ± 38.5 | 7.3 ± 1.0 | 30.4 ± 3.7 |
|  |  | SuperMimic, the pull request's table | 0, 1, 2 | 97.7 ± 3.7 | 7.8 ± 6.3 | 12.0 ± 13.1 | 6.2 ± 0.9 | 31.9 ± 1.3 |

Four of the six pairs of hand and clip read as the pull request's table, the object error within 0.3 mm of it. On the
Allegro hand's `oakink_a01002` the seeds read lower here: success / object position 88.7 / 88.7 / 96.9 % and 7.9 / 10.1
/ 6.0 mm (the pull request: 100.0 / 96.5 / 100.0 % and 4.2 / 4.7 / 3.3 mm). On the Inspire hand's `can` one seed of
three loses the object in part of the rollouts in both: 100.0 / 81.2 / 98.8 % and 3.5 / 32.8 / 6.8 mm here (the pull
request: 93.4 / 100.0 / 99.6 % and 15.1 / 3.7 / 4.7 mm). On the GPU a run does not repeat itself bit for bit (two runs
of the same code and seed differ from the first iterations on), so a seed's outcome is not reproduced exactly.

### How the two hands' configurations were chosen

Per hand and algorithm, four single changes of the fast configuration, the same kinds for both (training seed 0, 6,000
iterations, the three clips): the learning rate at 2e-4 and 8e-4 (4e-4 in both presets), the exploration (SuperTrack's
imagined noise 0.1 for 0.2, SuperMimic's action noise 0.2 for 0.3) and the failure's weight or the return's horizon
(SuperTrack `--st_fail_w 5` for 2, SuperMimic `--gamma 0.995` for 0.99). Iterations to the target are the first
checkpoint from which every later one has a success of 0.99 or more with the object within 10 mm (-: none by 6,000).
The screen's runs trained on an A100 40GB, but for the Inspire hand's four SuperTrack arms and SuperMimic's `--lr 2e-4`
arm, which trained on an RTX 2080 Ti (fp32, as all): a development reading of iterations and errors, not of time; every
configuration the rules chose then trained on A100 40GB with three seeds.

| hand | | arm | iterations to the target, apple / spray bottle / can ↓ | object position at 6,000, mean of the clips ↓ |
|---|---|---|---|---|
| Allegro | SuperTrack | `hand-supertrack-fast` | 1,200 / 1,000 / 5,800 | 2.26 mm |
| | | `--lr 2e-4` | 1,000 / 800 / 5,800 | (can 98.8 %) |
| | | `--lr 8e-4` | 1,200 / 800 / 3,200 | (can 98.8 %) |
| | | `--st_imag_noise 0.1` | 1,400 / 1,000 / 3,200 | (can 98.4 %) |
| | | `--st_fail_w 5` | 800 / 1,000 / 3,400 | 2.00 mm |
| | SuperMimic | `hand-supermimic-fast` | 800 / - / 1,200 | (spray bottle 88.7 %) |
| | | `--lr 2e-4` | 800 / - / 1,600 | (spray bottle 98.0 %) |
| | | `--lr 8e-4` | - / - / 1,000 | (apple 23.8 %) |
| | | `--action_noise 0.2` | 1,000 / 2,000 / 1,200 | 3.52 mm |
| | | `--gamma 0.995` | 800 / 1,200 / 1,600 | 4.21 mm |
| Inspire | SuperTrack | `hand-supertrack-fast` | 1,000 / 800 / 1,200 | 2.36 mm |
| | | `--lr 2e-4` | 1,000 / 800 / 3,000 | 2.26 mm |
| | | `--lr 8e-4` | 1,000 / 800 / 2,200 | 2.37 mm |
| | | `--st_imag_noise 0.1` | 2,200 / 600 / 4,400 | 2.02 mm |
| | | `--st_fail_w 5` | 800 / 800 / 2,600 | 2.34 mm |
| | SuperMimic | `hand-supermimic-fast` | 1,800 / 1,200 / 1,000 | 3.64 mm |
| | | `--lr 2e-4` | 1,000 / 800 / 1,200 | 3.90 mm |
| | | `--lr 8e-4` | - / 800 / - | (can 98.4 %) |
| | | `--action_noise 0.2` | 800 / 600 / 4,400 | 3.65 mm |
| | | `--gamma 0.995` | 1,000 / 1,200 / - | (can 96.1 %) |

Object errors in brackets: a success below 0.99 on that clip, so the arm was not a candidate for the most accurate
configuration. Each algorithm's fast configuration on a hand is the faster, by the mean minutes over nine timed runs,
of its preset and its change with the fewest mean iterations to the target among those reaching it on all three clips (a
tie: the lower object error at 6,000); its most accurate one is the lower, by the object error over the three clips and
three seeds at 20,000 iterations, of its accurate preset and the arm (its fast preset or one of its four changes) with the
lowest object error at 6,000, trained for 20,000 iterations.

## Training time with the speed options

The three hands' earlier time rows, without the target-rate penalty, on one A100 40GB and on three with `--layout AWL`, are
superseded by their time rows with smooth targets ([the XHand](#the-xhand-with-the-target-rate-penalty), [the Allegro hand and
the Inspire hand](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)).

## More tasks

| goal | configuration (`train_hand`, add `--clip`) | result |
|---|---|---|
| every seed at a success of 0.99, a run within the motion check's bounds | SuperTrack: each hand's configuration with the target-rate penalty and one tuned change ([`settings.json`](settings.json)'s `supertrack`) | every seed at 0.99 or more on 7 of the 11 hand-task pairs; a run within the bounds on 8 |
| | SuperMimic: likewise ([`settings.json`](settings.json)'s `supermimic`) | every seed at 0.99 or more on 8 of the 11; a run within the bounds on 9 |

**In short:** with a tuning round of the same size for both (four changes of options they share, four of each one's own),
every reported seed is at a success of 0.99 or more on 7 of SuperTrack's 11 pairs and 8 of SuperMimic's, and a run within
the motion check's bounds exists on 8 and 9 (training seeds 0-2, L40S GPUs).

Five more demonstrations with the code above: the mustard bottle and the mug of DexYCB on the three hands, two of OakInk2
on the XHand, the hand SPIDER's example dataset retargets them to (stir beaker and pour tube: one hand moves one object,
in a stir and in OakInk2's `hold` of a tube), and GigaHands' making tea, a right and a left hand handling one teapot with one
state, one policy and one world model ([the task](../../docs/tasks/hand.md#hands)).

| task | task list | clip | frames (50 Hz) | hands |
|---|---|---|---|---|
| `mustard_bottle`, `mug` | `tasks.json` | DexYCB, as [above](#setup) | 106 | right |
| `stir_beaker`, `pour_tube` | `tool_tasks.json` | OakInk2 `stir_beaker`, `pour_tube` (SPIDER's names; the latter OakInk2's `hold`) | 221 | right |
| `tea` | `two_hand_tasks.json` | GigaHands `p36-tea`: the teapot lifted 15.2 cm, tilted and set down | 338 | right and left |

- **Configurations:** each hand's with the target-rate penalty, as this page's
  ([the XHand](#the-xhand-with-the-target-rate-penalty), [the other two hands](#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)),
  with the kept single change. SuperTrack: XHand `--target_rate_w 4 --st_cost_mean`, Allegro `--st_fail_w 5 --target_rate_w 4
  --st_cost_mean`, Inspire `--st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25`; SuperMimic: XHand
  and Allegro `--action_noise 0.2 --target_rate_w 4`, Inspire `hand-supermimic-accurate` with HOI's optimizer options and
  `--target_rate_w 12.5 --noise_free_frac 0.25`. [`settings.json`](settings.json) holds each pair's arguments for `run.sh`.
- **Tuning:** on every pair where either algorithm had a tuning seed below a success of 0.99, in two parts of four single
  changes each for both: options the two share (`--lr 2e-4`, `--action_noise 0.5`, `--reward_std_scale 2`,
  `--reward_std_scale 3`), then each algorithm's own (SuperTrack `--st_imag_noise` and `--st_fail_w`, each halved and
  doubled; SuperMimic `--lam 0.9` and `0.98`, `--critic_epochs 2` and `10`); training seeds 3-5 and evaluation seed 1,
  which the reported runs do not use. Each pair keeps, of no change and its eight changes, the one with the highest mean
  success, then the lowest mean object error ([the tuning](#tuning)).
- **Training:** 2,048 worlds, a fixed budget for both: 6,000 iterations, making tea 12,000; training seeds 0-2, on L40S
  GPUs, three or four runs to a GPU, so no times are given.
- **Evaluation:** the last checkpoint, 256 rollouts of the whole clip from perturbed starts, evaluation seed 0, as
  [above](#setup); with two hands a rollout also terminates when either palm is 15 cm from its reference. Every seed is
  listed (0 / 1 / 2). The reference targets' rows from the same perturbed starts as the policy's rollouts (SuperTrack's
  seed-0 evaluation).
- **Motion check and the runs shown:** `tools/hand_motion_check.py` on each run's unperturbed rollout against the kinematic
  reference, with the bounds of [the README's animations](#the-readmes-animations): the finger joints' share of velocity
  power above 5 Hz at most 2 times (on the Allegro and the Inspire hand read both ways, the mean of the joints' shares and
  power-weighted), their jerk at most 1.5 times and the targets' change per step at most 2 times the reference's. Per pair
  the run shown is, among the seeds whose unperturbed rollout succeeds and is within the bounds, the one with the lowest
  object error on it; where no seed is within the bounds, the lowest object error among those whose rollout succeeds,
  marked as outside the bounds.

```bash
python tools/download_hand_clips.py                                                      # the mustard bottle and the mug
python tools/download_hand_clips.py --tasks benchmarks/xhand_tracking/tool_tasks.json        # the two tool-use tasks
python tools/download_hand_clips.py --tasks benchmarks/xhand_tracking/two_hand_tasks.json    # making tea with two hands
ALGO=supertrack ROBOT=allegro benchmarks/xhand_tracking/run.sh mustard_bottle <seed>
ALGO=supermimic ROBOT=inspire TASKS=benchmarks/xhand_tracking/two_hand_tasks.json benchmarks/xhand_tracking/run.sh tea <seed>
```

| hand | task | | configuration | success | object position | object position, last frame | fingertips | object lift | motion check | shown |
|---|---|---|---|---|---|---|---|---|---|---|
| XHand | `mustard_bottle` | reference targets | | 4 % | 151.7 mm | 298.1 mm | 29.2 mm | -3.4 cm | | |
| | | SuperTrack | `--target_rate_w 4 --st_cost_mean` | 100.0 / 100.0 / 100.0 % | 1.6 / 1.6 / 1.6 mm | 0.4 / 0.4 / 0.4 mm | 7.0 / 7.0 / 7.0 mm | 24.1 / 24.1 / 24.1 cm | pass / pass / pass | seed 1 |
| | | SuperMimic | `--action_noise 0.2 --target_rate_w 4` | 100.0 / 100.0 / 100.0 % | 2.5 / 2.6 / 2.4 mm | 1.4 / 1.4 / 1.2 mm | 7.4 / 7.0 / 6.8 mm | 24.2 / 24.2 / 24.1 cm | pass / pass / pass | seed 2 |
|  | `mug` | reference targets | | 0 % | 136.4 mm | 313.0 mm | 30.3 mm | -0.2 cm | | |
| | | SuperTrack | `--target_rate_w 4 --st_cost_mean` | 99.6 / 100.0 / 100.0 % | 1.8 / 1.8 / 1.8 mm | 4.1 / 3.4 / 1.8 mm | 11.1 / 11.2 / 9.0 mm | 31.1 / 31.1 / 30.9 cm | pass / pass / fail | seed 0 |
| | | SuperMimic | `--action_noise 0.2 --target_rate_w 4` | 100.0 / 100.0 / 100.0 % | 2.6 / 2.4 / 2.9 mm | 1.4 / 1.9 / 2.0 mm | 6.8 / 7.5 / 7.5 mm | 31.1 / 31.1 / 31.0 cm | pass / pass / pass | seed 1 |
|  | `stir_beaker` | reference targets | | 0 % | 279.1 mm | 456.2 mm | 20.0 mm | -5.2 cm | | |
| | | SuperTrack | `--target_rate_w 4 --st_cost_mean` | 99.2 / 99.2 / 98.8 % | 4.3 / 3.6 / 5.6 mm | 7.3 / 5.9 / 8.9 mm | 5.9 / 5.9 / 6.2 mm | 3.8 / 3.8 / 3.8 cm | fail / fail / fail | seed 2, outside the bounds |
| | | SuperMimic | `--action_noise 0.2 --target_rate_w 4 --critic_epochs 10` | 100.0 / 100.0 / 100.0 % | 3.3 / 3.6 / 4.0 mm | 5.9 / 7.0 / 6.1 mm | 5.6 / 6.4 / 6.2 mm | 4.1 / 4.1 / 4.1 cm | fail / fail / fail | seed 0, outside the bounds |
|  | `pour_tube` | reference targets | | 0 % | 114.8 mm | 315.0 mm | 18.0 mm | -1.0 cm | | |
| | | SuperTrack | `--target_rate_w 4 --st_cost_mean` | 100.0 / 100.0 / 100.0 % | 2.0 / 2.1 / 2.2 mm | 1.2 / 1.6 / 1.4 mm | 5.9 / 7.0 / 6.9 mm | 3.5 / 3.5 / 3.5 cm | fail / fail / pass | seed 2 |
| | | SuperMimic | `--action_noise 0.2 --target_rate_w 4` | 100.0 / 100.0 / 96.1 % | 3.4 / 3.2 / 7.3 mm | 3.7 / 3.3 / 14.3 mm | 5.8 / 5.7 / 7.3 mm | 3.3 / 3.7 / 3.4 cm | pass / fail / fail | seed 0 |
|  | `tea` | reference targets | | 61 % | 37.8 mm | 50.5 mm | 43.2 mm | 1.3 cm | | |
| | | SuperTrack | `--target_rate_w 4 --st_cost_mean --reward_std_scale 2 --iterations 12000` | 100.0 / 100.0 / 99.6 % | 2.5 / 2.6 / 2.6 mm | 6.5 / 6.6 / 6.9 mm | 17.0 / 16.8 / 14.4 mm | -0.1 / -0.1 / -0.1 cm | pass / pass / fail | seed 0 |
| | | SuperMimic | `--target_rate_w 4 --action_noise 0.2 --iterations 12000 --critic_epochs 2` | 100.0 / 100.0 / 100.0 % | 5.1 / 5.4 / 5.1 mm | 6.7 / 6.7 / 7.1 mm | 11.9 / 13.5 / 11.5 mm | -0.1 / -0.1 / -0.1 cm | pass / pass / pass | seed 0 |
| Allegro | `mustard_bottle` | reference targets | | 100 % | 22.8 mm | 22.1 mm | 22.7 mm | 23.0 cm | | |
| | | SuperTrack | `--st_fail_w 5 --target_rate_w 4 --st_cost_mean` | 100.0 / 100.0 / 100.0 % | 1.5 / 1.3 / 1.3 mm | 0.4 / 0.3 / 0.3 mm | 4.9 / 5.8 / 5.8 mm | 24.1 / 24.1 / 24.1 cm | pass / pass / pass | seed 2 |
| | | SuperMimic | `--action_noise 0.2 --target_rate_w 4` | 100.0 / 100.0 / 100.0 % | 2.2 / 2.1 / 2.0 mm | 0.7 / 0.7 / 0.8 mm | 5.2 / 5.2 / 5.2 mm | 24.1 / 24.1 / 24.1 cm | pass / pass / pass | seed 2 |
|  | `mug` | reference targets | | 92 % | 46.7 mm | 54.5 mm | 22.6 mm | 26.0 cm | | |
| | | SuperTrack | `--st_fail_w 5 --reward_std_scale 3 --target_rate_w 4 --st_cost_mean` | 99.6 / 99.6 / 99.6 % | 2.2 / 2.3 / 1.9 mm | 1.8 / 1.8 / 2.0 mm | 6.8 / 6.6 / 6.6 mm | 30.9 / 30.9 / 30.9 cm | fail / fail / fail | seed 1, outside the bounds |
| | | SuperMimic | `--action_noise 0.2 --lam 0.9 --target_rate_w 4` | 100.0 / 100.0 / 99.6 % | 3.6 / 2.8 / 3.4 mm | 3.1 / 1.5 / 4.1 mm | 9.1 / 7.8 / 8.1 mm | 31.1 / 31.1 / 30.8 cm | fail / pass / fail | seed 1 |
|  | `tea` | reference targets | | 0 % | 150.1 mm | 102.9 mm | 11.6 mm | -0.0 cm | | |
| | | SuperTrack | `--st_fail_w 5 --iterations 12000 --st_imag_noise 0.4 --target_rate_w 4 --st_cost_mean` | 99.6 / 100.0 / 35.2 % | 4.1 / 3.9 / 56.5 mm | 8.6 / 10.1 / 58.7 mm | 18.0 / 16.8 / 26.4 mm | 0.0 / 0.3 / 0.4 cm | pass / pass / pass | seed 0 |
| | | SuperMimic | `--action_noise 0.2 --lr 2e-4 --iterations 12000 --target_rate_w 4` | 100.0 / 0.0 / 100.0 % | 4.5 / 106.6 / 4.7 mm | 6.9 / 163.9 / 6.9 mm | 15.8 / 30.0 / 15.3 mm | -0.1 / -0.2 / -0.1 cm | pass / fail / pass | seed 0 |
| Inspire | `mustard_bottle` | reference targets | | 0 % | 134.2 mm | 304.4 mm | 17.6 mm | -4.3 cm | | |
| | | SuperTrack | `--st_imag_noise 0.2 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 6000` | 90.2 / 71.1 / 100.0 % | 5.0 / 14.6 / 3.5 mm | 45.2 / 93.5 / 2.1 mm | 16.3 / 19.5 / 12.2 mm | 26.0 / 17.7 / 24.0 cm | pass / fail / fail | seed 0 |
| | | SuperMimic | `--config hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25 --iterations 6000` | 100.0 / 100.0 / 100.0 % | 5.7 / 5.5 / 5.5 mm | 7.3 / 5.7 / 6.3 mm | 11.5 / 10.7 / 11.3 mm | 23.9 / 24.1 / 24.0 cm | pass / pass / pass | seed 2 |
|  | `mug` | reference targets | | 0 % | 152.3 mm | 313.7 mm | 15.7 mm | -0.2 cm | | |
| | | SuperTrack | `--st_imag_noise 0.2 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 6000` | 100.0 / 100.0 / 100.0 % | 4.1 / 3.9 / 3.5 mm | 10.4 / 6.6 / 4.2 mm | 11.8 / 12.2 / 11.6 mm | 32.0 / 31.7 / 31.3 cm | fail / fail / fail | seed 2, outside the bounds |
| | | SuperMimic | `--config hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25 --reward_std_scale 2 --iterations 6000` | 100.0 / 100.0 / 94.5 % | 4.3 / 4.8 / 12.5 mm | 2.6 / 2.8 / 24.7 mm | 10.9 / 10.8 / 13.3 mm | 31.0 / 31.1 / 29.0 cm | fail / fail / fail | seed 0, outside the bounds |
|  | `tea` | reference targets | | 0 % | 124.3 mm | 73.8 mm | 11.6 mm | -0.0 cm | | |
| | | SuperTrack | `--st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --reward_std_scale 2 --iterations 12000` | 95.7 / 99.2 / 100.0 % | 8.9 / 5.3 / 3.6 mm | 16.2 / 11.1 / 8.6 mm | 9.7 / 11.8 / 9.3 mm | 0.3 / 0.3 / 0.1 cm | pass / pass / pass | seed 1 |
| | | SuperMimic | `--config hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25 --iterations 12000 --critic_epochs 10` | 100.0 / 100.0 / 100.0 % | 5.0 / 5.1 / 5.8 mm | 7.2 / 7.1 / 7.9 mm | 10.5 / 10.4 / 13.7 mm | -0.0 / -0.1 / -0.1 cm | pass / pass / pass | seed 0 |

On making tea the fingertips are both hands' and the teapot is set down where it started, so its lift at the end is about 0.

### Tuning

Success on tuning seeds 3 / 4 / 5 (evaluation seed 1, 256 perturbed starts), each pair's configuration with one change;
the kept one, over both parts, in bold. The XHand's and the Inspire's from their configurations above, the penalty
included; the Allegro's from its configuration of record without the penalty, which its reported runs add
([below](#the-target-rate-penalty-on-the-more-tasks)). Pairs where both algorithms had every tuning seed at 0.99 or more
got no changes.

The first part, options both algorithms share. Some of its changes are far outside one algorithm's working range, so on
those pairs it tried fewer than four usable changes: SuperTrack with `--action_noise 0.5` (0.0 % on every seed of the
XHand's stir beaker and tea, at most 1.2 % on the Allegro's tea), SuperMimic with `--reward_std_scale 3` on the XHand's
stir beaker and with `--action_noise 0.5` on the Allegro's tea. The second part, below, gives each algorithm four changes
of its own options.

| hand, task | algorithm | no change | `--lr 2e-4` | `--action_noise 0.5` | `--reward_std_scale 2` | `--reward_std_scale 3` |
|---|---|---|---|---|---|---|
| XHand, mustard bottle | SuperTrack | **100.0 / 100.0 / 100.0 %** |  |  |  |  |
| XHand, mustard bottle | SuperMimic | **100.0 / 100.0 / 100.0 %** |  |  |  |  |
| XHand, mug | SuperTrack | **100.0 / 99.2 / 100.0 %** |  |  |  |  |
| XHand, mug | SuperMimic | **100.0 / 100.0 / 100.0 %** |  |  |  |  |
| XHand, stir beaker | SuperTrack | **98.8 / 99.6 / 99.6 %** | 98.8 / 98.8 / 98.8 % | 0.0 / 0.0 / 0.0 % | 98.8 / 98.8 / 99.2 % | 99.6 / 98.8 / 99.6 % |
| XHand, stir beaker | SuperMimic | 100.0 / 100.0 / 99.6 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 17.2 % | 77.3 / 0.0 / 99.2 % |
| XHand, pour tube | SuperTrack | **99.6 / 99.6 / 100.0 %** |  |  |  |  |
| XHand, pour tube | SuperMimic | **100.0 / 99.6 / 100.0 %** |  |  |  |  |
| XHand, tea | SuperTrack | 100.0 / 100.0 / 98.0 % | 100.0 / 100.0 / 100.0 % | 0.0 / 0.0 / 0.0 % | **100.0 / 100.0 / 100.0 %** | 100.0 / 100.0 / 99.2 % |
| XHand, tea | SuperMimic | 100.0 / 99.6 / 100.0 % | 100.0 / 89.1 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % |
| Allegro, mustard bottle | SuperTrack | **100.0 / 100.0 / 100.0 %** |  |  |  |  |
| Allegro, mustard bottle | SuperMimic | **100.0 / 100.0 / 100.0 %** |  |  |  |  |
| Allegro, mug | SuperTrack | 99.6 / 99.6 / 99.6 % | 99.6 / 99.6 / 100.0 % | 100.0 / 99.2 / 99.6 % | 98.8 / 99.6 / 100.0 % | **100.0 / 100.0 / 99.6 %** |
| Allegro, mug | SuperMimic | 95.3 / 99.6 / 99.6 % | 99.6 / 100.0 / 100.0 % | 100.0 / 99.6 / 99.6 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % |
| Allegro, tea | SuperTrack | 77.7 / 82.0 / 11.3 % | 18.0 / 81.6 / 20.3 % | 0.0 / 1.2 / 0.8 % | 2.3 / 48.0 / 46.1 % | 77.7 / 0.8 / 66.4 % |
| Allegro, tea | SuperMimic | 0.4 / 77.7 / 84.8 % | **97.3 / 91.4 / 81.2 %** | 25.0 / 0.8 / 27.0 % | 87.1 / 89.1 / 88.3 % | 90.6 / 85.9 / 49.6 % |
| Inspire, mustard bottle | SuperTrack | 99.2 / 52.3 / 5.9 % | 97.7 / 53.1 / 18.4 % | 44.5 / 47.3 / 28.9 % | 46.1 / 50.8 / 62.9 % | 40.2 / 94.5 / 25.8 % |
| Inspire, mustard bottle | SuperMimic | **100.0 / 100.0 / 100.0 %** | 100.0 / 100.0 / 100.0 % | 52.7 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % |
| Inspire, mug | SuperTrack | 10.5 / 10.9 / 27.3 % | 0.0 / 0.0 / 58.2 % | 4.7 / 18.8 / 38.3 % | 18.0 / 5.1 / 38.7 % | 3.1 / 3.1 / 0.0 % |
| Inspire, mug | SuperMimic | 96.1 / 76.6 / 95.3 % | 84.0 / 77.7 / 99.6 % | 74.6 / 98.8 / 100.0 % | **100.0 / 100.0 / 100.0 %** | 100.0 / 100.0 / 100.0 % |
| Inspire, tea | SuperTrack | 100.0 / 88.3 / 0.0 % | 0.0 / 0.0 / 2.0 % | 97.3 / 97.3 / 100.0 % | **100.0 / 100.0 / 100.0 %** | 96.5 / 0.0 / 81.6 % |
| Inspire, tea | SuperMimic | 100.0 / 100.0 / 100.0 % | 60.5 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 75.4 % | 95.3 / 100.0 / 85.5 % |

The second part, each algorithm's own options, on the same pairs, from the same configurations (no change: the first
table's). SuperTrack's two are halved and doubled from the pair's value: `--st_imag_noise` 0.2 on the XHand and the
Allegro, 0.1 on the Inspire hand; `--st_fail_w` 2 on the XHand and the Inspire hand, 5 on the Allegro.

| hand, task | SuperTrack: `--st_imag_noise` halved | doubled | `--st_fail_w` halved | doubled |
|---|---|---|---|---|
| XHand, stir beaker | 98.8 / 99.2 / 99.2 % | 99.2 / 99.2 / 98.8 % | 98.8 / 99.2 / 98.8 % | 99.2 / 98.4 / 98.8 % |
| XHand, tea | 0.0 / 4.3 / 0.0 % | 100.0 / 100.0 / 99.6 % | 7.4 / 100.0 / 100.0 % | 92.2 / 100.0 / 100.0 % |
| Allegro, mug | 99.6 / 100.0 / 98.4 % | 99.6 / 99.6 / 98.8 % | 99.6 / 99.6 / 100.0 % | 100.0 / 99.6 / 100.0 % |
| Allegro, tea | 32.4 / 9.8 / 23.4 % | **99.6 / 100.0 / 96.1 %** | 67.6 / 0.4 / 82.0 % | 42.6 / 25.4 / 0.8 % |
| Inspire, mustard bottle | 60.9 / 43.8 / 6.6 % | **72.7 / 100.0 / 100.0 %** | 82.8 / 5.1 / 94.9 % | 89.8 / 81.2 / 16.4 % |
| Inspire, mug | 0.0 / 0.0 / 1.2 % | **100.0 / 100.0 / 100.0 %** | 5.9 / 33.6 / 15.6 % | 4.7 / 2.3 / 34.8 % |
| Inspire, tea | 90.2 / 99.6 / 83.2 % | 100.0 / 100.0 / 99.2 % | 99.2 / 84.0 / 95.3 % | 99.6 / 93.4 / 0.0 % |

| hand, task | SuperMimic: `--lam 0.9` | `--lam 0.98` | `--critic_epochs 2` | `--critic_epochs 10` |
|---|---|---|---|---|
| XHand, stir beaker | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 99.6 / 100.0 / 100.0 % | **100.0 / 100.0 / 100.0 %** |
| XHand, tea | 100.0 / 100.0 / 99.6 % | 100.0 / 100.0 / 100.0 % | **100.0 / 100.0 / 100.0 %** | 91.0 / 100.0 / 100.0 % |
| Allegro, mug | **100.0 / 100.0 / 100.0 %** | 100.0 / 100.0 / 99.6 % | 99.6 / 100.0 / 100.0 % | 99.6 / 100.0 / 100.0 % |
| Allegro, tea | 22.3 / 99.2 / 20.7 % | 59.0 / 13.7 / 47.3 % | 0.0 / 67.2 / 3.5 % | 84.8 / 43.8 / 18.0 % |
| Inspire, mustard bottle | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % | 100.0 / 100.0 / 100.0 % |
| Inspire, mug | 100.0 / 95.7 / 91.4 % | 92.6 / 100.0 / 70.3 % | 100.0 / 100.0 / 95.3 % | 67.2 / 98.8 / 85.5 % |
| Inspire, tea | 93.4 / 100.0 / 100.0 % | 100.0 / 99.2 / 100.0 % | 98.4 / 100.0 / 100.0 % | **100.0 / 100.0 / 100.0 %** |

Where several of a pair's nine settings share the highest mean success, the lowest mean object error decides (mean over
the tuning seeds): XHand stir beaker, SuperMimic, `--critic_epochs 10` 3.5 mm against `--lam 0.98` 3.6, `--lam 0.9` 3.7
and `--lr 2e-4` 4.3 mm; XHand tea, SuperTrack, `--reward_std_scale 2` 2.5 mm against `--lr 2e-4` 2.6 mm; XHand tea,
SuperMimic, `--critic_epochs 2` 4.9 mm against `--lam 0.98` 5.2 and `--action_noise 0.5` 5.8 mm; Allegro mug, SuperTrack,
`--reward_std_scale 3` 1.7 mm against `--st_fail_w 10` 1.8 mm; Allegro mug, SuperMimic, `--lam 0.9` 2.5 mm against
`--reward_std_scale 3` 4.7 mm; Inspire mustard bottle, SuperMimic, no change 5.5 mm against `--critic_epochs 10` and
`--lam 0.9` 5.7 mm; Inspire mug, SuperMimic, `--reward_std_scale 2` 4.4 mm against `--reward_std_scale 3` 5.5 mm;
Inspire tea, SuperMimic, `--critic_epochs 10` 4.9 mm against `--action_noise 0.5` 5.4 mm.

The second part changed the kept configuration on seven pairs, mean over the tuning seeds from the first part's kept one:
SuperTrack on three, with `--st_imag_noise` doubled (success: the Allegro's tea 57.0 to 98.6 %, the Inspire hand's
mustard bottle 56.4 to 90.9 % and mug 20.6 to 100.0 %); SuperMimic on four, at the same success of 100.0 % with a lower
object error (the XHand's stir beaker with `--critic_epochs 10` 4.3 to 3.5 mm and tea with `--critic_epochs 2` 5.8 to
4.9 mm, the Allegro's mug with `--lam 0.9` 4.7 to 2.5 mm, the Inspire hand's tea with `--critic_epochs 10` 5.4 to 4.9 mm).

### The target-rate penalty on the more tasks

The Allegro hand's runs without the penalty (its configurations of record before it, with the kept change) are outside the
motion check's bounds on every pair (seed 0); with it, success over seeds 0 / 1 / 2:

| hand, task | algorithm | without the penalty: success | object position | with `--target_rate_w 4`: success | object position | motion check without / with (seed 0) |
|---|---|---|---|---|---|---|
| Allegro, mustard bottle | SuperTrack | 100.0 / 100.0 / 100.0 % | 1.4 / 1.3 / 1.2 mm | 100.0 / 100.0 / 100.0 % | 1.5 / 1.3 / 1.3 mm | fails / passes |
| Allegro, mustard bottle | SuperMimic | 100.0 / 100.0 / 100.0 % | 2.1 / 2.2 / 2.0 mm | 100.0 / 100.0 / 100.0 % | 2.2 / 2.1 / 2.0 mm | fails / passes |
| Allegro, mug | SuperTrack | 98.8 / 98.8 / 99.6 % | 3.1 / 2.8 / 2.2 mm | 99.6 / 99.6 / 99.6 % | 2.2 / 2.3 / 1.9 mm | fails / fails |
| Allegro, mug | SuperMimic | 99.2 / 99.6 / 100.0 % | 6.3 / 10.7 / 4.3 mm | 99.2 / 99.2 / 99.6 % | 8.1 / 6.7 / 5.1 mm | fails / fails |
| Allegro, tea | SuperTrack | 82.0 / 9.0 / 2.7 % | 27.4 / 95.8 / 106.7 mm | 99.6 / 0.0 / 100.0 % | 3.5 / 100.9 / 2.5 mm | fails / passes |
| Allegro, tea | SuperMimic | 97.3 / 9.0 / 39.8 % | 10.2 / 115.1 / 65.1 mm | 100.0 / 0.0 / 100.0 % | 4.5 / 106.6 / 4.7 mm | fails / passes |

At twice the weight (`--target_rate_w 8`, seed 0) the Allegro's mug is still outside the bounds for both algorithms, as are
the XHand's stir beaker and SuperTrack's pour tube at twice the XHand's weight.

This table is from the first part's kept changes. After the second part the Allegro's mug with SuperMimic and its tea
with SuperTrack have new configurations (`--lam 0.9`, `--st_imag_noise 0.4`), with the penalty as above; with it, each
has a run within the bounds ([the table above](#more-tasks)).

## A G1 with Inspire hands

GigaHands' making tea carried out by a Unitree G1 with the two Inspire hands on its wrists
([`build_g1_hand_task.py`](../../tools/build_g1_hand_task.py), [`g1_hands.py`](../../ndm_gym/robots/g1_hands.py)). The
hands' bases replace the G1's rubber hands; the G1 stands at a small table whose top is the clip's floor, and its arms are
solved by inverse kinematics so that each base keeps the clip's pose, clear of the robot's body. The policy drives each
arm's seven hinges and each hand's twelve finger joints. The arms' model: position servos of stiffness 1,000 on joints of
armature 1 (a damping ratio of 1), as SPIDER's floating palms' hinges; the G1's own shapes without contacts; the pelvis,
the legs and the waist fixed; after a walk, the walk replayed. Two tasks:

- **standing:** the G1 at the table for the whole clip (338 frames);
- **walk, then tea:** the G1 walks 4.35 m to the table (LAFAN1's `walk1_subject1` retargeted to the G1, up to its frame
  3,600), its arms clear of its legs and the table, then reaches for the clip's first pose in 1 s and makes tea. The walk
  is the reference's, replayed; the task is the reach and the tea (387 frames).

```bash
TEA=data/spider/processed/gigahand/inspire/bimanual/p36-tea/0
python tools/build_g1_hand_task.py --clip $TEA --out data/g1_hands/tea
python tools/build_g1_hand_task.py --clip $TEA --walk data/lafan1_g1/walk1_subject1.csv --stand 3600 --out data/g1_hands/walk_tea
python -m ndm_gym.train_hand --config hand-supermimic-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 \
       --clip data/g1_hands/walk_tea/0 --seed 0 --log_dir logs/g1_walk_tea_s0
python -m ndm_gym.evaluate_hand --save_targets --ckpt logs/g1_walk_tea_s0/last.pt --out logs/g1_walk_tea_s0/evaluation
MUJOCO_GL=egl python tools/render_g1_hands.py --task data/g1_hands/walk_tea --rollout logs/g1_walk_tea_s0/evaluation/rollout.npz \
       --out g1_walk_tea.mp4 --webp g1_walk_tea.webp
```

**In short:** with the same options, seeds and tuning, the success (SuperTrack / SuperMimic) is 56.9 ± 24.2 and 99.7 ± 0.6 %
standing, over ten seeds, and 22.3-69.1 and 77.3-98.4 % after the walk, over three. Seed 0's run passes the motion check in
three of the four pairs; SuperMimic's after the walk does not (the targets' change per step 2.3 times the reference's) and is
not shown.

| task | | configuration | success | object position | object position, last frame | fingertips | motion check (seed 0) |
|---|---|---|---|---|---|---|---|
| standing | reference targets | | 0 % | 142.8 mm | 93.9 mm | 117.9 mm | |
| | SuperTrack | `--config hand-supertrack-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 --st_cost_mean` | 56.9 ± 24.2 % | 34.4 ± 14.4 mm | 37.1 ± 15.4 mm | 35.2 ± 8.0 mm | passes |
| | SuperMimic | `--config hand-supermimic-fast --iterations 12000 --action_noise 0.5 --target_rate_w 4` | 99.7 ± 0.6 % | 8.2 ± 0.7 mm | 9.2 ± 0.7 mm | 19.0 ± 0.7 mm | passes |
| walk, then tea | reference targets | | 0 % | 127.7 mm | 95.7 mm | 100.8 mm | |
| | SuperTrack | `--config hand-supertrack-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 --st_cost_mean` | 22.3 / 69.1 / 62.1 % | 45.7 / 26.9 / 26.1 mm | 57.0 / 46.3 / 43.2 mm | 31.8 / 27.4 / 30.4 mm | passes |
| | SuperMimic | `--config hand-supermimic-fast --iterations 12000 --lr 2e-4 --target_rate_w 4` | 77.3 / 92.2 / 98.4 % | 25.1 / 16.1 / 8.0 mm | 17.6 / 23.4 / 8.6 mm | 21.0 / 18.8 / 16.3 mm | fails: target change 2.3x |

Standing: mean ± standard deviation over training seeds 0-2 and 6-12 (3-5 were the tuning's), ten because runs of SuperMimic
succeed in all their rollouts. All 256 rollouts succeed in none of SuperTrack's ten runs and in seven of SuperMimic's ten; no
run fails in all of them. After the walk: seeds 0 / 1 / 2. Every seed, standing:

| seed | 0 | 1 | 2 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| success, %: SuperTrack | 73.4 | 81.6 | 39.8 | 44.1 | 22.7 | 82.0 | 60.9 | 18.8 | 64.5 | 81.6 |
| success, %: SuperMimic | 100.0 | 98.4 | 100.0 | 100.0 | 99.6 | 98.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| object position, mm: SuperTrack | 19.0 | 24.1 | 33.2 | 27.3 | 53.0 | 27.8 | 33.1 | 66.7 | 29.9 | 29.4 |
| object position, mm: SuperMimic | 7.8 | 9.3 | 8.0 | 8.1 | 8.2 | 9.5 | 8.1 | 8.4 | 7.4 | 7.4 |

- **Configurations:** each algorithm's fast configuration at 12,000 iterations with the target-rate penalty
  (`--target_rate_w 4`, SuperTrack also `--st_cost_mean`, as the XHand's [above](#the-xhand-with-the-target-rate-penalty)),
  and one single change, the same four tried for both ([below](#the-g1s-tuning)).
- **Training:** 2,048 worlds, a fixed budget for both, 12,000 iterations; the measure is the error at this budget. Seeds 0-2
  on L40S GPUs, 6-12 on A100 80GB GPUs, three or four runs to a GPU, so no times are given.
- **Evaluation:** the last checkpoint, 256 rollouts from perturbed starts, evaluation seed 0.
- **Motion check:** `tools/hand_motion_check.py` on seed 0's unperturbed rollout against the kinematic reference, the arms'
  hinges counted as the palms': the finger joints' jerk at most 1.5 times, their share of velocity power above 5 Hz and the
  position targets' change per step at most 2 times the reference's. A run that fails is reported and not shown. Standing,
  the runs of seeds 6-12 were checked as well: five of SuperTrack's seven pass (seeds 9 and 10: target change 2.1 and 2.2
  times) and all seven of SuperMimic's.
- **The reference's targets,** replayed without a policy, succeed in no rollout, as on most of the clips above.

### The G1's tuning

Both algorithms got the same single changes (`--lr 2e-4`, `--action_noise 0.5`, `--reward_std_scale 2`,
`--reward_std_scale 3`) on training seeds 3-5 and evaluation seed 1, which the reported runs do not use; each pair keeps
the one with the highest mean success, then the lowest mean object error (in bold). Success on seeds 3 / 4 / 5, without
the penalty:

| task | algorithm | no change | `--lr 2e-4` | `--action_noise 0.5` | `--reward_std_scale 2` | `--reward_std_scale 3` |
|---|---|---|---|---|---|---|
| standing | SuperTrack | 0.4 / 27.7 / 23.8 % | **10.2 / 21.5 / 35.5 %** | 0.0 / 27.3 / 34.8 % | 0.0 / 13.7 / 0.0 % | 2.3 / 27.3 / 17.6 % |
| standing | SuperMimic | 99.2 / 98.8 / 100.0 % | 100.0 / 87.9 / 98.0 % | **100.0 / 100.0 / 100.0 %** | 98.4 / 99.6 / 98.0 % | 98.8 / 99.6 / 94.9 % |
| walk, then tea | SuperTrack | 9.4 / 3.9 / 0.0 % | **40.2 / 43.4 / 14.8 %** | 22.7 / 1.2 / 0.8 % | 5.9 / 0.0 / 16.0 % | 14.5 / 0.4 / 19.1 % |
| walk, then tea | SuperMimic | 98.8 / 97.3 / 98.0 % | **96.9 / 98.8 / 100.0 %** | 98.8 / 86.3 / 91.8 % | 100.0 / 96.1 / 99.6 % | 96.5 / 100.0 / 99.2 % |

After the walk three of SuperMimic's changes share a mean success of 98.6 %; the mean object error decides: 9.4 mm with
`--lr 2e-4`, 15.0 mm with `--reward_std_scale 3` and 15.7 mm with `--reward_std_scale 2`.

Without the target-rate penalty every pair's reported run failed the motion check; with it, success over seeds 0 / 1 / 2:

| task | algorithm | without the penalty: success | object position | with it: success | object position | motion check without / with |
|---|---|---|---|---|---|---|
| standing | SuperTrack | 43.8 / 2.3 / 70.7 % | 55.6 / 91.6 / 46.9 mm | 73.4 / 81.6 / 39.8 % | 19.0 / 24.1 / 33.2 mm | fails / passes |
| standing | SuperMimic | 99.2 / 100.0 / 100.0 % | 14.7 / 13.2 / 19.6 mm | 100.0 / 98.4 / 100.0 % | 7.8 / 9.3 / 8.0 mm | fails / passes |
| walk, then tea | SuperTrack | 28.1 / 10.2 / 39.1 % | 58.5 / 60.3 / 45.2 mm | 22.3 / 69.1 / 62.1 % | 45.7 / 26.9 / 26.1 mm | fails / passes |
| walk, then tea | SuperMimic | 100.0 / 98.0 / 100.0 % | 7.6 / 10.5 / 7.1 mm | 77.3 / 92.2 / 98.4 % | 25.1 / 16.1 / 8.0 mm | fails / fails |

### The whole body

The same making tea with the G1's whole body in the human-object pipeline (`ndm_gym.train_hoi`, HDMI's task on Isaac Lab
with MuJoCo-Warp): one policy, trained from scratch in one stage, drives all 53 joints; it walks the 4.35 m, keeps its
balance, reaches, lifts the teapot with the left hand and pours with the right hand on the lid.

| goal | configuration | success | teapot lifted | keypoints | object position |
|---|---|---:|---:|---:|---:|
| the whole body, 9,000 iterations | `hoi-supertrack` with `--task g1_inspire_walk_tea --pi_batch 2048` | 96.8 ± 3.0 % | 96.7 ± 3.0 % | 15.8 ± 0.3 mm | 25.2 ± 1.2 mm |
| | `hoi-supermimic` with the same | 96.8 ± 6.3 % | 67.3 ± 46.3 % | 40.5 ± 4.5 mm | 41.9 ± 9.1 mm |

**In short:** with the same budget, success (a proxy: the episode reaches the clip's end) is 96.8 ± 3.0 and 96.8 ± 6.3 %
over ten seeds (SuperTrack / SuperMimic), the episodes that also lift the teapot 96.7 ± 3.0 and 67.3 ± 46.3 % (10 and 7
of the ten runs lift it: a median rise of at least half the reference's), the keypoint error 15.8 ± 0.3 and 40.5 ± 4.5
mm, the teapot's position error 25.2 ± 1.2 and 41.9 ± 9.1 mm.

Mean ± standard deviation over training seeds 0-9. Every episode of the 2,048 succeeds in 0 of SuperTrack's ten runs and
in 1 of SuperMimic's ten. Every seed:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| success, %: SuperTrack | 98.0 | 91.9 | 98.1 | 98.5 | 99.5 | 99.3 | 96.8 | 98.0 | 97.3 | 90.9 |
| success, %: SuperMimic | 100.0 | 98.9 | 95.1 | 99.9 | 99.9 | 79.6 | 99.9 | 99.3 | 95.7 | 99.8 |
| keypoints, mm: SuperTrack | 15.6 | 16.0 | 16.2 | 15.9 | 15.4 | 15.8 | 15.8 | 15.4 | 15.8 | 16.0 |
| keypoints, mm: SuperMimic | 45.3 | 42.3 | 32.5 | 41.3 | 41.9 | 35.1 | 42.9 | 37.9 | 38.5 | 47.1 |
| object position, mm: SuperTrack | 24.7 | 27.2 | 24.2 | 25.0 | 25.1 | 24.4 | 25.8 | 24.4 | 24.3 | 27.3 |
| object position, mm: SuperMimic | 38.3 | 54.3 | 38.9 | 31.0 | 35.9 | 37.5 | 54.8 | 38.3 | 35.1 | 54.6 |
| teapot lifted, %: SuperTrack | 97.9 | 91.7 | 98.0 | 97.9 | 99.5 | 99.1 | 96.9 | 98.3 | 96.9 | 90.9 |
| teapot lifted, %: SuperMimic | 100.0 | 2.1 | 95.6 | 100.0 | 99.5 | 80.2 | 0.0 | 99.2 | 96.3 | 0.2 |
| teapot's rise, median, mm: SuperTrack | 126 | 124 | 125 | 124 | 127 | 123 | 126 | 123 | 123 | 123 |
| teapot's rise, median, mm: SuperMimic | 127 | 4 | 117 | 121 | 121 | 129 | 6 | 122 | 122 | 4 |

- **Configurations:** HDMI's tasks' [`hoi-supertrack` and `hoi-supermimic`](../hdmi_hoi/results.md#configurations) with one
  change, the same for both: `--pi_batch 2048` in place of 4,096, which does not fit SuperMimic with 53 joints in 80 GB.
  Neither was tuned on this task. The task's own terms (below) are the same for both and were settled on runs of both with
  seed 0.
- **Budget:** 9,000 iterations each, the configurations' own, fixed before the runs. The measure is the error at this
  budget, on the last checkpoint. From 8,000 to 9,000 iterations the keypoint error changes by -0.2 ± 0.3 mm (SuperTrack) and
  1.3 ± 6.2 mm (SuperMimic) over the seeds; it falls at both of the last two checkpoints in 6 and 2 of the ten runs.
- **Training:** each run alone on an A100 80GB SXM4: 2.01-2.03 h (SuperTrack) and 1.87-1.91 h (SuperMimic), compiling
  included.
- **Evaluation:** `ndm_gym.evaluate_hoi`, 2,048 episodes from the clip's first frame. Success is HDMI's measure with
  this task's tighter terminations: the episode reaches the clip's end, that is, no termination ends it before. A term
  ends an episode once its error has been over the limit for 25 steps in a row (0.5 s), as in HDMI. It is a proxy: it
  does not check that the teapot leaves the table. The object term ends an episode at 150 mm of error, more than the
  reference's rise: an episode in which the teapot tips on the table keeps an error of about 110-150 mm while the
  reference has it lifted, and goes on.
- **Teapot lifted:** the share of the 2,048 episodes that reach the clip's end and in which the teapot's lowest point
  rises at least half as far as in the reference (119 mm), for both algorithms alike
  ([`tools/hoi_lift_check.py`](../../tools/hoi_lift_check.py)). It was added after the runs and measured on a second
  evaluation of the same checkpoints and starts, whose success is within 0.7 points of the first's in every run. The
  rise is the median over the episodes that reach the end; a run lifts the teapot if it is at least half the reference's.

| mean over the episodes, seeds 0-9 | SuperTrack | SuperMimic |
|---|---:|---:|
| root position, mm | 13.8 ± 0.2 | 25.9 ± 5.2 |
| joint angles (HDMI's 19 tracked joints), rad | 0.029 ± 0.001 | 0.063 ± 0.007 |
| object orientation, rad | 0.053 ± 0.003 | 0.073 ± 0.008 |

The same evaluation of earlier checkpoints (seeds 0-9, by iteration):

| | | 7,000 | 8,000 | 9,000 |
|---|---|---|---|---|
| success, % | SuperTrack | 96.8 ± 2.4 | 95.8 ± 4.0 | 96.8 ± 3.0 |
|  | SuperMimic | 98.4 ± 1.4 | 97.7 ± 3.8 | 96.8 ± 6.3 |
| keypoints, mm | SuperTrack | 16.1 ± 0.4 | 16.0 ± 0.4 | 15.8 ± 0.3 |
|  | SuperMimic | 39.5 ± 5.6 | 39.1 ± 4.7 | 40.5 ± 4.5 |
| object position, mm | SuperTrack | 25.4 ± 0.6 | 25.7 ± 1.8 | 25.2 ± 1.2 |
|  | SuperMimic | 46.0 ± 10.7 | 44.1 ± 9.8 | 41.9 ± 9.1 |

**The motion** beside the reference's ([`tools/hoi_motion_check.py`](../../tools/hoi_motion_check.py), four recorded
episodes per seed, seeds 0-9). The reference is low-passed at 3 Hz from the reach on, so its own jerk is low:

| | reference | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| legs: jerk, rad/s³ (times the reference's) | 807 | 1062 ± 50 (1.3) | 1125 ± 38 (1.4) |
| legs: velocity power above 5 Hz, % | 4.7 | 9.7 ± 0.3 | 12.2 ± 0.6 |
| waist: jerk, rad/s³ (times the reference's) | 72 | 413 ± 37 (5.7) | 377 ± 13 (5.2) |
| waist: velocity power above 5 Hz, % | 0.8 | 23.9 ± 2.3 | 23.8 ± 1.0 |
| arms: jerk, rad/s³ (times the reference's) | 122 | 329 ± 31 (2.7) | 319 ± 23 (2.6) |
| arms: velocity power above 5 Hz, % | 0.3 | 1.8 ± 0.4 | 1.6 ± 0.2 |
| fingers: jerk, rad/s³ (times the reference's) | 85 | 255 ± 18 (3.0) | 213 ± 11 (2.5) |
| fingers: velocity power above 5 Hz, % | 0.1 | 3.2 ± 0.4 | 3.1 ± 0.2 |
| teapot: jerk, m/s³ (times the reference's) | 8 | 61 ± 6 (7.6) | 73 ± 12 (9.0) |
| teapot: velocity power above 5 Hz, % | 0.6 | 7.2 ± 2.9 | 7.7 ± 2.2 |
| foot slip per step in contact, mm | 0.4 | 0.5 ± 0.1 | 4.2 ± 0.2 |
| deepest hand mesh in the teapot, mm | | 6.6 ± 0.4 (at most 7.4) | 8.9 ± 1.6 (at most 11.9) |

- **The pick-up is abrupt:** the teapot tips by 33° within 0.4 s as the left hand lifts it, in the reference already, and
  the policies follow it.
- **Hands:** the fingers' meshes enter the teapot's by a few millimetres at its handle and lid, at most 7.4 mm in
  SuperTrack's runs and 11.9 mm in SuperMimic's. While the teapot is lifted the right hand's collision shapes touch it,
  at the lid, at every frame checked (seed 0, four episodes per algorithm, every fifth frame).
- **Feet:** SuperMimic's foot slip comes from the swing, in which its toes scuff the floor: within 5 mm of it for 64-82 % of
  the swing, against 10-15 % for SuperTrack and 7 % for the reference (two episodes per seed).
- **Episodes:** four of SuperTrack's forty recorded episodes and one of SuperMimic's forty end early, between frames 376
  and 424 of 663.

**The reference** is the walk and, from the reach on, the rollout of an arms-and-hands policy on SPIDER's kinematic
retarget (the hands' prior, [`build_g1_wholebody_clip.py`](../../tools/build_g1_wholebody_clip.py)), its arms, fingers
and teapot low-passed at 3 Hz with no phase shift. For the prior the hands collide as they look (`--solid_hands`: each
link's convex hull; SPIDER's shapes are smaller than the meshes, and the drawn fingers pass through the teapot). Both
algorithms were trained on it as in the table [above](#a-g1-with-inspire-hands) (12,000 iterations, `--lr 2e-4
--target_rate_w 4`, seeds 0 / 1 / 2, A100 80GB, three runs to a GPU): success 75.8 / 19.9 / 83.6 % (SuperTrack) and 91.8
/ 97.3 / 98.8 % (SuperMimic), the teapot's position error 28.6 / 59.0 / 24.8 and 16.4 / 10.4 / 8.7 mm; the motion check:
passes on every seed and on seeds 1 and 2 (seed 0's target change is 2.1 times the reference's, the bound 2). The clip
is the rollout of the run with the highest success and the lowest error of the six, SuperMimic's seed 2, whose right
hand also stays on the lid. Both algorithms track this one clip. Its joints stay within their limits (0.001 rad), move
at most at 7.8 rad/s, and its feet slip 0.4 mm.

**The task** (`g1_inspire_walk_tea`) is HDMI's with these changes, the same for both algorithms:

- **Teapot:** 0.6-1.0 kg, an empty one's mass. SPIDER's weighs 2.2 kg (its mesh at water's density), more than the fingers'
  motors (5 N m) and the wrists hold at arm's length.
- **Ends of an episode:** 0.15 m of object error (HDMI: 0.5 m) or 0.5 rad of torso orientation error (1.2 rad), for 25 steps
  in a row.
- **Tracking terms:** the object with a 0.1 m kernel (0.5 m); the pelvis's position with a 0.1 m kernel at weight 1 (0.5 m
  at 0.5); the fingertips, the finger joints, the wrists' and fingers' velocities and the torso's orientation added; the
  wrists and fingers also in the teapot's frame while they hold it (a 0.04 m kernel). Each hand's contact force is summed
  over its palm and fingers.
- **Smooth actions:** the action rate costs five times HDMI's, and the policy's targets for the arms and fingers pass a
  first-order filter of about 2.5 Hz. The filter starts an episode at the reference's action, but the delayed actions before
  the policy's first are zero, as in HDMI: for the first 10 to 30 ms the targets move toward the default pose.
- **Wrist velocities:** the clip's are the wrist link's alone, the simulator's the link's with the hand fixed to it. For the
  same motion the velocities of the two centres of mass differ by 80 to 90 mm/s on average and by at most 470 mm/s, so
  the keypoints' linear-velocity term reads an error there even on perfect tracking. Positions are not affected.

```bash
# the hands' prior: the arms and hands with solid hands, SuperMimic, and its rollout as the clip
TEA=data/spider/processed/gigahand/inspire/bimanual/p36-tea/0
python tools/build_g1_hand_task.py --clip $TEA --walk data/lafan1_g1/walk1_subject1.csv --stand 3600 --solid_hands --out data/g1_hands/walk_tea_solid
python -m ndm_gym.train_hand --config hand-supermimic-fast --iterations 12000 --lr 2e-4 --target_rate_w 4 \
       --clip data/g1_hands/walk_tea_solid/0 --seed 2 --log_dir logs/g1_prior
python -m ndm_gym.evaluate_hand --save_targets --ckpt logs/g1_prior/last.pt --out logs/g1_prior/evaluation --seed 0
python tools/build_g1_wholebody_clip.py --task data/g1_hands/walk_tea_solid --rollout logs/g1_prior/evaluation/rollout.npz --smooth_hz 3 \
       --name g1_inspire_walk_tea --out data/g1_hands/wholebody
python tools/g1_wholebody_usd.py data/g1_hands/wholebody data/hdmi/g1_inspire/g1_inspire_walk_tea
mkdir -p data/hdmi/clips
cp data/g1_hands/wholebody/robot.xml data/hdmi/g1_inspire/
cp data/g1_hands/wholebody/g1_inspire_walk_tea.{npz,json} data/hdmi/clips/
# training, evaluation and the motion check; hoi-supermimic for SuperMimic
python -m ndm_gym.train_hoi --config hoi-supertrack --pi_batch 2048 --task g1_inspire_walk_tea --seed 0 --log_dir logs/g1_whole_st_s0
python -m ndm_gym.evaluate_hoi --run_dir logs/g1_whole_st_s0 --ckpt logs/g1_whole_st_s0/last.pt --out_json logs/g1_whole_st_s0/evaluation.json
python -m ndm_gym.evaluate_hoi --run_dir logs/g1_whole_st_s0 --ckpt logs/g1_whole_st_s0/last.pt --num_envs 64 \
       --record logs/g1_whole_st_s0/rollout.npz --record_envs 4 --out_json logs/g1_whole_st_s0/evaluation64.json
python tools/hoi_motion_check.py logs/g1_whole_st_s0/rollout.npz --robot data/hdmi/g1_inspire/robot.xml
# the teapot lifted, over all episodes
python -m ndm_gym.evaluate_hoi --run_dir logs/g1_whole_st_s0 --ckpt logs/g1_whole_st_s0/last.pt --num_envs 2048 \
       --record logs/g1_whole_st_s0/rollout2048.npz --record_envs 2048 --out_json logs/g1_whole_st_s0/evaluation2048.json
python tools/hoi_lift_check.py logs/g1_whole_st_s0/rollout2048.npz --object data/g1_hands/wholebody/object.xml
```

## Training time

These times are before the speed options ([with them](#training-time-with-the-speed-options)).

Each run trains alone on an A100 40GB for 6,000 iterations with the systems options, three training seeds per
configuration; its checkpoints, every 200 iterations, are evaluated after training as above. A run's time is its
training wall clock (compilation, the CUDA graphs' captures and the checkpoints' writes included) at its first
checkpoint from which every later one has a success of 0.99 or more with the object within 10 mm (-: none; SuperTrack's
seed 1 on `can` ends at a success of 0.988). Iterations/s are with policy updates (the log's rows 1,000-3,000).

| task | | seeds | minutes to a success of 0.99 with the object within 10 mm ↓ | iterations/s ↑ | object position at 6,000 ↓ |
|---|---|---|---|---|---|
| `apple` | SuperTrack | 0, 1, 2 | 0.9, 1.7, 0.9 | 11.7 | 2.6 ± 0.1 mm |
| | SuperMimic, defaults | 0, 1, 2 | 4.9, 4.2, 6.3 | 9.5 | 3.7 ± 0.2 mm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 5.3, 2.1, 1.4 | 9.4 | 3.5 ± 0.2 mm |
| | SuperTrack, with Muon, the policy average and the rate ramp | 0, 1, 2 | 0.9, 0.9, 0.9 | 11.4 | 2.5 ± 0.0 mm |
| | SuperMimic, HDMI's settings at γ 0.99, with them | 0, 1, 2 | 1.4, 1.0, 1.4 | 9.2 | 3.2 ± 0.0 mm |
| `oakink_a01002` | SuperTrack | 0, 1, 2 | 2.3, 4.5, 4.8 | 12.0 | 2.4 ± 1.0 mm |
| | SuperMimic, defaults | 0, 1, 2 | 2.7, 3.4, 5.9 | 9.6 | 3.6 ± 0.4 mm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 1.7, 1.3, 1.3 | 9.7 | 3.3 ± 0.3 mm |
| | SuperTrack, with Muon, the policy average and the rate ramp | 0, 1, 2 | 1.2, 1.8, 1.5 | 11.6 | 1.5 ± 0.0 mm |
| | SuperMimic, HDMI's settings at γ 0.99, with them | 0, 1, 2 | 1.7, 1.4, 1.7 | 9.4 | 2.5 ± 0.1 mm |
| `can` | SuperTrack | 0, 1, 2 | 7.5, -, 8.4 | 12.0 | 3.1 ± 0.6 mm |
| | SuperMimic, defaults | 0, 1, 2 | 8.3, 2.7, 6.5 | 9.7 | 4.1 ± 0.2 mm |
| | SuperMimic, HDMI's settings at γ 0.99 | 0, 1, 2 | 3.1, 3.4, 2.0 | 9.7 | 4.5 ± 0.6 mm |
| | SuperTrack, with Muon, the policy average and the rate ramp | 0, 1, 2 | 2.0, 3.2, 2.0 | 11.6 | 2.1 ± 0.1 mm |
| | SuperMimic, HDMI's settings at γ 0.99, with them | 0, 1, 2 | 1.7, 1.4, 1.7 | 9.4 | 3.6 ± 0.3 mm |

"With them": HOI's optimizer options, `--pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95
--lr_decay_by 1400 --lr_decay_len 300`. On `apple` (seed 0; SuperMimic with HDMI's settings at γ 0.99) the training loop
without the systems options runs 3.7 (SuperTrack) and 2.7 iterations/s, with them and `--amp bf16` 14.0 and 11.0.

## NablaPO on NablaEngine

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO) has no hand task. [`nablapo/`](nablapo/) adds one, `dexhand`, as a task
family that its unmodified trainer at `e5ff5c1` (version 0.1.1) loads: this study's hand-object tracking task written again for
NablaEngine's forest engine (version 1.0.5, unmodified), whose analytic gradients of the step the trainer uses.
[Its page](../../docs/algorithms/nablapo.md#6-the-hand-tasks) sets the task beside `ndm_gym.evaluate_hand` term by term. The
policies are trained in NablaEngine and the rows are its evaluation; each run's last actor is also scored by
`ndm_gym.evaluate_hand` on MuJoCo Warp ([below](#the-same-actors-on-mujoco-warp)). The training times are of another simulator
and trainer, so these rows stand beside SuperTrack's and SuperMimic's and are not ranked with them.

| goal | configuration | result |
|---|---|---|
| time to the target, not engineered | the learner of NablaPO's interaction demo with named changes, one configuration per hand ([`nablapo/configs/`](nablapo/configs/)); seeds 0-2, one GH200 120GB | time to a success of 0.99 or more with the object within 10 mm over 256 perturbed starts, read at the first evaluation from which every later one stays at it (a run that never stays counts at its whole training time), mean of 3 seeds, `apple` / `oakink_a01002` / `can`: XHand 0.25 / 0.25 / 0.57 min; Allegro 0.27 / 0.48 / 13.80 min (`can`: 13.78 min, not reached, 3.61 min); Inspire† 0.57 / 0.47 / 5.26 min (`can` seed 2: 13.14 min). First time at the target: 0.22-1.40 min in all 27 runs |

With the task written for NablaEngine, NablaPO's unmodified trainer holds this page's target from 0.22-0.76 minutes of
training on in every seed of seven of the nine hand-task pairs. On `can` the Allegro hand reaches it first at 0.9 minutes
but holds it only from 3.61 and 13.78 minutes in two seeds and not to the end in the third, and the Inspire hand holds it from 1.23, 1.42
and 13.14 minutes. †The Inspire hand's rows are outside the motion check: its targets change more than the bound allows.

**Setup.** Three hands (XHand, Allegro, Inspire) on `apple`, `oakink_a01002` and `can`; training seeds 0, 1 and 2, every run
reported; 2,048 worlds for the windows, beside the trainer's collector of their starts (`replay_starts`: 4,096 environments,
its default); each run alone on one GH200 120GB (an H100-class GPU). A run stops after 0.4 hours on the trainer's clock or 3,000
updates, whichever comes first (set before the runs); the clock starts at the first update, with that update's compilation and
the evaluations inside the training outside it. The trainer evaluates every 25 updates with protocol
[`dexhand_nominal`](nablapo/configs/eval/dexhand_nominal.toml): 256 starts perturbed as training's, evaluation seed 0, the
deterministic actor over the whole clip, success as `evaluate_hand`'s (no termination and the object within 5 cm of its last
reference position). The target is this page's: a success of 0.99 or more with the object within 10 mm. The last evaluation is
the last checkpoint's. Peak GPU memory (JAX's allocator) is 2.7-3.2 GB. Every row is of a run that
[`nablapo/run.sh`](nablapo/run.sh) launched, with its launch record (the commit, the versions, the configuration's checksum, the
idle GPU, the command).

| | XHand | Allegro | Inspire |
|---|---|---|---|
| configuration | [`xhand_<task>.toml`](nablapo/configs/) | `allegro_<task>.toml`: the XHand's learner | `inspire_<task>.toml`: three changes |
| target-rate penalty (this study's [`settings.json`](settings.json)) | 4 | 4 | 12.5 |
| window action noise | 0.1 | 0.1 | 0.3 |
| evaluated actor | weight average | weight average | the trained one |
| window, worlds, learning rate | 32 steps, 2,048, 2e-4 | the same | the same |

The learner is that of NablaPO's interaction demo (`configs/demos/hoi_box.toml`) with the changes
[`xhand_apple.toml`](nablapo/configs/xhand_apple.toml)'s header names. [`nablapo/table.py`](nablapo/table.py) writes the table,
[`nablapo/curves.py`](nablapo/curves.py) the charts.

Columns: seconds per update (the median of the log's updates); the first evaluation at the target (update / minutes on the
trainer's clock); the first of three evaluations in a row at it; the first from which every later one is at it; the evaluations
after the first at the target with a success below 0.99; the last evaluation. **The time to the target is the fourth
column's**: the first evaluation from which every later one stays at the target. A run that never stays there counts at its
whole training time in the mean rows; the first time at the target is kept beside it.

| run | s per update | first at the target: update / min | 3 in a row at the target: update / min | at the target from then on: update / min | below the success target after the first | last evaluation: success (update) | object, mm | object at the last frame, mm | fingertips, mm | lift, cm |
|---|---|---|---|---|---|---|---|---|---|---|
| `xhand_apple_s0` | 0.552 | 50 / 0.26 | 50 / 0.26 | 50 / 0.26 | 0 of 107 | 100.0 % (2,707) | 3.3 | 0.6 | 5.2 | 26.2 |
| `xhand_apple_s1` | 0.497 | 50 / 0.26 | 50 / 0.26 | 50 / 0.26 | 0 of 118 | 100.0 % (3,000) | 3.3 | 0.5 | 5.2 | 26.2 |
| `xhand_apple_s2` | 0.581 | 50 / 0.22 | 50 / 0.22 | 50 / 0.22 | 0 of 102 | 100.0 % (2,579) | 3.2 | 0.8 | 5.4 | 26.3 |
| `xhand_can_s0` | 0.402 | 100 / 0.52 | 100 / 0.52 | 100 / 0.52 | 0 of 116 | 100.0 % (3,000) | 3.2 | 1.4 | 6.6 | 32.7 |
| `xhand_can_s1` | 0.402 | 100 / 0.52 | 100 / 0.52 | 100 / 0.52 | 0 of 116 | 100.0 % (3,000) | 3.3 | 1.0 | 6.7 | 32.7 |
| `xhand_can_s2` | 0.386 | 125 / 0.66 | 125 / 0.66 | 125 / 0.66 | 0 of 115 | 100.0 % (3,000) | 3.0 | 1.0 | 6.4 | 32.7 |
| `xhand_oakink_a01002_s0` | 0.422 | 50 / 0.25 | 50 / 0.25 | 50 / 0.25 | 0 of 118 | 100.0 % (3,000) | 2.6 | 1.8 | 5.9 | 24.3 |
| `xhand_oakink_a01002_s1` | 0.418 | 50 / 0.26 | 50 / 0.26 | 50 / 0.26 | 0 of 118 | 100.0 % (3,000) | 2.4 | 1.6 | 6.1 | 24.3 |
| `xhand_oakink_a01002_s2` | 0.420 | 50 / 0.24 | 50 / 0.24 | 50 / 0.24 | 0 of 118 | 100.0 % (3,000) | 2.5 | 1.7 | 6.2 | 24.3 |
| `allegro_apple_s0` | 0.786 | 50 / 0.30 | 50 / 0.30 | 50 / 0.30 | 0 of 75 | 100.0 % (1,914) | 3.3 | 0.9 | 6.7 | 26.3 |
| `allegro_apple_s1` | 0.737 | 50 / 0.26 | 50 / 0.26 | 50 / 0.26 | 0 of 80 | 100.0 % (2,047) | 3.4 | 1.2 | 6.8 | 26.3 |
| `allegro_apple_s2` | 0.751 | 50 / 0.25 | 50 / 0.25 | 50 / 0.25 | 0 of 79 | 100.0 % (2,010) | 3.4 | 1.6 | 6.6 | 26.3 |
| `allegro_can_s0` | 0.560 | 125 / 0.89 | 425 / 3.59 | 1,500 / 13.78 | 18 of 99 (lowest 98.0 %) | 99.6 % (2,600) | 2.9 | 2.9 | 8.1 | 32.5 |
| `allegro_can_s1` | 0.547 | 125 / 0.89 | 500 / 4.15 | not reached | 15 of 102 (lowest 98.0 %) | 98.8 % (2,656) | 5.1 | 5.2 | 8.8 | 32.2 |
| `allegro_can_s2` | 0.666 | 125 / 0.93 | 425 / 3.61 | 425 / 3.61 | 10 of 84 (lowest 97.7 %) | 100.0 % (2,222) | 2.8 | 0.8 | 7.2 | 32.7 |
| `allegro_oakink_a01002_s0` | 0.427 | 75 / 0.39 | 75 / 0.39 | 75 / 0.39 | 0 of 117 | 100.0 % (3,000) | 2.5 | 1.6 | 6.3 | 24.2 |
| `allegro_oakink_a01002_s1` | 0.425 | 125 / 0.67 | 125 / 0.67 | 125 / 0.67 | 0 of 115 | 100.0 % (3,000) | 2.7 | 1.8 | 6.8 | 24.3 |
| `allegro_oakink_a01002_s2` | 0.431 | 75 / 0.40 | 75 / 0.40 | 75 / 0.40 | 0 of 117 | 100.0 % (3,000) | 2.5 | 1.1 | 6.6 | 24.3 |
| † `inspire_apple_s0` | 0.983 | 75 / 0.48 | 75 / 0.48 | 75 / 0.48 | 0 of 61 | 100.0 % (1,581) | 3.0 | 2.6 | 10.6 | 26.2 |
| † `inspire_apple_s1` | 1.047 | 100 / 0.76 | 100 / 0.76 | 100 / 0.76 | 0 of 56 | 100.0 % (1,496) | 3.0 | 2.7 | 10.3 | 26.0 |
| † `inspire_apple_s2` | 0.793 | 75 / 0.47 | 75 / 0.47 | 75 / 0.47 | 0 of 66 | 100.0 % (1,708) | 3.3 | 1.9 | 11.5 | 26.3 |
| † `inspire_can_s0` | 0.522 | 175 / 0.96 | 250 / 1.42 | 250 / 1.42 | 0 of 106 | 100.0 % (2,821) | 4.0 | 6.2 | 12.8 | 32.7 |
| † `inspire_can_s1` | 0.799 | 225 / 1.23 | 225 / 1.23 | 225 / 1.23 | 0 of 75 | 100.0 % (2,076) | 3.3 | 2.1 | 10.4 | 32.5 |
| † `inspire_can_s2` | 0.418 | 250 / 1.40 | 325 / 1.87 | 2,000 / 13.14 | 0 of 110 | 100.0 % (3,000) | 4.5 | 4.3 | 12.7 | 32.7 |
| † `inspire_oakink_a01002_s0` | 0.943 | 50 / 0.47 | 50 / 0.47 | 50 / 0.47 | 0 of 66 | 100.0 % (1,697) | 3.2 | 2.1 | 9.8 | 24.4 |
| † `inspire_oakink_a01002_s1` | 0.878 | 50 / 0.47 | 50 / 0.47 | 50 / 0.47 | 0 of 67 | 100.0 % (1,723) | 3.0 | 2.3 | 9.8 | 24.4 |
| † `inspire_oakink_a01002_s2` | 0.756 | 50 / 0.48 | 50 / 0.48 | 50 / 0.48 | 0 of 77 | 100.0 % (1,952) | 3.0 | 2.3 | 8.7 | 24.3 |
| xhand_apple: mean ± sd of 3 | 0.543 ± 0.043 | 0.25 ± 0.02 | 0.25 ± 0.02 | 0.25 ± 0.02 | | 100.0 ± 0.0 % | 3.2 ± 0.0 | 0.6 ± 0.2 | 5.2 ± 0.1 | 26.2 ± 0.1 |
| xhand_can: mean ± sd of 3 | 0.397 ± 0.009 | 0.57 ± 0.08 | 0.57 ± 0.08 | 0.57 ± 0.08 | | 100.0 ± 0.0 % | 3.2 ± 0.2 | 1.1 ± 0.3 | 6.5 ± 0.2 | 32.7 ± 0.0 |
| xhand_oakink_a01002: mean ± sd of 3 | 0.420 ± 0.002 | 0.25 ± 0.01 | 0.25 ± 0.01 | 0.25 ± 0.01 | | 100.0 ± 0.0 % | 2.5 ± 0.1 | 1.7 ± 0.1 | 6.1 ± 0.2 | 24.3 ± 0.0 |
| allegro_apple: mean ± sd of 3 | 0.758 ± 0.025 | 0.27 ± 0.03 | 0.27 ± 0.03 | 0.27 ± 0.03 | | 100.0 ± 0.0 % | 3.4 ± 0.0 | 1.2 ± 0.4 | 6.7 ± 0.1 | 26.3 ± 0.0 |
| allegro_can: mean ± sd of 3 | 0.591 ± 0.065 | 0.90 ± 0.02 | 3.79 ± 0.32 | 13.80 ± 10.20 (1 of 3 not reached, at the whole training time) | | 99.5 ± 0.6 % | 3.6 ± 1.3 | 2.9 ± 2.2 | 8.0 ± 0.8 | 32.5 ± 0.2 |
| allegro_oakink_a01002: mean ± sd of 3 | 0.428 ± 0.003 | 0.48 ± 0.16 | 0.48 ± 0.16 | 0.48 ± 0.16 | | 100.0 ± 0.0 % | 2.6 ± 0.1 | 1.5 ± 0.4 | 6.5 ± 0.3 | 24.3 ± 0.0 |
| † inspire_apple: mean ± sd of 3 | 0.941 ± 0.132 | 0.57 ± 0.16 | 0.57 ± 0.16 | 0.57 ± 0.16 | | 100.0 ± 0.0 % | 3.1 ± 0.1 | 2.4 ± 0.4 | 10.8 ± 0.6 | 26.2 ± 0.1 |
| † inspire_can: mean ± sd of 3 | 0.580 ± 0.197 | 1.20 ± 0.22 | 1.51 ± 0.33 | 5.26 ± 6.82 | | 100.0 ± 0.0 % | 3.9 ± 0.6 | 4.2 ± 2.0 | 12.0 ± 1.4 | 32.6 ± 0.1 |
| † inspire_oakink_a01002: mean ± sd of 3 | 0.859 ± 0.095 | 0.47 ± 0.01 | 0.47 ± 0.01 | 0.47 ± 0.01 | | 100.0 ± 0.0 % | 3.1 ± 0.1 | 2.2 ± 0.1 | 9.4 ± 0.6 | 24.4 ± 0.1 |

The mean rows give minutes. † marks the Inspire hand's rows, which are outside the motion check (below). Every one of the
27 runs reaches the target, the first time within 0.22-1.40 minutes (50-250 updates), and 26 hold it from some evaluation
to the end. **These are times to the target, not engineered paths:** nothing here is tuned for the time, and the trainer's clock
leaves out the start-up (the engine library of a scene builds once, about 3 minutes) and the evaluations.

- *Allegro, `can`.* After the first evaluation at the target, 10-18 later ones read a success below 0.99 (as low as 97.7 %), and seed 1 ends
  at 98.8 % with the object at 5.1 mm: its last checkpoint is below the target, and the run counts at its whole training
  time (24.01 min) in the mean.
- *Inspire, `can`, seed 2.* One evaluation before the first at the target reads 43.4 % (update 125), and around minutes 11-13 the object error rises above 10 mm with the success at 0.99 or more, so
  "from then on" reads 13.14 min.
- *Seconds per update* rise over a run's first few hundred updates and differ between runs of one configuration by up to 1.91
  times (Inspire `can`: 0.418-0.799); each run had its GPU alone. Part of the rise is the engine's step: a 101-step rollout of 2,048 perturbed starts
  takes 0.09-0.11 s with an actor that leaves the object on the table and 0.15-0.23 s with the trained ones, which grasp and
  lift it (Inspire `apple` and `can`, the three seeds). The differences between seeds do not follow those rollout times and
  their cause was not isolated. The times to the target are minutes on the clock and include it.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/nablapo_curves_xhand.webp" alt="NablaPO on the XHand: evaluation return, success, object error and training reward against training minutes, nine runs" width="100%"/>
<img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/nablapo_curves_allegro.webp" alt="The same for the Allegro hand" width="100%"/>
<img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/nablapo_curves_inspire.webp" alt="The same for the Inspire hand" width="100%"/></p>

**Motion check.** [`tools/hand_motion_check.py`](../../tools/hand_motion_check.py) on each run's last checkpoint
([`nablapo/rollout.py`](nablapo/rollout.py) exports the rollout from the unperturbed start), as multiples of the kinematic
reference's; the bounds are 2 (share), 1.5 (jerk) and 2 (change).

| hand | runs | share, power-weighted (the mean of the joints' shares) | jerk | targets' change | within the bounds |
|---|---|---|---|---|---|
| XHand | 9 | 0.13-0.27 (0.16-0.39) | 0.20-0.31 | 1.42-1.72 | 9 of 9 |
| Allegro | 9 | 0.19-0.58 (0.22-1.57) | 0.28-0.34 | 1.41-1.58 | 9 of 9 |
| † Inspire | 9 | 0.16-0.75 (0.51-3.09) | 0.27-0.62 | 1.76-3.27 | 1 of 9 by the power-weighted share, none with the share read both ways |

† On the Inspire hand the targets' change is above the bound of 2 in eight of the nine runs (seeds 0 / 1 / 2: `apple` 3.27 /
2.41 / 2.34, `oakink_a01002` 2.35 / 2.46 / 1.76, `can` 2.42 / 2.43 / 2.23); the run at 1.76 has the mean of its joints'
shares at 2.31. The six tuning runs of the same configuration read 2.01-2.64.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/nablapo.webp" alt="The XHand and the Allegro hand tracking the apple, the spray bottle and the can with NablaPO" width="76%"/></p>
<p align="center"><i>NablaPO's policies on the XHand and the Allegro hand (half speed, the reference in blue), from the unperturbed start, a tile holding its last frame.</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retargets of HRDexDB, OakInk and DexYCB demonstrations, with their object meshes and SPIDER's models of the XHand and the Allegro hand, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

Per hand and clip the animation shows the run with the lowest object error from the unperturbed start among those within the
bounds: training seeds 2, 1, 2 (XHand; `apple`, `oakink_a01002`, `can`) and 1, 2, 0 (Allegro). Its tiles are of an earlier
launch of the same configurations and seeds, whose rows the table's runs reproduce (seconds per update within 0.03, the
first time at the target within 0.2 minutes). The Inspire hand has none: no run is within the bounds with the share read both ways. Rendered by `tools/render_hand.py` with the grid's options
([`docs/tasks/hand.md`](../../docs/tasks/hand.md)), tiled by [`scripts/hand_grid.py`](scripts/hand_grid.py).

### The same actors on MuJoCo Warp

[`nablapo/warp_eval.py`](nablapo/warp_eval.py) puts each run's last actor into `ndm_gym.evaluate_hand`, unmodified: this
library's observation, position targets, starts (256, evaluation seed 0), termination and success, on MuJoCo Warp. The
policies never saw this simulator; nothing is trained or adapted for it.

| run | update | success | object, mm | object at the last frame, mm | fingertips, mm | lift, cm |
|---|---|---|---|---|---|---|
| `xhand_apple_s0` | 2,707 | 100.0 % | 3.4 | 0.5 | 5.2 | 26.2 |
| `xhand_apple_s1` | 3,000 | 100.0 % | 3.4 | 0.4 | 5.2 | 26.2 |
| `xhand_apple_s2` | 2,579 | 100.0 % | 3.3 | 0.9 | 5.4 | 26.3 |
| `xhand_can_s0` | 3,000 | 100.0 % | 3.2 | 1.4 | 6.6 | 32.7 |
| `xhand_can_s1` | 3,000 | 100.0 % | 3.3 | 0.9 | 6.5 | 32.7 |
| `xhand_can_s2` | 3,000 | 100.0 % | 3.0 | 0.9 | 6.4 | 32.7 |
| `xhand_oakink_a01002_s0` | 3,000 | 100.0 % | 2.4 | 1.9 | 6.0 | 24.3 |
| `xhand_oakink_a01002_s1` | 3,000 | 100.0 % | 2.2 | 1.6 | 6.3 | 24.3 |
| `xhand_oakink_a01002_s2` | 3,000 | 100.0 % | 2.4 | 1.7 | 6.4 | 24.3 |
| `allegro_apple_s0` | 1,914 | 100.0 % | 3.4 | 0.8 | 6.6 | 26.3 |
| `allegro_apple_s1` | 2,047 | 100.0 % | 3.5 | 1.2 | 6.7 | 26.3 |
| `allegro_apple_s2` | 2,010 | 100.0 % | 3.5 | 1.6 | 6.6 | 26.3 |
| `allegro_can_s0` | 2,600 | 99.6 % | 3.2 | 2.8 | 8.2 | 32.6 |
| `allegro_can_s1` | 2,656 | 99.6 % | 3.7 | 2.6 | 8.7 | 32.5 |
| `allegro_can_s2` | 2,222 | 100.0 % | 2.7 | 0.7 | 7.2 | 32.7 |
| `allegro_oakink_a01002_s0` | 3,000 | 100.0 % | 2.5 | 1.2 | 6.4 | 24.3 |
| `allegro_oakink_a01002_s1` | 3,000 | 100.0 % | 2.8 | 1.6 | 7.2 | 24.3 |
| `allegro_oakink_a01002_s2` | 3,000 | 100.0 % | 2.5 | 1.3 | 6.7 | 24.3 |
| † `inspire_apple_s0` | 1,581 | 100.0 % | 3.3 | 2.4 | 10.7 | 26.2 |
| † `inspire_apple_s1` | 1,496 | 100.0 % | 4.3 | 8.6 | 13.5 | 26.9 |
| † `inspire_apple_s2` | 1,708 | 100.0 % | 3.7 | 4.6 | 12.3 | 26.4 |
| † `inspire_can_s0` | 2,821 | 100.0 % | 4.4 | 4.6 | 13.5 | 32.6 |
| † `inspire_can_s1` | 2,076 | 100.0 % | 3.5 | 2.0 | 10.5 | 32.5 |
| † `inspire_can_s2` | 3,000 | 100.0 % | 4.8 | 3.9 | 13.2 | 32.5 |
| † `inspire_oakink_a01002_s0` | 1,697 | 100.0 % | 2.7 | 1.5 | 9.5 | 24.2 |
| † `inspire_oakink_a01002_s1` | 1,723 | 100.0 % | 3.0 | 1.7 | 9.3 | 24.4 |
| † `inspire_oakink_a01002_s2` | 1,952 | 100.0 % | 3.0 | 2.3 | 8.9 | 24.3 |

All 27 actors transfer: the success is 100.0 % in 25 runs and 99.6 % in the Allegro hand's `can` seeds 0 and 1 (one start
of 256 terminated), with the object within 2.2-4.8 mm. This is `evaluate_hand`'s own row for these policies, the same
criterion as SuperTrack's and SuperMimic's rows; the minutes above remain those of NablaPO's trainer on NablaEngine.

**How the configuration was chosen.** Tuning runs used training seeds 11 and 12 and protocol
[`dexhand_tuning`](nablapo/configs/eval/dexhand_tuning.toml) (other starts than the reported rows'); apart from the Inspire hand's penalty (the last item), the reported seeds were
not used to choose anything.

- From the demo's learner, on XHand `oakink_a01002`: every episode from the clip's first frame (with starts among the frames
  before the object leaves its rest pose the success fell to 0.62-0.91 around updates 850-1,425) and the target-rate penalty
  (without it, to 0.73 around updates 1,625-1,850); no learning-rate boost over the first 500 updates (with it the success
  fell below 0.99 again around updates 400-1,150 on XHand `oakink_a01002` and Allegro `can`).
- The Allegro hand takes the XHand's configuration unchanged.
- The Inspire hand, with the XHand's configuration at this study's penalty for the hand (12.5): the evaluated success dropped
  for stretches of training; window action noise 0.3 and the trained actor in place of its weight average removed that
  (seed 11: 0 of 72, 0 of 107 and 0 of 65 evaluations below 0.99 among those after the first at the target on `apple`, `can` and
  `oakink_a01002`; seed 12: 0 of 54, 0 of 103 and 0 of 54).
- The Inspire hand's penalty. At weight 4 (the XHand's), nine runs with seeds 0-2 reached the target with the fingertips at
  6.4-11.3 mm and their targets' change read 3.03-3.43 times the reference's; the table's runs are at 12.5, the weight of the
  hand's rows in `settings.json`. At 25 (seed 11) the change read 1.91, 2.46 and 2.01 with the fingertips at
  15.6, 15.6 and 13.0 mm; 12.5 was kept. This choice was made after those nine runs on the reported seeds; they are:

| Inspire at weight 4 | s per update | first at the target: update / min | 3 in a row at the target: update / min | at the target from then on: update / min | below the success target after the first | last evaluation: success (update) | object, mm | object at the last frame, mm | fingertips, mm | lift, cm |
|---|---|---|---|---|---|---|---|---|---|---|
| `inspire_apple_s0` | 0.763 | 100 / 0.70 | 100 / 0.70 | 100 / 0.70 | 0 of 71 | 100.0 % (1,855) | 3.2 | 2.7 | 8.0 | 26.0 |
| `inspire_apple_s1` | 0.815 | 100 / 0.75 | 100 / 0.75 | 100 / 0.75 | 0 of 70 | 100.0 % (1,826) | 3.2 | 2.1 | 7.3 | 26.0 |
| `inspire_apple_s2` | 0.760 | 100 / 0.74 | 100 / 0.74 | 100 / 0.74 | 0 of 75 | 100.0 % (1,972) | 3.1 | 1.2 | 7.8 | 26.2 |
| `inspire_can_s0` | 0.566 | 175 / 0.97 | 175 / 0.97 | 1,700 / 14.43 | 1 of 97 (lowest 98.4 %) | 100.0 % (2,595) | 4.8 | 4.7 | 11.3 | 32.6 |
| `inspire_can_s1` | 0.499 | 200 / 1.11 | 200 / 1.11 | 200 / 1.11 | 0 of 108 | 100.0 % (2,898) | 3.5 | 2.2 | 8.5 | 32.6 |
| `inspire_can_s2` | 0.461 | 225 / 1.26 | 225 / 1.26 | 225 / 1.26 | 0 of 111 | 100.0 % (3,000) | 4.0 | 3.3 | 10.1 | 32.6 |
| `inspire_oakink_a01002_s0` | 0.742 | 50 / 0.48 | 50 / 0.48 | 50 / 0.48 | 0 of 79 | 100.0 % (2,020) | 2.5 | 2.6 | 6.4 | 24.2 |
| `inspire_oakink_a01002_s1` | 0.734 | 50 / 0.47 | 50 / 0.47 | 50 / 0.47 | 0 of 79 | 100.0 % (2,011) | 3.0 | 2.9 | 7.3 | 24.3 |
| `inspire_oakink_a01002_s2` | 0.708 | 50 / 0.50 | 50 / 0.50 | 50 / 0.50 | 0 of 83 | 100.0 % (2,101) | 2.6 | 2.1 | 7.1 | 24.3 |

These nine are outside the motion check too (targets' change 3.03-3.43 times the reference's) and were launched before
`run.sh` existed, from the same task code.

## How the configurations were chosen

Both algorithms started from the settings selected on HDMI's tasks and were then tuned by the same rule.

- With HDMI's settings as they are (SuperTrack `--lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_vel_terms --st_obj_w 2`,
  SuperMimic `--lr 4e-4 --action_noise 0.3 --gamma 0.995 --bptt_decay 0.95`; training seed 0, 20,000 iterations),
  SuperTrack read 19.5 and 25.8 mm on the object at a success of 100 and 96.5 % on `can` and `oakink_a01002`, and
  SuperMimic 3.4 and 246.2 mm at 100 and 0 % (on `apple`, not run for SuperTrack, 3.4 mm at 100 %).
- SuperTrack's terms were weighted to 1 at its first policy update. On clips whose reference pose alone does not lift
  the object, the object's first error is large and the finger joints' is small, so the object weighed little and the
  fingers much. `--st_task_weights` takes the task's reward weight over its kernel's width for each term instead.
- Nine arms of each algorithm (6,000 iterations, seed 0) on `oakink_a01002` and `can`, and one more of SuperTrack at
  64 imagined steps, chose one arm of each algorithm by the same rule (a success of 0.99 on both clips, then the lower
  object error). A second arm of each followed (SuperTrack with the object's terms at half weight; SuperMimic's
  defaults), and all four trained with three seeds for the table above.
- Means over the three clips, object / fingertips: SuperTrack 2.1 / 5.7 mm, with the object's terms at half weight
  2.9 / 4.7 mm; SuperMimic with HDMI's settings at γ 0.99 3.4 / 6.6 mm, with its defaults 3.2 / 6.7 mm.

## Acknowledgment

The task, its simulator, SuperMimic on it and the evaluation were contributed by Dechen Gao
([pull request 2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2)), the Allegro and the Inspire hand and the reading of a
hand from its scene by the same author ([pull request 6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6)). The same author
contributed two hands in one state and five more tasks ([pull request 15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15)),
their results ([pull request 18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18)) and the task for NablaPO on NablaEngine
([pull request 23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)).
