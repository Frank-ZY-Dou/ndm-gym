# Hand-object tracking

Contributed by [Dechen Gao](https://github.com/gaodechen) ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
[#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
[#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18), [#23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)): the task
with SuperMimic on it, three hands (the XHand, the Allegro hand and the Inspire hand) and eight tasks, one of them with
two hands at once, the five more tasks' results, and the task for NablaPO on NablaEngine.

A dexterous hand tracks a human hand-object demonstration: a right hand on a position-controlled floating palm (the XHand, the Allegro hand or the Inspire hand) reaches an object, grasps it and lifts it, or a right and a left hand handle one object together, on MuJoCo-Warp directly (no Isaac Lab;
`ndm_gym/sim/rigid/hand_sim.py`). The clips and scenes are [SPIDER](https://github.com/facebookresearch/spider)'s
demonstrations retargeted to robot hands, in three task lists of `benchmarks/xhand_tracking/`, each pinned to a revision:

| task list | source | tasks | hands |
|---|---|---|---|
| `tasks.json` | `retarget/retarget_full`: HRDexDB, OakInk and DexYCB | apple, spray bottle, can, mustard bottle, mug | right |
| `tool_tasks.json` | `retarget/retarget_example`: OakInk2 | stir beaker, pour tube (OakInk2's `hold` of a tube; one hand, one object) | right |
| `two_hand_tasks.json` | `retarget/retarget_example`: GigaHands | making tea | right and left |

The reference is SPIDER's **kinematic** retarget of the demonstration (inverse kinematics of the human hand's motion, `trajectory_kinematic.npz`), resampled to 50 Hz, with the last pose held for 0.5 s. No physics shaped it: the fingers may float off or cut into the object, as a retargeted humanoid motion's feet do with the floor. The policy has to find
the contacts that make the object follow.

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
python tools/download_hand_clips.py                  # the benchmark's clips into data/spider
benchmarks/xhand_tracking/run.sh apple 0             # train, evaluate and render one task and seed (SuperMimic's defaults)

# or step by step: SuperTrack, then SuperMimic
CLIP=data/spider/processed/hrdexdb_24f/xhand/right/apple-0/0
python -m ndm_gym.train_hand --clip $CLIP --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights --log_dir logs/apple_st
python -m ndm_gym.train_hand --clip $CLIP --log_dir logs/apple_sm
python -m ndm_gym.evaluate_hand --ckpt logs/apple_st/last.pt --out logs/apple_st/evaluation
python tools/render_hand.py --clip $CLIP --rollout logs/apple_st/evaluation/rollout.npz --out apple_st.mp4
```

## Hands

A hand is read from its scene (`ndm_gym/robots/hands.py`), so a clip's path chooses it: its joints are the actuated ones
in the actuators' order (the palm's three slides and three hinges, then the fingers' hinges), its keypoints the palm's
site and the fingertip sites it has. A scene with a right and a left hand has both, in the order of their actuators (in
SPIDER's scenes the right's first): one state, one policy and one world model for the two, the observation in each
palm's frame and the termination on either palm. The task, the world model, the policy and the replay take their sizes
from it.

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
over `--horizon` steps (`ndm_gym/algos/hand_algos.py`). Training takes `ndm_gym.train`'s arguments with its own
defaults (`ndm_gym.train_hand.HAND_DEFAULTS`); those it does not implement are refused.

[SuperTrack](../algorithms/supertrack.md) (`--algo supertrack`): the world model predicts the accelerations of the
joints and of the object, integrated over a control step. The policy minimizes the L1 errors of what the task tracks
over the imagined window (the keypoints, the palm's rotation, the finger joints, the object's position and rotation;
the fingertips about the palm with the calibrated weights), plus a failure penalty on the task's soft termination
(`--st_fail_w`) and a regularizer on the actions; no reward, no critic.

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

A policy's action is an offset about the next reference pose. Nothing in SuperTrack's loss, and only a weak term in
SuperMimic's reward (`w_action_rate`, 0.05 times the actions' mean squared change), ties one step's offset to the next, so
the fingers' position targets can jump back and forth at every control step.

`--target_rate_w w` (both algorithms; 0, the default, is off) adds a cost per step (`HandTask.smooth_cost`): `w` times the
mean over the joints of the change of the policy's part of the position targets since the previous step, each joint's over
its tracking kernel's width (`keypoint_std` for the palm's translation, `palm_ori_std` for its rotation, `finger_std` for
the fingers), squared. A jump costs; following the reference does not. SuperMimic's reward subtracts it. SuperTrack's loss
adds it, summed over the imagined window, or with `--st_cost_mean` (with `--st_task_weights`) as its mean over the window,
the scale of the task-weighted tracking terms, so that it weighs against them as in the reward. The README's
rows use `--target_rate_w 4` on the XHand and the Allegro hand and 12.5 on the Inspire hand, SuperTrack's with
`--st_cost_mean` (results: [the XHand](../../benchmarks/xhand_tracking/results.md#the-xhand-with-the-target-rate-penalty),
[the other two hands](../../benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)).

`tools/hand_motion_check.py` measures an evaluation's unperturbed rollout against its clip's references, on the finger
joints: the acceleration and jerk of their positions, the share of their velocity's spectral power above 5 Hz, the
change of their position targets per step (from the start pose on), limit hits, and the slips of the fingertips and of
the object. It reads what `ndm_gym.evaluate_hand --save_targets` writes; several evaluations under one label give their
mean:

```bash
python -m ndm_gym.evaluate_hand --ckpt logs/apple_st/last.pt --out logs/apple_st/evaluation --save_targets
python tools/hand_motion_check.py st=logs/apple_st/evaluation --json motion.jsonl
```

The share is read two ways: the mean over the finger joints of each joint's own share, and power-weighted
(`hf_share_power`), the joints' power above 5 Hz over their total power, so that a joint that barely moves weighs as little
as it moves (a joint held at a limit, whose little motion is mostly above 5 Hz, weighs much in the mean of the joints'
shares). The README's motion check: over a configuration's runs, the share above 5 Hz, the jerk and the targets' change per
step at most 2, 1.5 and 2 times its clips' kinematic references', with the mean of the joints' shares on the XHand and the
power-weighted share on the Allegro hand and the Inspire hand (on these two both are reported). A shown run
passes it on its own rollout, on the Allegro hand and the Inspire hand by both shares.

## Noise-free worlds

A step's collection adds exploration noise to the policy's action (`--action_noise`), so the replay and the starts of
the imagined rollouts hold the states the noisy policy reached; the evaluation runs the policy without it. With
`--noise_free_frac f` (both algorithms; 0, the default, is off) the first `round(f N)` worlds collect without the noise,
so that the policy's own states are among them. The other worlds' draws are the default step's. The Inspire hand's rows
in the README use `--noise_free_frac 0.25`.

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
they are fast](../../README.md#hand-object-tracking)); a configuration's first run compiles for about 3 minutes. The
three-GPU times add `--layout AWL`. `--phase_times` writes each iteration's phases (collection, world-model updates,
policy update, critic update, log rows, checkpoints, the host's rest), the device synchronized at every boundary, to
`phase_times.csv`. `--amp bf16` (the MLPs' products in bf16) combines with all of them. `HAND_PROFILE=1` prints, with
every log row, the time of the collection step, the world-model updates and the policy update, the device synchronized
around each.

## Evaluation and videos

`ndm_gym.evaluate_hand` rolls the policy out from the first frame to the last without resets: once from the unperturbed
start (saved for rendering), and from `--num_envs` perturbed starts, each also with the reference pose as the position
targets in the policy's place, from the same start, for comparison. A rollout succeeds if it never terminates and the
object ends within 5 cm of its last reference position. `--save_targets` also saves the unperturbed rollouts' position
targets and the policy's actions at every control step, for `tools/hand_motion_check.py`; the evaluation is the same.

`tools/render_hand.py` renders a saved rollout in the look of `tools/render.py`, at 1920x1080, 60 fps and half speed:
the simulated hand and object solid, the kinematic reference a translucent ghost, a camera that follows them, the NDM
Gym mark (`--no_mark`: none). `--source reference_targets` renders the rollout with the reference pose as the targets,
`--source reference` the reference alone; `tools/side_by_side.py` joins two renders. `--look noir` renders on a dark
stage, `--brightness` scales its sky, floor and lights, and `--ghost_overlay` draws the reference over the frame as a
blue silhouette. The README's animations use `--look noir --brightness 1.6 --orbit 30 --zoom 0.72 --follow_z --elevation
-12 --ghost_overlay` (the Allegro hand's `--zoom 0.9`); `benchmarks/xhand_tracking/scripts/hand_grid.py` tiles the
renders (three hands, two algorithms, three clips; `--none inspire_supertrack_can inspire_supermimic_can
xhand_supertrack_apple` for the cells that have none) into the README's grid as one synchronized loop (the more tasks' renders into their grids: its docstring,
`--none` for the runs not shown), and the single animations are `docs/media/hand/<hand>_<algorithm>_<clip>.webp` (the Inspire hand's can and SuperTrack's XHand apple
have none). On the dark stage a hand darker than mid grey (the Allegro's, the Inspire's) is lifted to graphite.

The README's animations one by one (per hand, algorithm and clip one policy, a run with smooth targets that passes the motion
check on its own rollout; which runs, why, and why two cells have none:
[results](../../benchmarks/xhand_tracking/results.md#the-readmes-animations)):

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

| | stir beaker | pour tube |
|---|---|---|
| XHand, SuperTrack | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_stir_beaker.webp" alt="XHand, SuperTrack, stir beaker, seed 2" width="320"/><br>seed 2, outside the motion check's bounds (target change 3.9x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supertrack_pour_tube.webp" alt="XHand, SuperTrack, pour tube, seed 2" width="320"/> |
| XHand, SuperMimic | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_stir_beaker.webp" alt="XHand, SuperMimic, stir beaker, seed 0" width="320"/><br>seed 0, outside the motion check's bounds (target change 2.9x) | <img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hand/xhand_supermimic_pour_tube.webp" alt="XHand, SuperMimic, pour tube, seed 0" width="320"/> |

Tasks and results: [`benchmarks/xhand_tracking`](../../benchmarks/xhand_tracking/results.md).
