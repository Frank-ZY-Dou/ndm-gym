# Bimanual demonstration tracking

Contributed by [Jingdong Zhang](https://github.com/Evergreen0929) ([#16](https://github.com/Frank-ZY-Dou/ndm-gym/pull/16)).

ALOHA's two ViperX 300 S arms (Zhao et al., RSS 2023) track a demonstration of
[ACT](https://github.com/tonyzhaozh/act)'s two simulated tasks on MuJoCo-Warp, in ACT's scenes: the arms' joints, the
grippers and the objects. The demonstrations are generated with ACT's scripted policies, with the simulator's whole
state kept.

Transfer Cube: the right arm picks a cube up and hands it to the left arm in the air. Insertion: each arm picks up one
part, and the peg goes into the socket in the air until it touches the pin inside.

**On Transfer Cube every rollout of both algorithms succeeds, and SuperTrack reaches the target sooner. On Insertion 8 of SuperTrack's
ten runs succeed and none of SuperMimic's ten.**

| goal | configuration | Transfer Cube | Insertion |
|---|---|---:|---:|
| most accurate: object error, mm | `aloha-supertrack` | 1.16 | 1.30 |
| time to the target, not engineered: min | `aloha-supertrack` | 1.0, every run | 19.7 ± 4.1, 8 of 10 runs |

`--config` of `train_robomimic` takes the name; add `--target_rate_w 400 --iterations 24000`, `--task` and `--demo`. A100 40GB SXM4;
Transfer Cube with seeds 0-2, Insertion with seeds 3-12.

The target is a success rate of at least 0.99 with the tracked objects within 10 mm, counted from the last checkpoint that misses
it (so it holds at every later checkpoint up to the stop).

## Results

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **Transfer Cube** | | |
| success per seed, %&nbsp;↑ | 100 / 100 / 100 | 100 / 100 / 100 |
| object error, mm&nbsp;↓ | 1.16 ± 0.14 | 1.83 ± 0.70 |
| arm joint error, rad&nbsp;↓ | **0.022 ± 0.001** | 0.057 ± 0.002 |
| episodes ended, %&nbsp;↓ | 0 | 0 |
| minutes to the target&nbsp;↓ | **1.0 ± 0.2** | 11.2 ± 2.2 |
| motion check | passes | does not pass |
| motion check in tuning, one run | passes | passes |
| **Insertion** | | |
| runs that succeed&nbsp;↑ | 8 of 10 | 0 of 10 |
| success, %&nbsp;↑ | 100 in 8 of 10 runs, 0 in 2 | 0 in all ten |
| ACT's reward of 3 or more, %&nbsp;↑ | 100 in 8 of 10 runs, 0 in 2 | 100 in 8 of 10 runs, 0 in 2 |
| object error, mm&nbsp;↓ | **1.30 ± 0.06** | 5.85 ± 1.38 |
| arm joint error, rad&nbsp;↓ | **0.016 ± 0.001** | 0.093 ± 0.015 |
| episodes ended, %&nbsp;↓ | 0 | 0 |
| minutes to the target&nbsp;↓ | 19.7 ± 4.1, 8 of 10 runs | not reached |
| motion check | passes | passes |
| motion check in tuning, one run | does not pass | does not pass |

Transfer Cube: seeds 0, 1 and 2. Insertion: seeds 3 to 12. **Bold**: the better value, where the two ranges (mean ± standard deviation) do
not overlap.

- **Success** is ACT's reward of 4, read off the simulator's contacts. On Insertion a reward of 3 means that the peg touches the socket,
  4 that it touches the pin. On Transfer Cube the reward of 3 or more is 100 / 100 / 100 % for both as well.
- **A run succeeds** on Insertion if at least half of its 256 perturbed rollouts succeed at the checkpoint where it stops. In each of
  these twenty runs every rollout succeeds or none does. The two counts, 8 of 10 and 0 of 10, differ with p = 0.0007 (Fisher's exact test,
  two-sided).
- **The target** is reached by every run on Transfer Cube, on Insertion by 8 of SuperTrack's ten runs and none of SuperMimic's ten.
- **Open loop**, without a policy, the demonstration's recorded targets succeed in 100 % of the rollouts on both tasks, the reference's
  joint positions in 0 %.
- **Training to the stop** in minutes, SuperTrack / SuperMimic: 20.3 / 23.0 on Transfer Cube, 23.9 / 27.7 on Insertion, each run alone on
  an A100 40GB SXM4. Every run settled: 3 of 3 for each algorithm on Transfer Cube, 10 of 10 on Insertion.

Times past 12,000 iterations are extrapolated, as the iterations times the pace up to there, because from there on the checkpoints'
evaluations share the GPU. On Insertion these are ten of the twenty stops and two of the eight times to the target
([which](../../benchmarks/aloha_bimanual_tracking/results.md#time-to-the-target)).

### Insertion's first three seeds

Insertion's result covers its ten seeds, 3 to 12. Its first three seeds, 0 to 2, stand beside them and are not added to them
([every seed](../../benchmarks/aloha_bimanual_tracking/results.md#results)).

| | SuperTrack | SuperMimic |
|---|---:|---:|
| success per seed, %&nbsp;↑ | 100 / 0.4 / 100 | 0 / 0 / 0 |
| ACT's reward of 3 or more per seed, %&nbsp;↑ | 100 / 0.4 / 100 | 100 / 100 / 100 |
| object error, mm&nbsp;↓ | **1.34 ± 0.09** | 4.69 ± 0.33 |
| arm joint error, rad&nbsp;↓ | **0.016 ± 0.000** | 0.099 ± 0.008 |
| episodes ended, %&nbsp;↓ | 0 | 0 |
| minutes to the target&nbsp;↓ | 24.0 and 21.6, 2 of 3 runs | not reached |
| minutes to the stop | 24.1 | 27.2 |
| runs settled | 3 of 3 | 3 of 3 |
| motion check | passes | does not pass |

Four of the six stops and one of the two times to the target are extrapolated in the same way
([which](../../benchmarks/aloha_bimanual_tracking/results.md#time-to-the-target)).

### Insertion's last contact

Success on Insertion requires contact between the peg and the pin. Where the peg stops without that contact, in each run's
one unperturbed rollout:

- SuperTrack, seeds 5 and 12: the peg is in the socket and comes within 0.8 and 1.1 mm of the pin.
- SuperMimic, the ten seeds: in eight runs, the peg touches the socket's rim, 16 to 21 mm from the pin. In one, it is in
  the socket, 8.4 mm from the pin. In one, it is beside the opening.
- The first three seeds: SuperTrack's seed 1 ends with the peg in the socket, about 0.4 mm short of where seeds 0 and 2
  touch the pin. SuperMimic's seeds end 11 to 19 mm short of the pin, with the peg against the socket's walls.

Neither algorithm's objective has a term for contacts. SuperTrack's loss and SuperMimic's reward follow the poses.

## Clip

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/aloha/transfer_cube_st.webp" alt="ALOHA's two arms hand a cube over in the air with a SuperTrack policy, the demonstration laid over them in translucent blue" width="640"/></p>
<p align="center"><i>Transfer Cube with SuperTrack (seed 1), from the unperturbed start.<br>The demonstration's arms and cube are the translucent blue ghost.</i></p>
<p align="center"><sub>Render of a policy tracking a demonstration of ACT's scripted policy in ACT's scene (MIT); see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>.</sub></p>

## Smooth targets

A policy's action is an offset about the demonstration's joint position at the next frame. Nothing in SuperTrack's loss,
and only a small term in SuperMimic's reward (`w_action_rate`, 0.05 times the actions' mean squared change), ties one
step's offset to the next, so the servos' targets can jump back and forth at every 20 ms step.

The servos pass part of that on to the arms as jerk and tremor.

Without the manipulation task's smoothness term the arms' jerk was 6.34 to 562 times the demonstration's and their share
of velocity power above 5 Hz 6.99 to 405 times (seed 0, both algorithms on both tasks).

The term (`--target_rate_w 400`, the same for both algorithms) charges each step's change of the policy's targets,
squared: a jump costs, following the demonstration does not.

With it the jerk is 1.16 to 2.02 times the demonstration's, the share 1.10 to 2.51 times and the targets' change per
step 0.98 to 1.13 times (all from 0.5 s on; with the term each the mean over a row's seeds; [each
row](../../benchmarks/aloha_bimanual_tracking/results.md#smooth-motion)).

`--target_rate_w w` is the [manipulation task's term](robomimic.md#smooth-targets), the same for both algorithms: per
step `w` times the mean over the actuators of the change of the policy's part of the targets since the previous step,
each actuator's over its tracking kernel's width (an arm joint 0.4 rad, a finger 0.04 m), squared. The benchmark's runs
use 400.

A target moving at one speed changes 2.5 times less per step at 50 Hz than at the manipulation task's 20 Hz, so 400 = 64
x 2.5² charges it what that task's weight of 64 does there. The configurations leave the term off (0, the default).

`benchmarks/robomimic_manipulation_tracking/motion.py` measures an evaluation's unperturbed rollout against its
demonstration's same frames, over the whole rollout: the arms' jerk, the share of their velocity's spectral power above
5 Hz, the change of their position targets per step (with `evaluate_robomimic --save_targets`), limit hits, and a held
object's slip.

The [benchmark's check](../../benchmarks/aloha_bimanual_tracking/results.md#smooth-motion) counts the first 0.5 s apart,
where the demonstration itself starts with a jump.

```bash
python -m ndm_gym.evaluate_robomimic --ckpt logs/cube_st/ckpt_<stop>.pt --out logs/cube_st/eval --save_targets
python benchmarks/robomimic_manipulation_tracking/motion.py st=logs/cube_st/eval/rollout_0.npz --data_dir data/aloha \
  --json motion.jsonl
```

## The motion check

The [manipulation task](robomimic.md)'s check, one for both algorithms (among its limits: the
arms' jerk at most 1.5 times, their share above 5 Hz and the targets' change at most 2 times the demonstration's), on
the rollouts from the unperturbed start. The first 0.5 s, where the demonstration itself starts with a jump, has [its
own bounds](../../benchmarks/aloha_bimanual_tracking/results.md#smooth-motion).

The motion check passes for SuperTrack on both tasks and for SuperMimic on Insertion (seeds 3-12), but not on Transfer
Cube. On Insertion's first three seeds (0-2), it passes for SuperTrack and not for SuperMimic. In tuning, on another
demonstration of each task, it passed for both algorithms on Transfer Cube and for neither on Insertion.

A clip is shown only for a task whose motion passed in tuning, and only for a rollout that passes on its own and
succeeds: on Transfer Cube three of SuperTrack's three rollouts do and none of SuperMimic's three. Insertion's motion
did not pass in tuning for either algorithm, so it has no clip.

## The runs

- **Runs:** Transfer Cube's demonstration 0 and Insertion's demonstration 4 (per task the first whose recorded targets,
  replayed open loop, reach ACT's reward of 4 on MuJoCo-Warp), 2,048 worlds, the solver at 20 iterations; 12,000
  iterations with the learning rate's cosine over them, then on at the learning rate it ends on until the run has
  settled.

    The checkpoint a run stops at plays 256 rollouts of the whole demonstration from perturbed starts. A rollout
    succeeds if it never terminates and reaches ACT's reward of 4, read off the simulator's contacts (the cube touches
    the left gripper's finger and not the table; the peg touches the pin).

    The rollouts track one demonstration: the number is not ACT's success rate of an imitation policy
    ([results](../../benchmarks/aloha_bimanual_tracking/results.md)).

- **Configurations:** the manipulation task's algorithm options as they were before that task's own tuning, with
  episodes of up to 500 control steps; SuperTrack's learning rate is 4e-4 and SuperMimic's 2e-4, its default, which no
  tuning round varied for either.

    Three rounds of the same size for both algorithms, on other demonstrations than the reported ones, left the
    algorithm options as they are. The smoothness term's weight is one of three (400, 1,600 and 6,400), chosen for each
    algorithm by the same rule: both take 400, the smallest, and none below it was tried
    ([how](../../benchmarks/aloha_bimanual_tracking/results.md#the-smoothness-weight)).

- **Stopping:** a run has settled at a checkpoint if it and the four before it (one every 200 iterations) agree: their
  successes within 0.05 and their objects' errors within 1 mm or a quarter of their mean, whichever is larger. A run stops at
  the first such checkpoint from 12,000 iterations on, at 24,000 at the latest.
- **Runs without the smoothness term**, on an A100 80GB SXM4, are
  [on the results page](../../benchmarks/aloha_bimanual_tracking/results.md#runs-without-the-smoothness-term).
- **The world model as the simulator:** one network evaluation stands in for the 10 physics steps of the control step it
  predicts, each with its collision detection and constraint solve.

    At 4,096 worlds on one A100 40GB SXM4 the bf16 copies run 18.99 M (SuperTrack's acceleration model) and 19.06 M
    (SuperMimic's increment model) world-steps per second on Transfer Cube, 126 and 135 times MuJoCo-Warp's control
    step; Insertion 125x / 139x; not engineered ([every
    count](../../benchmarks/aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator)).

    RWM's world model, timed with its authors' code, random weights and the sizes of the task, steps the Transfer Cube
    29.0 times faster than MuJoCo Warp, 26.9 times with the cube's place moved too
    ([details](../speed.md#rwm-on-two-g1s-hdmis-scenes-and-the-transfer-cube)).

## Commands

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
# the demonstrations: ACT's scenes and its scripted policies, in an environment of its own with MuJoCo 2.3.7
python -m venv /tmp/act-mujoco && /tmp/act-mujoco/bin/pip install mujoco==2.3.7 numpy
/tmp/act-mujoco/bin/python tools/make_aloha_demos.py   # into data/aloha: 10 demonstrations per task, pinned

# one demonstration with smooth targets: train (SuperTrack, then SuperMimic), find the checkpoint the run stops at, evaluate
# it from perturbed starts beside the open-loop targets, render
python -m ndm_gym.train_robomimic --config aloha-supertrack --task aloha_transfer_cube --demo 0 --target_rate_w 400 \
  --iterations 24000 --log_dir logs/cube_st
python -m ndm_gym.train_robomimic --config aloha-supermimic --task aloha_transfer_cube --demo 0 --target_rate_w 400 \
  --iterations 24000 --log_dir logs/cube_sm
python benchmarks/aloha_bimanual_tracking/time_to.py logs/cube_st     # its stop_iteration in logs/cube_st/time_to.json
python -m ndm_gym.evaluate_robomimic --ckpt logs/cube_st/ckpt_<stop>.pt --out logs/cube_st/eval
MUJOCO_GL=egl python tools/render_robomimic.py --rollout logs/cube_st/eval/rollout_0.npz --out transfer_cube.webp

# the benchmark's runs (both algorithms; each trained to the cap, its stop found afterwards): both tasks with seeds 0-2,
# then Insertion with seeds 3-12
CAP=24000 OPTS="--target_rate_w 400" benchmarks/aloha_bimanual_tracking/run_formal.sh
CAP=24000 OPTS="--target_rate_w 400" TASKS=insertion SEEDS="3 4 5 6 7 8 9 10 11 12" \
  benchmarks/aloha_bimanual_tracking/run_formal.sh
```

## Setup

ALOHA's two arms (Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware", RSS 2023) track a
demonstration of ACT's two simulated tasks in physics: the arms' joints, the grippers and the objects, from the
demonstration's simulator states.

The scenes are ACT's and run on MuJoCo-Warp directly (no Isaac Lab), on the path of [manipulation demonstration
tracking](robomimic.md): its simulator, task, algorithms, training and evaluation scripts. One policy tracks one
demonstration, or several.

The scenes and meshes are [ACT](https://github.com/tonyzhaozh/act)'s (MIT), downloaded at a pinned commit and checked
against SHA-256 sums. The arms' meshes in them, but for the fingers', are Trossen Robotics'
([interbotix_ros_manipulators](https://github.com/Interbotix/interbotix_ros_manipulators), BSD-3-Clause).

The demonstrations are generated on the user's machine with ACT's scripted policies, as ACT records an episode, with the
simulator's whole state kept: ACT's own recordings (and their copies on the Hugging Face Hub) hold the arms' joints, the
actions and a camera image, not the objects' poses. Neither is redistributed here.

## Demonstrations

`tools/make_aloha_demos.py` follows ACT's `record_sim_episodes.py`.

In ACT's end-effector scene (each gripper welded to a mocap body) the scripted policy's waypoints are followed for 400
control steps of 20 ms; the arms' joint positions and the grippers' commands of every step are then replayed as the
position actuators' targets in the joint-controlled scene, from the same object poses.

The state after every control step, the targets and ACT's staged reward are written; an episode is kept if its replay
reaches ACT's highest reward.

The objects start where ACT draws them (the cube in 20 x 20 cm of the table, the peg and the socket in 10 x 20 cm each),
from a seeded generator; the default set (10 kept episodes per task, seed 0) is the benchmark's, and its arrays' SHA-256
is pinned.

The tool runs with MuJoCo 2.3.7, the version ACT's instructions install, and refuses another: how the grippers follow
their mocap bodies depends on the version, and with MuJoCo 3.15 the scripted grasps miss (1 of 12 episodes kept on
Transfer Cube, none on Insertion; 12 of 12 with 2.3.7).

Training and evaluation read the demonstrations' states and run on the library's MuJoCo-Warp.

## Scenes

`ndm_gym/robots/aloha_scenes.py` loads ACT's joint-controlled scenes as they are.

| | Transfer Cube | Insertion |
|---|---|---|
| arms | two ViperX 300 S, six joints and two finger slides each | the same |
| objects tracked | the cube (4 cm, 50 g) | the peg (2 cm across, 12 cm long) and the socket (opening 3.6 cm) |
| the demonstration | the right arm picks the cube up and hands it to the left arm in the air | the left arm picks up the socket, the right arm the peg, and the peg goes into the socket until it touches the pin inside |
| demonstrations | 10, 8 s each | 10, 8 s each |
| success (ACT's reward of 4, from the contacts) | the cube touches the left gripper's finger and not the table | the peg touches the pin |

- **Actuators:** ACT's 16 position actuators with its gains (800, 1600, 800, 10, 50 and 20 N m / rad on an arm's joints,
  200 N / m on a finger) and force ranges, and the joints' friction as the scene has it. ACT commands a gripper by one value,
  its two fingers mirrored; here too one action drives both.
- **Physics:** MuJoCo-Warp at ACT's rates: 2 ms physics steps, 50 Hz control (10 physics steps a control step, replayed as
  one CUDA graph). `--solver_iterations` sets the solver's iterations (the results: 20, the manipulation task's).

## Task

`ndm_gym/tasks/robomimic_tracking.py`, the manipulation task's, with the scene's control step and its mirrored fingers; the
reference is one or more demonstrations (`--demo`), each with its last state held for 0.5 s.

| | |
|---|---|
| state | the scene's qpos and qvel: the arms', the fingers' and the objects' |
| action | 14 values, as ACT's: per arm six offsets of the joints' position targets (at most 0.25 rad) and one of its gripper's (at most 2 cm a finger, mirrored), about the reference's joint positions at the next frame |
| observation | the actuated joints and their velocities, the grippers' keypoints (end effector and fingers), each tracked object about each end effector, its rotation and velocities, the previous action |
| goal | 5 reference frames ahead about the state: the joints' offsets, the tracked objects' offsets and relative rotations, the keypoints' offsets |
| reward | kernels on the keypoints (4 cm), the arms' joints (0.4 rad), the objects' positions (4 cm) and rotations (0.5 rad); an action-rate cost, or with `--target_rate_w` a target-rate cost in its place ([smooth targets](#smooth-targets)) |
| termination | a tracked object 15 cm or a keypoint 20 cm from its reference |
| episode | from a random frame of the reference with noise on the arms' joints (the objects and the grippers as recorded), to its demonstration's end |

The policy does not read the position targets that the demonstration recorded (ACT's actions): its action is an offset
about the reference's joint positions, as in the manipulation task.

The evaluation replays the recorded targets open loop beside the policy (`demonstration_targets`), and the reference's
joint positions as targets (`reference_targets`).

**Success.** ACT scores a state by the geoms in contact (`get_reward` of its `TransferCubeTask` and `InsertionTask`,
stages 0 to 4) and counts an episode a success if its highest reward is 4.

`evaluate_robomimic` reads the simulator's contacts after every control step (`RobomimicSim.touching`, a collision pass
at the state) for the same pairs of geoms (`aloha_scenes.CONTACTS`), and a rollout succeeds if it never terminates and
its highest reward is 4.

A rollout includes the 0.5 s of the held last state (425 control steps; ACT's episodes have 400). These are rollouts
that track a demonstration from perturbed starts, not ACT's success rate of an imitation policy from images.

Beside it the evaluation reports the last stage as a function of the state at the demonstration's last frame
(`final_state_rate`; `aloha_scenes`): the cube off the table at the left gripper's grasp point with the gripper closed
on it; the peg inside the socket's opening with its end within 2 mm of the pin's.

On the demonstrations' frames it agrees with ACT's reward of 4 on 99.4 % and 98.8 %, and every frame with that reward
passes. Training's log has this state test (`success`).

## Method

Both algorithms fit MjcfWorldModel (worldmodels.mjcf, the scene in generalized coordinates: fixed bases, the objects as
free joints) over one control step on windows of simulator transitions, and train the policy through imagined rollouts of
the frozen model (`ndm_gym/algos/robomimic_algos.py`), as in the manipulation task.

`--config list` prints the configurations with what each measured.

`aloha-supertrack` and `aloha-supermimic` take the manipulation task's algorithm options as they were before that task's
own tuning (SuperTrack's `--lr 4e-4 --st_fail_w 2 --st_task_weights`, SuperMimic's defaults, its learning rate of 2e-4
among them, both with the hand task's systems options; `robomimic-supertrack` and `robomimic-supermimic` carry the tuned
ones since) with episodes of up to 500 control steps (10 s), `--solver_iterations 20` and 12,000 iterations with the
learning rate's cosine over them ([the tuning
rounds](../../benchmarks/aloha_bimanual_tracking/results.md#configurations)).

The benchmark's runs add the smoothness term below, `--target_rate_w 400` for both, and go on from the 12,000 iterations
at the learning rate the cosine ends on until they have settled (`--iterations 24000` is the cap;
`benchmarks/aloha_bimanual_tracking/run_formal.sh`).

They track Transfer Cube's demonstration 0 and Insertion's demonstration 4: per task the first whose recorded targets,
replayed open loop, reach ACT's reward of 4 on MuJoCo-Warp (Insertion's demonstration 0 replays to the reward of 3).
