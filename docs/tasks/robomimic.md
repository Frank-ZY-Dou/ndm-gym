# Manipulation demonstration tracking

Contributed by [Jingdong Zhang](https://github.com/Evergreen0929) ([#10](https://github.com/Frank-ZY-Dou/ndm-gym/pull/10)).

One Franka Panda (two for Transport) tracks a proficient human's teleoperated demonstration from
[robomimic](https://github.com/ARISE-Initiative/robomimic) (Mandlekar et al., CoRL 2021) on MuJoCo-Warp, in the scene
the demonstration was recorded in (robosuite 1.5.0): the arms' joints, the grippers and the objects, whose trajectories
are the demonstration's own.

The arms' torque actuators become joint position servos within their torque limits; contact-rich grasps with millimetre
clearances, and two arms handing a hammer over.

**SuperTrack has the lower object error and the shorter time to the target; on Transport, SuperMimic's error at the target is lower.**

| goal | configuration | Lift | Square | Transport |
|---|---|---:|---:|---:|
| most accurate: object error, mm | `robomimic-supertrack` | 0.25 | 0.86 | 2.05 |
| time to the target, not engineered: min | `robomimic-supertrack` | 1.03 | 2.12 | 7.90 |

`--config` of `train_robomimic` takes the name, `--task` the task. Seeds 10-12, A100 40GB SXM4. The target: a success rate of 0.99 within 10
mm, reached in every run.

## Results

|  | reference's targets | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **object error, mm&nbsp;↓** | | | |
| Lift |  | 0.25 | 0.58 |
| Square |  | 0.86 | 1.97 |
| Transport |  | 2.05 | 2.68 |
| **success, %&nbsp;↑** | | | |
| Lift | 0 | 100 | 100 |
| Square | 5.9 | 100 | 100 |
| Transport | 0 | 100 | 99.9 |
| **episodes ended, %&nbsp;↓** | | | |
| Lift |  | 0 | 0 |
| Square |  | 0 | 0 |
| Transport |  | 0 | 0.1 |
| **checkpoints at a success rate of 99 % from 1,750 iterations to the stop, %&nbsp;↑** | | | |
| Lift |  | 100 | 100 |
| Square |  | 100 | 100 |
| Transport |  | 83 | 28 |
| **training to the stop, min&nbsp;↓** | | | |
| Lift |  | 7.0 | 9.1 |
| Square |  | 15.6 | 20.0 |
| Transport |  | 16.2 | 27.9 |

The time to the target, and the object error at that point:

| the target | SuperTrack | SuperMimic |
|---|---:|---:|
| **minutes to it&nbsp;↓** | | |
| Lift | **1.03 ± 0.00** | 1.11 ± 0.01 |
| Square | 2.12 ± 0.01 | 4.53 ± 3.08 |
| Transport | **7.90 ± 4.45** | 21.93 ± 7.10 |
| **object error there, mm&nbsp;↓** | | |
| Lift | **0.58 ± 0.13** | 2.68 ± 1.66 |
| Square | 5.02 ± 2.09 | 5.34 ± 3.81 |
| Transport | 4.69 ± 4.52 | 2.73 ± 0.49 |

**Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

Seeds 10, 11 and 12. The reference's targets run open loop, without a policy.

Every seed (10 / 11 / 12): Lift and Square, 100 % in every run of both; Transport, SuperTrack 100 % in every run and SuperMimic
100 / 100 / 99.6 %.

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/grid.webp" alt="SuperTrack and SuperMimic tracking robomimic's Lift, Square and Transport demonstrations with Panda arms" width="100%"/></p>
<p align="center"><i>Lift, Square and Transport (Transport at 4x speed): per case the run with the lowest object error among those whose own rollout from the unperturbed start passes the success test and the motion check (below).<br>The demonstration's arms and objects are the translucent blue ghost.</i></p>
<p align="center"><sub>Renders of policies tracking robomimic's demonstrations (MIT) in robosuite 1.5.0's scenes (MIT); see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>.</sub></p>

One by one: [Lift](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/lift_st.webp), [Square](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/square_st.webp), [Transport](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/transport_st.webp)
(SuperTrack); [Lift](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/lift_sm.webp), [Square](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/square_sm.webp), [Transport](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robomimic/transport_sm.webp) (SuperMimic).

## Smooth targets

A policy's action is an offset about the demonstration's joint position at the next frame.

Nothing in SuperTrack's loss, and only a weak term in SuperMimic's reward (`w_action_rate`, 0.05 times the actions' mean squared change),
tied one step's offset to the next. As a result, the servos' position targets could jump back and forth at every 50 ms step, and the servos
passed part of that on to the arms as jerk and tremor.

Without the term the arms' jerk was 1.8 to 14.2 times the demonstration's (seeds 3, 4 and 6, both algorithms on the
three tasks) and their share of velocity power above 5 Hz 2 to 172 times.

The target-rate penalty (`--target_rate_w 64`, in both configurations) charges each step's change of the policy's
targets, each actuator's over its tracking kernel's width, squared: a jump costs, following the demonstration does not.

With it the jerk is 0.37 to 1.26 times the demonstration's, the share 0.04 to 0.80 times and the targets' change per
step 1.09 to 1.22 times ([each row](../../benchmarks/robomimic_manipulation_tracking/results.md#smooth-motion)).

On Transport, 2 and 7 % of a run's checkpoints from 1,750 iterations to the stop reach a success rate of 99 % without
the term (SuperTrack / SuperMimic, seeds 3, 4 and 6; means over the seeds), 83 and 28 % with it; the runs' results
succeed in 97.3 ± 2.3 and 93.4 ± 5.5 % of the rollouts without the term, 100 and 99.9 ± 0.2 % with it.

Every row passes the motion check: the arms' jerk at most 1.5 times, their share above 5 Hz (power over power) at most 2
times and the targets' change at most 2 times the demonstration's, no arm joint at a limit that the demonstration does
not reach, a held object's slip at most 1 mm per step more than in the demonstration.

`--target_rate_w w` (both algorithms; 0, the default, is off) adds a cost per step (`RobomimicTask.smooth_cost`): `w`
times the mean over the actuators of the change of the policy's part of the targets since the previous step, each
actuator's over its tracking kernel's width (an arm joint 0.4 rad, a finger 0.04 m), squared.

The reward carries it in the place of `w_action_rate`'s term, and SuperTrack's loss adds its mean over the imagined
steps, at the scale of the task-weighted terms (`--st_task_weights`, required with it), so that both algorithms have the
one same term. The benchmark's configurations use `--target_rate_w 64`.

`benchmarks/robomimic_manipulation_tracking/motion.py` measures an evaluation's unperturbed rollout against its
demonstration's same frames: the arms' joint acceleration and jerk, the share of their velocity's spectral power above 5 Hz, the
change of their position targets per step (with `evaluate_robomimic --save_targets`), limit hits, and a held object's slip.

```bash
python -m ndm_gym.evaluate_robomimic --ckpt logs/square_st/ckpt_<result>.pt --out logs/square_st/eval --save_targets
python benchmarks/robomimic_manipulation_tracking/motion.py st=logs/square_st/eval/rollout_0.npz --json motion.jsonl
```

## The runs

- **Runs:** demonstration 0 of each task, 2,048 worlds, the solver at 20 iterations; each run stops by one rule for both
  algorithms (the object error flat within 3 % over 1,000 iterations, the success held or flat; a cap of 6,000).

    Its result is its best checkpoint up to the stop by the evaluations the stop rule reads (the highest success, then
    the lowest object error), since a stop can fall on a dip; that checkpoint plays 256 rollouts of the whole
    demonstration from perturbed starts.

    A rollout succeeds if it never terminates and passes robosuite's success test at the demonstration's last frame, a tracking proxy, not
    robomimic's success rate of a learned policy ([results](../../benchmarks/robomimic_manipulation_tracking/results.md)).

- **Evaluation:** MuJoCo-Warp's contact order is not deterministic; two evaluations of one checkpoint differ by about 4
  points of success on Transport.
- **The world model as the simulator:** one network evaluation stands in for the 25 physics steps of the control step it
  predicts, each with its collision detection and constraint solve.

    At 4,096 worlds on one A100 40GB SXM4 the bf16 copies run 11.63 M (SuperTrack's acceleration model) and 11.06 M
    (SuperMimic's increment model) world-steps per second on Transport, 765 and 757 times MuJoCo-Warp's control step;
    Lift 256x / 256x, Square 725x / 736x; not engineered ([every
    count](../../benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator)).

## Configurations

`--config list` prints the configurations with what each measured.

Each is one of five candidates with the same kinds of change from the hand task's accurate presets, chosen by the same rules on other seeds
([how](../../benchmarks/robomimic_manipulation_tracking/results.md#configurations)). `robomimic-supertrack` uses
`hand-supertrack-accurate`'s options with imagination noise 0 (`--st_imag_noise 0`), and `robomimic-supermimic` uses
`hand-supermimic-accurate`'s with `--bptt_decay 0.95`. Both add the smoothness term at a shared weight (`--target_rate_w 64`),
`--solver_iterations 20`, a cap of 6,000 iterations with learning-rate decay over it and a checkpoint kept every 250.

The benchmark's rules (`benchmarks/robomimic_manipulation_tracking/stop_rule.py`) stop a run and take its best
checkpoint up to the stop as its result.

## Commands

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp, h5py
python tools/download_robomimic.py                   # robomimic's demonstrations and robosuite 1.5.0's assets, pinned and checked

# one demonstration: train (SuperTrack, then SuperMimic), the result checkpoint by the benchmark's rules, evaluated from
# perturbed starts beside the reference's targets, rendered
python -m ndm_gym.train_robomimic --config robomimic-supertrack --task square --log_dir logs/square_st
python -m ndm_gym.train_robomimic --config robomimic-supermimic --task square --log_dir logs/square_sm
python benchmarks/robomimic_manipulation_tracking/stop_rule.py logs/square_st     # its result_ckpt in logs/square_st/stop.json
python -m ndm_gym.evaluate_robomimic --ckpt logs/square_st/ckpt_<result>.pt --out logs/square_st/eval
MUJOCO_GL=egl python tools/render_robomimic.py --rollout logs/square_st/eval/rollout_0.npz --out square.webp --title SuperTrack

# the benchmark's runs (three tasks, both algorithms, seeds 10-12)
benchmarks/robomimic_manipulation_tracking/run_formal.sh
```

## Setup

A Franka Panda arm with its parallel gripper (two of them for Transport) tracks a human teleoperated demonstration in
physics: the arm's joints, the gripper and the objects it handles, from the demonstration's own simulator states. The
scenes run on MuJoCo-Warp directly (no Isaac Lab; `ndm_gym/sim/rigid/robomimic_sim.py`).

One policy tracks one demonstration, or several of one scene.

The demonstrations are robomimic's proficient-human ones (Mandlekar et al., "What Matters in Learning from Offline Human
Demonstrations for Robot Manipulation", CoRL 2021;
[robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets), v1.5, MIT), recorded at 20
Hz with [robosuite](https://github.com/ARISE-Initiative/robosuite) 1.5.0 (MIT).

Each holds MuJoCo's flattened state at every control step and the scene it was recorded in, so the objects' trajectories
are the demonstration's own. Both are downloaded at pinned revisions by a script and are not redistributed here;
robosuite itself is not a dependency.

## Scenes

`ndm_gym/robots/robomimic_scenes.py` compiles a demonstration's scene (its `model_file`) with robosuite's meshes and
textures resolved under the downloaded assets.

| | Lift | Square | Transport |
|---|---|---|---|
| arms | one Panda | one Panda | two Pandas |
| objects tracked | the cube | the square nut | the hammer, the trash, the start bin's lid |
| demonstrations | 200, 1.8-3.2 s | 200, 5.4-11.8 s | 200, 18.7-35.7 s |
| success (robosuite's test) | the cube more than 4 cm above the table | a nut on its peg, released (more than 4.24 cm from the grip sites) | the hammer touching the target bin's base, the trash the trash bin's |

- **Actuators:** robosuite drives each arm's torque actuators by operational-space control with gravity compensation.

    Here each becomes a joint position servo, force = kp (target - q) - kd q̇ with kp of 600, 600, 600, 600, 250, 150
    and 50 N m / rad, clipped to the torque actuator's own range (80 N m on joints 1-5, 12 N m on 6 and 7), and the
    robots' bodies are compensated for gravity (`gravcomp`). The grippers keep their position servos.

- **Physics:** MuJoCo-Warp at the demonstrations' rates: 2 ms physics steps, 20 Hz control (25 physics steps a control
  step, replayed as one CUDA graph). `--solver_iterations` sets the solver's iterations (the results: 20).

## Task

`ndm_gym/tasks/robomimic_tracking.py`; the reference is one or more demonstrations of one scene (`--demo`), each with its
last state held for 0.5 s.

| | |
|---|---|
| state | the scene's qpos and qvel: the arms', the grippers' and every free object's |
| action | one per actuator: an offset of its position target about the reference's joint position at the next frame |
| observation | the actuated joints and their velocities, the grippers' keypoints (end effector and fingers), each tracked object about each end effector, its rotation and velocities, the previous action |
| goal | 5 reference frames ahead about the state: the joints' offsets, the tracked objects' offsets and relative rotations, the keypoints' offsets |
| reward | kernels on the keypoints (4 cm), the arms' joints (0.4 rad), the objects' positions (4 cm) and rotations (0.5 rad); an action-rate cost, or with `--target_rate_w` a target-rate cost in its place ([smooth targets](#smooth-targets)) |
| termination | a tracked object 15 cm or a keypoint 20 cm from its reference |
| episode | from a random frame of the reference with noise on the arms' joints (the objects and the grippers as recorded, so that a grasp stays a grasp), to its demonstration's end |

## Method

Both algorithms fit MjcfWorldModel (worldmodels.mjcf, the scene in generalized coordinates: fixed bases, the objects as
free joints) over one control step on windows of simulator transitions, and train the policy through imagined rollouts
of the frozen model (`ndm_gym/algos/robomimic_algos.py`): SuperTrack with the acceleration model and L1 errors of the
keypoints, the joints, the fingers and the objects' poses; SuperMimic with the increment model, the imagined reward and
a critic.

The systems options are the hand task's.
