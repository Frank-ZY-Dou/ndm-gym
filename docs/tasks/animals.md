# Animal motion tracking

Contributed by [Jingdong Zhang](https://github.com/Evergreen0929) ([#8](https://github.com/Frank-ZY-Dou/ndm-gym/pull/8)).

MIMIC-MJX's stick insect (Zhang, Yang et al., [arXiv:2511.20532](https://arxiv.org/abs/2511.20532)) tracks ten clips of
its recorded kinematics on MuJoCo-Warp, with its body from [vnl-playground](https://github.com/talmolab/vnl-playground)
at MIMIC-MJX's solver settings and terminations: 41 torque actuators on milligram legs, six claws on the floor, a 10 ms
control step. Ten more clips are held out.

The rat and the fruit fly run with the same code; their results are in progress.

**SuperTrack has the lower position error of the bodies, SuperMimic the lower joint-angle error.**

| goal | configuration | result |
|---|---|---|
| most accurate | `stick-supertrack` | bodies' error 0.256 mm |

`--config` of `train_animal` takes the name. Seeds 13-15, A100 40GB SXM4.

## Results

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **training clips** | | |
| bodies' position error, mm&nbsp;↓ | **0.256 ± 0.001** | 0.283 ± 0.001 |
| joint-angle error, deg&nbsp;↓ | 7.98 ± 0.05 | **4.84 ± 0.04** |
| episodes ended, %&nbsp;↓ | 0 | 0 |
| **held-out clips** | | |
| bodies' position error, mm&nbsp;↓ | **0.552 ± 0.009** | 0.644 ± 0.029 |
| episodes ended, %&nbsp;↓ | 0 | 3.3 ± 3.3 |
| **motion, the reference's = 1** | | |
| jerk | 1.25 | 0.99 |
| share above 27 Hz | 1.13 | 0.79 |

Seeds 13, 14 and 15. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

Every seed (13 / 14 / 15): the bodies' error SuperTrack 0.257 / 0.255 / 0.258 mm and SuperMimic 0.284 / 0.282 / 0.283 mm;
SuperMimic ended 0.5 / 2.5 / 7.0 % of its held-out episodes, SuperTrack none.

**In short:** SuperTrack's configuration has the lower bodies' error on the training and the held-out clips (SuperMimic's:
0.283 and 0.644 mm, 3.3 % of the held-out episodes ended); SuperMimic's has the lower joint-angle error (4.84° against 7.98°).

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/animals/grid.webp" alt="SuperTrack and SuperMimic tracking a stick insect clip of MIMIC-MJX" width="100%"/></p>
<p align="center"><i>The stick insect on clip 3: per algorithm the run with the lowest bodies' error on the training clips (every run passes the motion check), from the unperturbed start.<br>The reference is the translucent blue ghost.</i></p>
<p align="center"><sub>Renders of policies tracking MIMIC-MJX's clips (MIT) with vnl-playground's stick insect (BSD-3-Clause); see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>.</sub></p>

One by one:
[SuperTrack](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/animals/stick_st.webp),
[SuperMimic](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/animals/stick_sm.webp).

## The runs

- **Runs:** clips 0-9, 2,048 worlds. Each run uses one stopping rule for both algorithms (the bodies' error flat within 3 % over 1,000
  iterations, the share of episodes ended at most 1 % or flat, cap 8,000). Its stop checkpoint plays every clip from its first frame and
  from 19 perturbed starts, on the training clips and on held-out clips 10-19
  ([results](../../benchmarks/mimic_mjx_animal_tracking/results.md)). The time to the target is not measured.
- **Configurations:** each algorithm's from the task's presets in three rounds of the same kinds of change for both, and
  one weight of the smoothness term, all chosen by the same rules on other seeds: SuperTrack's with action noise 0.3,
  `--bptt_decay 0.95`, `--pi_rollout_clip 10` and its acceleration model's position lead at 0.8; SuperMimic's with
  discount 0.95, horizon 32, `--bptt_decay 0.9`, `--pi_rollout_clip 10` and 8 world-model updates per iteration
  ([how](../../benchmarks/mimic_mjx_animal_tracking/results.md#configurations)).
- **Reference velocities:** at MIMIC-MJX's pinned revision, the clips' stored velocities do not match their positions (the root's linear
  velocity is 10 times as large), so both algorithms compute them from the positions (`--ref_qvel positions`).

## Why smooth targets

A policy's action sets the 41 torques each control step.

The task's cost on the action's change was small (0.05 times its mean square, in SuperMimic's reward and, with
`--st_rate_w 0.05`, in SuperTrack's loss), so the torques could alternate from step to step at little cost to the
tracking: the joints' jerk was 3.06 and 1.59 times the reference's (SuperTrack / SuperMimic, seeds 13-15) and their
share of velocity power above 27 Hz 4.37 and 1.97 times.

The smoothness term (`--target_rate_w 0.5`, in both configurations, in the place of that cost) charges each step's
change of each actuator's command, over half its control range, squared: a jump costs, following the reference does not.
On this body it is the same cost at ten times the weight.

With it the jerk is 1.25 and 0.99 times the reference's and the share 1.13 and 0.79 times, at the same accuracy (the
bodies' error 0.99 and 1.01 times the runs' without it) ([each
row](../../benchmarks/mimic_mjx_animal_tracking/results.md#smooth-motion)).

Every run passes the motion check: the joints' jerk at most 1.5 times and their share above 27 Hz (power over power) at
most 2 times the reference's, the steps at a joint limit at most the reference's.

## Commands

```bash
pip install -e '.[hand]'                                         # MuJoCo-Warp
python tools/download_mimic_mjx.py                               # the clips and the bodies at pinned revisions into data/mimic_mjx (2.9 GB)
python -m ndm_gym.train_animal --config stick-supertrack --log_dir logs/stick_st     # <animal>-<algorithm>: the benchmark's settings
python -m ndm_gym.evaluate_animal --ckpt logs/stick_st/last.pt --repeats 19 --seed 0 --record --out logs/stick_st/eval
python -m ndm_gym.evaluate_animal --ckpt logs/stick_st/last.pt --clip_ids 10-19 --repeats 19 --seed 0 --out logs/stick_st/eval_heldout
MUJOCO_GL=egl python tools/render_animal.py --rollout logs/stick_st/eval/rollout.npz --world 3 --out stick.webp   # or .mp4

# the stick insect on clips 0-9: train to the benchmark's stop rule and read the stop checkpoint on them and on held-out
# clips (SuperTrack, then SuperMimic), check the motion against the reference, render a clip over the reference
benchmarks/mimic_mjx_animal_tracking/run.sh stick supertrack 13 logs/animals   # one benchmark run: trained to its stop rule, read
benchmarks/mimic_mjx_animal_tracking/run.sh stick supermimic 13 logs/animals
python benchmarks/mimic_mjx_animal_tracking/motion.py logs/animals/stick_supertrack_s13   # the motion check
MUJOCO_GL=egl python tools/render_animal.py --rollout logs/animals/stick_supertrack_s13/final/train/rollout.npz --world 3 --out stick.webp

# the results' table from the runs of seeds 13-15
python benchmarks/mimic_mjx_animal_tracking/summarize.py logs/animals --seeds 13 14 15
```

## Setup

Anatomically detailed bodies of three animals track their animals' recorded kinematics on MuJoCo-Warp: MIMIC-MJX's rat,
fruit fly and stick insect (Zhang, Yang et al., "MIMIC-MJX: Neuromechanical Emulation of Animal Behavior", arXiv
2511.20532), with the clips of its dataset ([talmolab/MIMIC-MJX](https://huggingface.co/datasets/talmolab/MIMIC-MJX),
MIT) and the bodies of [talmolab/vnl-playground](https://github.com/talmolab/vnl-playground) (BSD-3-Clause; the fly is
[flybody](https://github.com/TuragaLab/flybody)'s, Apache-2.0).

They are the library's first non-human animal bodies. As the simulator, SuperTrack's and SuperMimic's world models (bf16
copies) run 46.0 and 46.1 times MuJoCo-Warp's control step on the stick insect at 4,096 worlds (15.46 M and 15.48 M
world-steps per second on one A100 40GB SXM4; not engineered;
[details](../../benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)).

## The bodies

`ndm_gym/robots/animals.py` builds each body as MIMIC-MJX's environments build it, attached to its arena's floor:

| | rat | fruit fly | stick insect |
|---|---|---|---|
| qpos / qvel | 74 / 73 | 43 / 42 | 48 / 47 |
| actuators | 38 torque actuators (its motors' gain the largest force), first-order activation filters (40 ms) | 36 position servos on the legs | 41 torque actuators, gear scaled by 1e-5 |
| edits | scaled by 0.9 (gear by 0.81), a free root | as its file holds it, spawned 5 cm above the floor | its feet's floor contacts as explicit pairs (0.2 ms spring), damping and armature floors |
| units | m | cm (gravity 981) | m |
| physics step, control step | 2 ms, 10 ms | 0.2 ms, 2 ms | 2 ms, 10 ms |
| clips | 842 x 250 frames at 50 Hz | 1,730 x 600 frames at 500 Hz | 75 x 225 frames at 50 Hz |

Every body runs at MIMIC-MJX's solver settings (Newton, 5 iterations and 5 line-search iterations, no noslip: MuJoCo-Warp has
none). The clips hold stac-mjx's qpos and qvel of the body per frame; their layouts match the bodies' exactly, and a control
step on MuJoCo-Warp from the clips' frames matches MuJoCo's to 2e-8 (median).

**The reference's velocities.** At the pinned revision the clips' `qvel` is not the velocity of their `qpos`: the root's
linear velocity is 10 times the positions' forward difference for the rat and the stick insect and 0.1 times for the
fly, and joint speeds are clipped at 20 rad/s (1.7 % of the rat's joint entries and 25.5 % of the stick insect's, over
the first 20 clips; stac-mjx's #135 fixed both after that revision).

The task reads the reference's velocities at an episode's start, in the goal, in the joint-velocity reward and in that
reward's scale (the reference's RMS joint speed).

`--ref_qvel positions` takes them from the reference's positions at the control rate
(`motion.sources.mimic_mjx.velocities_from_positions`: MuJoCo's velocity from each frame to the next, the last frame's
that of the frame before); `--ref_qvel stored`, the default, reads the file's. The named configurations and the
benchmark use `--ref_qvel positions`.

**The rat's activations.** Its actuators filter their controls (an activation a with da/dt = (u - a) / 40 ms), so qpos
and qvel are not its whole state.

Over a control step with the control held, MuJoCo's Euler step of the filter has a closed form
(`robots.animals.activation_filter`): from a0 under u the step ends at u + (a0 - u) r and its physics steps' forces see
the mean activation u + (a0 - u) r̄, exact against MuJoCo to 1e-8.

The task carries the activations in its state and steps them in closed form; the world model (`worldmodels.animal`, this
task's own: the library's MjcfWorldModel on the body without its filters) reads the mean and the start activation in the
controls' place, which fix the forces' course over the step.

## Task

`ndm_gym/tasks/animal_tracking.py`; one policy per body on a set of clips (`--clip_ids`).

| | |
|---|---|
| state | qpos, qvel and the activations (the rat's) |
| action | one per actuator in [-1, 1]: the control over its range (torque actuators), or an offset of the target about the reference's joint (position servos, `--action_scale` at 1) |
| observation | the root's height, its tilt, its velocities in its frame, the joints, the activations, the end effectors about the root in its frame, the previous action |
| goal | 5 reference frames ahead about the state in the root's frame: the root's offset and relative rotation, the joints' offsets, the root's velocity, the end effectors about the reference's root |
| reward | kernels on the root's position and rotation, the joints and their velocities, the tracked bodies' and the end effectors' positions; lengths in fractions of the body's size (the bodies' median largest distance from the root), so one setting serves the three bodies' units; an action-rate and a control cost |
| termination | MIMIC-MJX's: the root farther than 0.1 m (rat), 0.5 cm (fly) or 0.05 m horizontally (stick insect, its height left out as vnl-playground's stick environment measures it) from its reference, turned more than 120 / 30 / 120 degrees away, or the joints' L2 error above 4.5 / 20 / 4.5 rad |
| episode | from a random frame of a clip at the reference's state (its velocities by `--ref_qvel`; noise of 0.02 rad on the joints), to its clip's end |

## Method

Both algorithms fit MjcfWorldModel (worldmodels.mjcf: an MLP on the body's generalized coordinates, invariant to the
root's heading and horizontal position) over one control step on 8-step windows of simulator transitions, and train the
policy through imagined rollouts of the frozen model (`ndm_gym/algos/animal_algos.py`): SuperTrack with the acceleration
model and L1 errors of the root, the joints, the bodies and the end effectors; SuperMimic with the increment model, the
imagined reward and a critic.

The systems options are the hand task's; `--wm_lr` (the world model's own rate) and `--fused_fk` (the forward kinematics
body by body, far fewer kernels once compiled) come from the G1 path.

Options, each off by default and the same for both algorithms where both have the part it changes:

| option | what it changes |
|---|---|
| `--bptt_decay`, `--bptt_clip_k`, `--pi_rollout_clip` | the policy's gradient through the imagined rollout: scaled at every imagined step, capped per imagined state, capped per rollout (the main trainer's options) |
| `--target_rate_w` | a smoothness cost per step on the change of the policy's part of each actuator's command, over its width (a position servo's joint kernel; a torque actuator's half range), squared, in the place of the action-rate terms: in SuperMimic's reward and SuperTrack's task-weighted loss |
| `--st_rate_w` | SuperTrack: a cost on the action's change in its loss, as the task's reward has one for SuperMimic's return |
| `--wm_pos_lead` | SuperTrack's acceleration model: how far through the control step the velocity's change advances the position (default: a constant acceleration over the body's physics steps); SuperMimic's increment model has no such part |

`--config list` prints the configurations (`stick`, `fly`, `rat` with `supertrack` or `supermimic`) with what each
measured: the stick insect's are its results' ([how they were chosen](../../benchmarks/mimic_mjx_animal_tracking/results.md#configurations));
the rat's and the fruit fly's are the starting ones, their results in progress.
