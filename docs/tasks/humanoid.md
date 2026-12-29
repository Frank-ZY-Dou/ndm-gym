# Humanoid motion tracking on MuJoCo-Warp (H1)

Contributed by [Jionghao Wang](https://github.com/shanemankiw) ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).

A Unitree H1 tracks LAFAN1 clips retargeted to it, on MuJoCo-Warp without Isaac Lab: 19 joint position servos at 50 Hz
with Unitree's gains and the description's torque limits, one ankle joint per leg and no wrists. The references are the
kinematic retargets of the [LAFAN1 Retargeting
Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (`h1/`).

One policy tracks 34 of the 40 clips, all but the six `fallAndGetUp` clips, with the library's MLP world model in generalized coordinates
(`worldmodels/mjcf.py`).

**Return and success are level on the 34 clips. SuperTrack has the lower error of the bodies about the pelvis, SuperMimic of the pelvis
itself.**

| goal | configuration | result |
|---|---|---|
| most accurate, one policy on 34 LAFAN1 clips | `h1-supertrack`, `h1-supermimic`, level | return 0.929 ± 0.003 and 0.929 ± 0.002 |

`--config` of `train_humanoid` takes the name. Seeds 9-11; the training runs on an H200.

## Results

MPJPE about the pelvis is the root-relative MPJPE of the other tasks, with the pelvis as the root; the root's rotation stays
([all measures](../leaderboard.md#what-the-errors-mean)).

| | reference's targets | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **34 clips** | | | |
| return&nbsp;↑ | | 0.929 ± 0.003 | 0.929 ± 0.002 |
| success&nbsp;↑ | 0 | 0.969 ± 0.022 | 0.975 ± 0.023 |
| MPJPE about the pelvis, mm&nbsp;↓ | | **16.0 ± 0.4** | 22.9 ± 0.5 |
| MPJPE in the world, mm&nbsp;↓ | | 64 ± 3 | **52 ± 2** |
| joint-angle error, deg&nbsp;↓ | | 2.06 | 3.96 |
| training, min&nbsp;↓ | | 42.8 | 47.8 |
| **subject 5's clips, held out** | | | |
| return&nbsp;↑ | | **0.818 ± 0.041** | 0.742 ± 0.024 |
| success&nbsp;↑ | | **0.852 ± 0.123** | 0.630 ± 0.049 |
| **all 40 clips** | | | |
| return&nbsp;↑ | | **0.907 ± 0.005** | 0.881 ± 0.014 |
| success&nbsp;↑ | 0 | 0.956 ± 0.019 | 0.932 ± 0.033 |
| MPJPE about the pelvis, mm&nbsp;↓ | | 19.2 | 27.1 |
| joint-angle error, deg&nbsp;↓ | | 2.30 | 4.61 |
| training, min&nbsp;↓ | | 42.7 | 48.9 |

Seeds 9, 10 and 11; 16,000 iterations on an H200. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

Subject 5's clips are held out while training on the other subjects. The reference's targets run open loop, without a policy.

Every seed (9 / 10 / 11), the 34 clips: return SuperTrack 0.927 / 0.933 / 0.928 and SuperMimic 0.931 / 0.928 / 0.927;
success 0.959 / 0.994 / 0.953 and 1.000 / 0.973 / 0.954; MPJPE about the pelvis 16.4 / 15.7 / 15.9 and 22.5 / 23.5 /
22.6 mm.

**In short:** on the 34 clips SuperTrack / SuperMimic reach a return of 0.929 ± 0.003 / 0.929 ± 0.002 and complete 97 %
/ 98 % of the rollouts of whole clips (2.2 to 4.6 minutes each) after 42.8 / 47.8 min of training on an H200.

Before a termination the tracked bodies are within 16.0 / 22.9 mm of the reference's about the pelvis, and the pelvis
within 58 / 45 mm of the reference's. Every run of both algorithms passes the motion check.

Trained on all 40 clips, the six `fallAndGetUp` clips among them, the return is 0.907 ± 0.005 / 0.881 ± 0.014 and the
success 0.956 ± 0.019 / 0.932 ± 0.033 on the same three seeds; one of these six runs is still changing at 16,000
iterations (SuperMimic's of seed 9, by +0.016 over the last 2,000), and with twice the budget on that seed the return is
0.922 / 0.922.

The same configurations trained on all
40 complete 90 % / 77 % of the rollouts of these six (SuperTrack / SuperMimic, the mean of seeds 9-11; by seed 99.5,
83 and 88 % / 99, 49 and 83 %; [results](../../benchmarks/h1_lafan1_tracking/results.md), "All 40 clips").

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/grid.webp" alt="SuperTrack and SuperMimic tracking three LAFAN1 clips with a Unitree H1" width="100%"/></p>
<p align="center"><i>8 s of a walk, a run and a dance clip (<code>walk2_subject3</code>, <code>run1_subject2</code>, <code>dance1_subject1</code>: per kind the first clip by name within the motion check's bounds for both algorithms) with SuperTrack and SuperMimic; seed 9, real time, rollouts from the unperturbed start.<br>The retargeted reference laid over the robot in translucent blue: where the robot's black shows, it is off the reference.</i></p>
<p align="center"><sub>Renders of LAFAN1 motions (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0; <a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">https://github.com/ubisoft/ubisoft-laforge-animation-dataset</a>), retargeted to the H1 (LAFAN1 Retargeting Dataset), with Unitree's H1 description, for non-commercial illustration only (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

Single animations: [walk](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/walk_st.webp), [run](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/run_st.webp),
[dance](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/dance_st.webp) (SuperTrack); [walk](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/walk_sm.webp), [run](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/run_sm.webp), [dance](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/h1/dance_sm.webp)
(SuperMimic).

## The runs

- **Runs:** 16,000 iterations with 4,096 worlds, each run a job with one H200 of its own, the budget the same for both;
  between 14,000 and 16,000 iterations the return of every run on the 34 clips changes by less than 0.01.

    The last checkpoint plays 64 rollouts per clip of the whole clip from perturbed starts, and a rollout succeeds if it never meets the
    library G1's termination. The reference's joint positions as the targets, open loop, complete no rollout. Contributed runs on one H200
    each, not re-verified on an A100. The times are not engineered ([results](../../benchmarks/h1_lafan1_tracking/results.md),
    [rules](../../benchmarks/h1_lafan1_tracking/README.md)).

- **Selection:** both start from the Go2 task's options with the library G1's episodes, its termination and position
  targets that are not clamped to the joints' ranges.

    Every option that is not an algorithm's own has one value for both: an imagined window of 48 steps (the library G1's
    on LAFAN1 is 32; set for both after the round with 32 steps was complete, on its runs and not by the tuning's rule;
    this round's tuning ran with 48), the policy batch, the learning rate, the optimizer, the exploration noise, the
    start sampling's discount and the reward's action-rate and soft joint-limit terms in the policy's objective.

    The tuning, on seed 0 at the budget, has two stages under rules whose bounds are set from the measured run-to-run
    difference: the shared options, decided for both together by the mean of the two return gains (ten changes: selected
    `--lr 8e-4` and HOI's optimizer options over Adam), then each algorithm's own options (six changes each: none
    selected for SuperTrack, a discount of 0.99 and no decay of the gradient through time for SuperMimic).

    On seed 0 the return goes from 0.896 / 0.701 to 0.933 / 0.929
    ([tuning](../../benchmarks/h1_lafan1_tracking/results.md#tuning)). The results are on seeds 9 to 11, which no earlier run
    used.

- **Which error:** SuperTrack is the closer in the pose (the joints within 2.06 / 3.96°), SuperMimic in the place (the
  pelvis within 58 / 45 mm of the reference's, the bodies in the world within 64 / 52 mm).
- **Where the rollouts end:** in 7 of the 34 clips the reference's pelvis tips past the horizontal (cartwheels, rolls,
  lying on the floor); there the success is 0.885 / 0.880, in the other 27 clips 0.991 / 1.000.
- **All 40 clips,** the six `fallAndGetUp` clips among them (the same configurations and seeds): return 0.907 ± 0.005 /
  0.881 ± 0.014, success 0.956 ± 0.019 / 0.932 ± 0.033; on the six clips the success is 0.902 ± 0.084 / 0.772 ± 0.254
  (by seed 0.995, 0.831, 0.880 / 0.990, 0.492, 0.833).

    One of the six runs is still changing at 16,000 iterations (SuperMimic's of seed 9, by +0.016). With twice the
    budget (seed 9, one run each) the return is 0.922 / 0.922 against 0.912 / 0.894 and both complete every rollout of
    the six ([diagnostics](../../benchmarks/h1_lafan1_tracking/results.md#diagnostics)).

- **Clips not seen in training** (LAFAN1's split, subject 5 held out): return 0.818 / 0.742, success 0.852 / 0.630;
  on subjects 1 to 4's 28 training clips 0.932 / 0.928 and 0.988 / 0.981.
- **Pushes,** not trained for: at 1 m/s every 2 s the success is 0.673 / 0.585, at 2 m/s 0.072 / 0.034.
- **Motion check,** one rollout per clip beside the reference's same frames: the joints' jerk is 0.91 / 0.85 times the
  reference's and the share of their velocity's power above 5 Hz 1.49 / 1.32 times (bounds: 1.5 and 2), and the joints
  are at a limit in 0.35 / 0.18 % of the steps, fewer than the reference (0.48 to 0.49 %).

    Every run of both algorithms passes the check. On the 12 walking clips alone the share above 5 Hz is 2.22 / 1.92
    times the reference's ([by kind and by seed](../../benchmarks/h1_lafan1_tracking/results.md#motion-check)).

### The imagined window

The imagined window is 48 steps for both algorithms. It was set for both after the round with 32 steps was complete, on
that round's runs and not by the tuning's rule.

The two algorithms respond to it differently. On the 34 clips, both returns are higher with 48 steps. On all 40 clips, SuperTrack's is
higher and SuperMimic's is lower, each on every seed ([diagnostics](../../benchmarks/h1_lafan1_tracking/results.md#diagnostics), SuperTrack
/ SuperMimic, mean ± sample SD of three seeds):

| SuperTrack / SuperMimic | 32 steps | 48 steps |
|---|---|---|
| 34 clips, return (seeds 9-11) | 0.907 ± 0.002 / 0.919 ± 0.002 | 0.929 ± 0.003 / 0.929 ± 0.002 |
| 34 clips, success (seeds 9-11) | 0.922 ± 0.011 / 0.975 ± 0.017 | 0.969 ± 0.022 / 0.975 ± 0.023 |
| subject 5's clips, held out, return | 0.765 ± 0.006 / 0.760 ± 0.076 (seeds 6-8) | 0.818 ± 0.041 / 0.742 ± 0.024 (seeds 9-11) |
| all 40 clips, return (seeds 9-11) | 0.832 ± 0.005 / 0.895 ± 0.008 | 0.907 ± 0.005 / 0.881 ± 0.014 |
| all 40 clips, success (seeds 9-11) | 0.820 ± 0.017 / 0.989 ± 0.012 | 0.956 ± 0.019 / 0.932 ± 0.033 |

Training on the 34 clips takes 31.7 / 35.3 min with 32 steps and 42.8 / 47.8 min with 48.

The round with 32 steps itself, on the 34 clips and seeds 6-8: return 0.908 ± 0.002 / 0.920 ± 0.002, success 0.925 ±
0.007 / 0.979 ± 0.017.

## Commands

```bash
pip install -e '.[hand]'          # MuJoCo-Warp
tools/download_h1.sh              # the H1 clips and description at the G1's pinned revision, hash-checked, converted to MJCF

# one policy on 34 LAFAN1 clips: train (SuperTrack, then SuperMimic), evaluate with pushes, render a clip
python -m ndm_gym.train_humanoid --config h1-supertrack --log_dir logs/h1_st            # one policy, 34 clips
python -m ndm_gym.train_humanoid --config h1-supermimic --log_dir logs/h1_sm
python -m ndm_gym.train_humanoid --config h1-supermimic --clips walk1_subject1 --log_dir logs/h1_sm_walk   # one clip
python -m ndm_gym.evaluate_humanoid --ckpt logs/h1_sm/last.pt --out logs/h1_sm/evaluation --num_envs 64 --push 1 2 --save_rollout
MUJOCO_GL=egl python tools/render_humanoid.py --robot h1 --rollout logs/h1_sm/evaluation/rollout.npz --clip run1_subject2 --start 59 --seconds 8 --out run.webp
python -m ndm_gym.evaluate_humanoid --open_loop --robot h1 --out logs/h1_open_loop    # the reference's targets only
```

The benchmark's tasks, trained and evaluated as in the results (`selected`: the 34 clips; `train`: subjects 1 to 4, subject 5 held out;
`all`: 40 clips):

```bash
benchmarks/h1_lafan1_tracking/run.sh selected 9 logs/h1/h1-supertrack --config h1-supertrack   # seeds 9-11; h1-supermimic
benchmarks/h1_lafan1_tracking/run.sh train 9 logs/h1/h1-supertrack --config h1-supertrack      # subjects 1 to 4, subject 5 held out
benchmarks/h1_lafan1_tracking/run.sh all 9 logs/h1/h1-supertrack --config h1-supertrack        # all 40 clips
```

## Data and robot

- **Motions:** the H1 retargets of LAFAN1 (Ubisoft La Forge; CC BY-NC-ND 4.0) in the [LAFAN1 Retargeting
  Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), folder `h1/`, at the revision
  `tools/download_data.sh` pins for the G1 (`ce15729`): 40 CSV clips at 30 fps, each row the pelvis' position and
  quaternion (x, y, z, w) and the 19 joints in the URDF's order. The retargets are kinematic.

    `tools/download_h1.sha256` holds every file's hash. `motion.sources.lafan1.load_dir(path, num_joints)` reads them,
    the G1's (29 joints) as before.

- **Robot:** the dataset's `robot_description/h1` (Unitree's [unitree_ros](https://github.com/unitreerobotics/unitree_ros),
  BSD-3-Clause), converted by `tools/urdf_to_mjcf.py --robot h1` (the G1's conversion, a free pelvis): 19 hinges (5 per
  leg with one ankle joint, the torso, 4 per arm), 51.6 kg. `robots/humanoid.py` adds a floor and a position servo per
  joint:
    - the gains of Unitree's H1 training configuration
      ([unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), BSD-3-Clause): stiffness 150 / 200 / 40 / 300 /
      150 / 100 N m/rad at the hips, knees, ankles, torso, shoulders and elbows, damping 2 / 4 / 2 / 6 / 2 / 2;
    - the URDF's efforts as the force limits (hips 200, knees 300, ankles 40, torso 200, shoulder pitch and roll 40,
      shoulder yaw and elbows 18 N m);
    - the joints' armature (0.1 kg m²) and damping (1 N m s/rad) of Unitree's own MuJoCo model of the H1
      ([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), `unitree_robots/h1/h1.xml`, BSD-3-Clause;
      [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s `unitree_h1/h1.xml` has the same values).
      The URDF has no armature; without it the light distal links under the stiff servos move faster than a control step
      resolves, and the world model's error of a step was about three times larger (SuperTrack's loss 1.4 against 0.4,
      one clip, seed 0).

  The geometry, masses, inertias and joint ranges are the URDF's. The robot's collision geoms (the URDF's meshes and
  cylinders) touch the floor and not each other. The solver settings are those of the library's G1 on Isaac Lab: a 2 ms
  step, pyramidal friction cones, implicitfast integration; a control step of 20 ms is one CUDA graph.

- **`--robot g1`:** the library's G1 description and BeyondMimic's actuator model (`robots/g1.py`) on the same scene and
  task. It served to check this path against the library's G1 training (`ndm_gym/train.py`) and is not measured here;
  the library's G1 benchmark is [`benchmarks/g1_lafan1_tracking`](../../benchmarks/g1_lafan1_tracking/results.md).

## Task

`tasks/humanoid_tracking.py`, on the floating-base path of the quadruped task (its simulator `sim/rigid/quadruped_sim.py`,
its agents `algos/quadruped_algos.py`, its trainer and evaluation, which read the task's sizes and state layout):

- **State:** MuJoCo's `qpos` and `qvel`. **Action:** per joint an offset of the position target about the next reference
  pose in units of `0.25 * effort / stiffness` (BeyondMimic's scale, as the G1's), `b * tanh(y / b)` of the policy's
  output with `--action_bound b` (4 in the selected configurations; 1, the quadruped task's `tanh`, by default).

    The library G1's policy (`ndm_gym/train.py`) is unbounded; a bound of 1 caps the corrective torque of an offset at a
    quarter of the motor's effort.

- **Position targets** (`--target_range`): the servos accept targets within the joint's range (`joint`, the default),
  within that range widened by effort / stiffness (`effort`), or any (`free`, the library G1's and the selected
  configurations'); the joints' stops and effort limits stay the robot's.
- **Observation** (heading invariant): the pelvis' height, tilt, body-frame velocities, the joints and their velocities,
  the tracked bodies about the pelvis in its frame and the previous action. **Goal:** for each of the next 5 frames the
  reference pelvis' offset, rotation and velocities in the pelvis' heading frame and the joints' offsets.
- **Reward:** the G1 / LAFAN1 task's (`tasks/tracking.py`): kernels of the tracked bodies' positions (the reference
  re-anchored to the pelvis' horizontal position and heading), rotations, linear and angular velocities (widths 0.3 m,
  0.4 rad, 1 m/s, 3.14 rad/s) and, at half weight, the pelvis' world position and rotation (0.3 m, 0.4 rad); action-rate
  and soft joint-limit penalties.

    The tracked bodies are the G1's that the H1 has (no wrists): pelvis, hips, knees, ankles, torso, shoulders, elbows.

- **The policy's objective** has the reward's action-rate and soft joint-limit terms with both algorithms:
  `--action_rate_w` and `--joint_limit_w` are their weights as multiples of the task's, in SuperMimic's imagined reward
  (1 by default: the reward as it is) and in SuperTrack's loss (0 by default: no such term; with `--st_task_weights`,
  each at the task's reward weight per imagined step, as the tracked quantities' errors are; with `--st_terms g1`, at
  the reward's ratio to its tracking weights).

    The selected configurations have both at 1 for both algorithms. The simulated reward (the log's `sim_r`) and the
    evaluated one are the task's, as is SuperTrack's logged imagined reward; SuperMimic's (`imag_r`) is its objective's,
    with these weights.

- **Termination:** the library G1's (the pelvis' height 0.25 m off the reference's, or its tilt, the height of its z axis,
  0.8 off). `--term_pos d` adds the pelvis more than `d` m from the reference's (off by default).
- **Training episodes** (`sim/rigid/humanoid_sim.py`; options of `train_humanoid`, off by default, on in the selected
  configurations): the library G1's `--max_episode_steps 500` (10 s), its return-based start sampling over 1 s bins of
  the clips (`--bin_starts`, with BlinkMimic's per-step averaging of a bin's episodes) and its failure-focused share of
  starts (`--fail_reset 0.3`).

    The bins' returns are discounted with `--start_gamma` (0.99, the library G1's), the sampling's own option and the
    same for both algorithms.

    Not ported from the library's G1 training: its evaluation-guided resets (`--eprobe_*`), its domain randomization
    (friction, the torso's centre of mass, joint offsets), observation noise and history, and its policy's
    encoder-decoder.

The selected configurations (`ndm_gym/configs.py`, `h1-supertrack` and `h1-supermimic`) are the Go2 task's with the
options above and 16,000 iterations, the learning rate decaying over them.

Every option that is not an algorithm's own (the ones the trainer refuses for the other algorithm) has one value for
both: `--horizon 48` (the imagined window; the library G1's on LAFAN1 is 32 and the Go2's 16; the benchmark's rule "The
imagined window"), `--pi_batch 4096`, `--lr 8e-4`, HOI's optimizer options, `--action_noise 0.2`, `--start_gamma 0.99`
and `--action_rate_w 1 --joint_limit_w 1`.

The tuning ([results](../../benchmarks/h1_lafan1_tracking/results.md#tuning)) started from these with `--lr 4e-4`, Adam
and the Go2's values of each algorithm's own options.

Its shared stage, decided for both algorithms together, selected `--lr 8e-4` and HOI's optimizer options; its own stage
selected no change for SuperTrack (`--st_fail_w 2 --st_imag_noise 0.2 --st_reg 0.01`) and `--gamma 0.99 --bptt_decay
1.0` for SuperMimic (the Go2's are 0.95 and 0.95).

## Options kept for comparison

Each is off by default and not in the selected configurations. The results page gives the runs of `--gains`,
`--kd_scale`, `--foot`, `--ankle_effort_scale` and `--ref_ground`
([results](../../benchmarks/h1_lafan1_tracking/results.md#earlier-runs)) and of `--st_terms g1`
([results](../../benchmarks/h1_lafan1_tracking/results.md#diagnostics)); the other options have no reported run.

| option | what it changes | source |
|---|---|---|
| `--gains tracking` | stiffer, more damped servos (hips 200 / 5, knees 300 / 6, ankles 40 / 2, torso 300 / 6, shoulders and elbows 100 / 2) | the H1 gains of [HumanoidVerse](https://github.com/LeCAR-Lab/HumanoidVerse) (MIT) and [ProtoMotions](https://github.com/NVlabs/ProtoMotions) (values only) |
| `--kp_scale`, `--kd_scale` | the servos' stiffness and damping, times the robot's; the action scale stays that of the robot's stiffness (with `--gains` it follows the stiffness in use) | |
| `--foot menagerie` | the H1's foot collision as three capsules in place of the URDF's ankle mesh | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s `unitree_h1/h1.xml` (BSD-3-Clause) |
| `--ankle_effort_scale` | the ankles' effort limit, times the URDF's 40 N m: for diagnosis, not the robot's | |
| `--ref_ground clip`, `stance` | a height correction of the reference against the floor (one offset per clip; also a smooth lift where a supporting foot goes into the floor) | |
| `--reset_noise g1` | the library G1's uniform start perturbation in place of the Gaussian one | `ndm_gym/train.py` |
| `--goal_anchor reference` | the goal's pelvis offsets from the reference's pelvis (no drift feedback), as the library G1's goal | `ndm_gym/train.py` |
| `--st_terms g1`, `--st_balance_w` | SuperTrack with the library G1's loss terms, each calibrated to the same size; with `--action_rate_w` and `--joint_limit_w` the two penalty terms at the reward's ratio to its tracking weights, outside the calibration ([results](../../benchmarks/h1_lafan1_tracking/results.md#diagnostics)) | `ndm_gym/algos/supertrack.py` |
| `--utd`, `--wm_lr` | updates per collection step (1 / `utd` collection steps per iteration on average) and the world model's learning rate, as LAFAN1 training's | `ndm_gym/train.py` |
| `--accel_mean_velocity` | SuperTrack's world model advances the position with the control step's mean velocity | |

## Evaluation

`ndm_gym.evaluate_humanoid` is the quadruped evaluation ([its metrics](quadruped.md#evaluation-and-renders)) with the
humanoid's task and the errors of the library's G1 evaluation (`ndm_gym.evaluate`): MPJPE of the tracked bodies in the
world and about the pelvis, the pelvis' position and rotation, and the joints' mean absolute error.

- Every whole clip (the 34 selected ones: 2.2 to 4.6 minutes) is rolled out from its first frame with the training's
  Gaussian start perturbation, without exploration noise and without resets, `--num_envs` times per clip. A rollout
  fails when it meets the termination above, and the return counts nothing after a failure.

    The library's G1 benchmark (`ndm_gym/evaluate.py`) plays each clip once from its unperturbed first frame; the
    success rate here is over several perturbed starts per clip.

- `--push 1 2` adds the same rollouts with a horizontal velocity of that size (m/s) given to the pelvis every 2 s;
  `--open_loop` (and `reference_targets` in every `metrics.json`) uses the reference's joint positions as the targets
  with no policy.
- `--run <dir>` evaluates the last checkpoint and every kept one (`train_humanoid --keep_ckpts`) in one pass over the
  clips; `--clips` evaluates other clips than the checkpoint's (the benchmark's held-out clips); `--window_s` cuts the
  clips into windows for a fast scan (not the benchmark's whole-clip metrics).
- `--save_rollout` saves one rollout per clip from the unperturbed start; `benchmarks/h1_lafan1_tracking/motion.py`
  measures it beside the reference's same frames: the joints' jerk, the share of their velocity's power above 5 Hz, the
  steps at a joint limit and the feet's slip on the floor (the benchmark's motion check, the same for both algorithms).
- The benchmark uses 64 rollouts per clip for the last checkpoint and 4 per clip for every kept checkpoint (with the
  pushes, about 11 minutes for 34 clips and 32 kept checkpoints on an H200).

## Renders

`tools/render_humanoid.py` (`pip install -e '.[render]'`) renders one clip of a rollout saved with `--save_rollout` (one
rollout per clip from the unperturbed start), with the quadruped renderer's code and look: the simulated robot solid and
the retargeted reference laid over it as a translucent blue silhouette, as an animation in real time (`--out` ending in
`.webp`) or as a contact sheet of frames.

`--start` and `--seconds` pick a window of the clip.

```bash
python -m ndm_gym.evaluate_humanoid --ckpt logs/h1_sm/last.pt --clips walk1_subject1,run1_subject2 --out logs/h1_sm/render --num_envs 4 --save_rollout
MUJOCO_GL=egl python tools/render_humanoid.py --robot h1 --rollout logs/h1_sm/render/rollout.npz --clip run1_subject2 --start 59 --seconds 8 --out run.webp
```
