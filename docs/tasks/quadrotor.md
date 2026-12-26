# Quadrotor trajectory tracking

Contributed by [Zhengming Yu](https://github.com/Yzmblog) ([#7](https://github.com/Frank-ZY-Dou/ndm-gym/pull/7)).

A racing quadrotor tracks the motion-captured flights of
[Race Against the Machine](https://github.com/tii-racing/drone-racing-dataset) on MuJoCo-Warp: one rigid body of 870 g
commanded by a collective thrust and body rates at 100 Hz, an underactuated flying base without contacts, on the dataset's
ellipse, lemniscate and seven-gate race track, each flown by its controller (the autonomous flights) and by human pilots
(the piloted flights).

**SuperTrack has the lower position error and the shorter time to the target, SuperMimic the lower rotation error.**

| goal | configuration | ellipse | lemniscate | race track |
|---|---|---:|---:|---:|
| most accurate: position error, mm | `quadrotor-supertrack-accurate` | 3.06 | 1.89 | 1.98 |
| time to the target, not engineered: min | `quadrotor-supertrack-fast` | 0.38 | 0.32 | 0.36 |

`--config` of `train_quadrotor` takes the name, `--flight` the flight. Autonomous flights, seeds 0-2, A100 40GB SXM4. The target: a success
rate of 0.99 within 20 mm, held for 500 iterations, in every run.

Position: the error at the last of 6,000 iterations (13.1 to 18.1 min), over 256 perturbed starts of the whole flight.
Time: the trainer's own clock at the first checkpoint (every 50 iterations, 64 perturbed starts) from which the target holds
for 500 iterations, with warm compile caches.

## Results

| flight | top speed, m/s | length, s |
|---|---:|---:|
| **autonomous** | | |
| ellipse | 21.7 | 17.3 |
| lemniscate | 10.0 | 26.3 |
| race track | 21.2 | 41.5 |
| **piloted** | | |
| ellipse | 8.3 | 102.1 |
| lemniscate | 8.3 | 103.6 |
| race track | 19.3 | 42.0 |

### The autonomous flights

|  | SuperTrack | SuperMimic |
|---|---:|---:|
| **position error, mm&nbsp;↓** | | |
| ellipse | **3.06 ± 0.01** | 5.71 ± 0.15 |
| lemniscate | **1.89 ± 0.01** | 3.95 ± 0.09 |
| race track | **1.98 ± 0.01** | 4.08 ± 0.05 |
| **rotation error, deg&nbsp;↓** | | |
| ellipse | 2.10 | 1.94 |
| lemniscate | 3.25 | 3.17 |
| race track | 1.37 | 1.31 |
| **time to a success rate of 0.99 within 20 mm, held, min&nbsp;↓** | | |
| ellipse | 0.38 | 0.71 |
| lemniscate | 0.32 | 0.69 |
| race track | 0.36 | 0.67 |
| **success, %&nbsp;↑** | | |
| ellipse | 100.0 | 100.0 |
| lemniscate | 100.0 | 100.0 |
| race track | 100.0 | 100.0 |

Seeds 0, 1 and 2. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

With the reference's own command and no policy (open loop), the rollouts end after 1.5 s on each of the three, with the drone more than 1 m
from its reference.

### The piloted flights

|  | SuperTrack | SuperMimic |
|---|---:|---:|
| **position error, mm&nbsp;↓** | | |
| ellipse | **1.11 ± 0.01** | 4.48 ± 0.04 |
| lemniscate | **0.99 ± 0.00** | 4.00 ± 0.05 |
| race track | **2.75 ± 0.03** | 6.63 ± 0.06 |
| **the autonomous flights' policy, zero-shot: position error, mm&nbsp;↓** | | |
| ellipse | 4.74 | 11.05 |
| lemniscate | 4.08 | 10.85 |
| race track | 18.09 | 35.73 |
| **rotation error, deg&nbsp;↓** | | |
| ellipse | 2.77 | 2.62 |
| lemniscate | 2.40 | 2.28 |
| race track | 3.33 | 3.00 |
| **success, %&nbsp;↑** | | |
| ellipse | 100.0 | 100.0 |
| lemniscate | 100.0 | 100.0 |
| race track | 100.0 | 100.0 |

Position and rotation: the most accurate configurations; time: the fast ones. Reference's command, open loop: the same
rollouts with the reference's feedforward thrust and body rates and no policy.

**In short:** SuperTrack's configurations have the lower position error on all seven tasks and the shorter time to the
target on all three flights; SuperMimic's have the lower rotation error on all seven (1.31 to 3.17 against 1.37 to 3.33 deg).

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/quadrotor/grid.webp" alt="SuperTrack and SuperMimic on the ellipse, the lemniscate and the race track, flown by the dataset's controller and by its human pilots" width="100%"/></p>
<p align="center"><i>The three flights, autonomous and piloted (on the race track a professional pilot's, at 9 g), with SuperTrack and SuperMimic; seed 0, real time.<br>The flown reference in blue, the gates where the motion capture placed them, the drone's trail in orange (single animations below).</i></p>
<p align="center"><sub>Renders of policies tracking flights of Race Against the Machine (TII Racing; CC BY 4.0), with a model of its drone written from the paper's specification (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

<details markdown="1">
<summary>SuperTrack's three autonomous flights by themselves</summary>

| | |
|---|---|
| ![SuperTrack on the ellipse](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/quadrotor/ellipse.webp) | ![SuperTrack on the lemniscate](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/quadrotor/lemniscate.webp) |
| ![SuperTrack on the race track](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/quadrotor/race_track.webp) | |

SuperTrack's most accurate configuration (`quadrotor-supertrack-accurate`), the last checkpoint of seed 0 from the unperturbed
start, in real time, on the ellipse
(up to 21.7 m/s), the lemniscate and the race track; the flown reference in blue, the gates, the drone's trail in orange.

</details>

## What makes the difference

- **Why the imagined window matters:** a body rate moves the position only through the attitude and then the
  acceleration, so a correction pays off only some time later.

    Within the hand task's 16 steps (0.16 s here) it costs more rotation and velocity error than it gains: SuperTrack,
    which has no critic to count what follows its window, does not learn the task (no rollout succeeds), while
    SuperMimic's critic counts it and it learns (14.5 to 16.1 mm).

    The fast configurations imagine 64 steps (0.64 s), and the most accurate ones imagine 100 (1 s). A correction's effect on position keeps
    growing, and the longer window counts more of it. At the end of 6,000 iterations, using 100 steps lowers SuperTrack's error from 2.57 to
    2.51 mm and SuperMimic's from 5.66 to 5.05 mm (nine runs each), at about 1.4 times the training time.

- **Why no policy average when time counts:** `--pi_ema 0.995` evaluates an average of the policy's weights that trails
  the trained policy by about 200 updates, so the target is met that much later: SuperTrack holds it from iteration
  650-800 with the average and from 450-500 without (0.93 against 0.48 min, nine runs each); SuperMimic with it first
  meets it 200 to 250 iterations later (seed 0).

    At the end of 6,000 iterations it costs nothing (the two policies within 0.01 mm on average), and the most accurate
    configurations keep it.

- **Muon:** for SuperMimic it keeps the target once met: 0 of 9 runs lose it, against 5 of 9 with Adam (held from 0.86
  against 1.55 min). SuperTrack's time changes little with Adam in Muon's place (0.87 against 0.91 min, seed 0). Muon also
  lowers both algorithms' error at the end of 6,000 iterations (seed 0).
- **Why smaller batches when time counts:** an iteration is mostly the policy update through the imagined window, whose
  cost grows with the policy's batch.

    With batches of 1,024 SuperTrack runs 19.4 instead of 10.4 iterations/s, and SuperMimic with a policy batch of 2,048
    10.9 instead of 7.8, each needing about as many iterations to the target ([each
    option](../../benchmarks/quadrotor_racing_tracking/results.md#what-each-option-does)).

- **Selection:** both algorithms were tried with the same changes (for accuracy also two options of each algorithm's own)
  and chosen by the same rule: first on seed 0, then on seeds 0-2 of the three autonomous flights. The reported runs are
  those seeds' runs. The piloted flights and all 18 flights run the chosen configurations as they are.
- **Runs:** 2,048 worlds on one A100 40GB SXM4 per run; the last checkpoint plays 256 rollouts of the whole flight from
  perturbed starts, a rollout succeeding if the position stays within 1 m of the reference.

    Every rollout of every run succeeds. The reference's feedforward command alone, open loop, drifts 1 m from the reference after 1.3 to
    1.6 s ([results](../../benchmarks/quadrotor_racing_tracking/results.md#the-named-configurations-on-an-a100-40gb-sxm4)).

- **All flights, and the pilots':** one policy on all 18 autonomous flights tracks them to 2.31 ± 0.00 mm (SuperTrack)
  and 4.94 ± 0.12 mm (SuperMimic).

    The pilots' flights, 8 to 14 laps with a line of their own on every one (the race track a professional's at up to
    19.3 m/s and 9 g), are tracked with the same configurations; the policy of the 18 autonomous flights flies them
    without a termination, zero-shot, at 4.7 / 4.1 / 18.1 mm (SuperTrack) and 11.0 / 10.9 / 35.7 mm (SuperMimic) ([the
    tables](../../benchmarks/quadrotor_racing_tracking/results.md#the-most-accurate-configurations)).

- **The world model as the simulator:** at 4,096 worlds on one A100 40GB SXM4, the fused step in fp32 with the network
  as one kernel runs SuperTrack's acceleration model at 74.3 M world-steps/s, 22.8x MuJoCo Warp, and SuperMimic's
  increment model at 73.7 M, 22.6x; 34.2x / 34.1x at 1,024 worlds and 11.5x at 65,536.

    The kernel keeps each layer's activations on the chip; run layer by layer, at 65,536 worlds they outgrow the GPU's
    40 MB L2 cache (6.8x)
    ([results](../../benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)).

SuperMimic's error with a window of 16 steps appears on two pages with two ranges, from two sets of runs with the same options: 14.5 to 16.1
mm on the A100 40GB (above) and 12.6 to 16.9 mm on the H200 ([key findings](../findings.md)).

## Commands

```bash
pip install -e '.[hand]'                               # MuJoCo-Warp
python tools/download_drone_racing.py --set both       # Race Against the Machine's 18 autonomous and 18 piloted flights into data/drone_racing

# one flight: train (SuperTrack, then SuperMimic; the measured runs: --seed 0, 1 and 2), evaluate beside the reference's command flown open loop, render
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supertrack-accurate --log_dir logs/ellipse_st
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supermimic-accurate --log_dir logs/ellipse_sm
python -m ndm_gym.evaluate_quadrotor --ckpt logs/ellipse_st/last.pt --out logs/ellipse_st/evaluation
MUJOCO_GL=egl python tools/render_quadrotor.py --rollout logs/ellipse_st/evaluation/rollout_flight-01a-ellipse.npz --out ellipse_st.mp4

# a task and seed of the benchmark (benchmarks/quadrotor_racing_tracking/tasks.json: ellipse, lemniscate, race_track, all)
benchmarks/quadrotor_racing_tracking/run.sh ellipse 0         # train and evaluate one task and seed (SuperMimic's defaults)
benchmarks/quadrotor_racing_tracking/run.sh ellipse 0 logs/quad_st --config quadrotor-supertrack-accurate

# the time to the target: a fast configuration, then its checkpoints in order, the target held for 500 iterations
benchmarks/quadrotor_racing_tracking/run.sh ellipse 0 logs/quad_st_fast --config quadrotor-supertrack-fast
benchmarks/quadrotor_racing_tracking/time_to.sh logs/quad_st_fast/ellipse/seed_0 1500 500
```

`--flight` takes several flights for one policy on all of them. The benchmark's tasks are the first autonomous flight of
each track and the first piloted one (`benchmarks/quadrotor_racing_tracking/tasks.json`).

## The flights

A racing quadrotor tracks flown trajectories: the autonomous flights of [Race Against the
Machine](https://github.com/tii-racing/drone-racing-dataset) (Bosello et al., RA-L 2024; the data CC BY 4.0), a 5-inch
racing drone recorded by motion capture at 275 Hz on an ellipse, a lemniscate and a 3-D race track of seven gates, flown
by its controller (the autonomous flights, two or three smooth laps; the benchmark's at up to 21.7, 10.0 and 21.2 m/s)
and by human pilots (the piloted flights: the benchmark's 14 laps of the ellipse and 12 of the lemniscate at up to 8.3
m/s with a line of their own on every lap, and a professional pilot's 8 laps of the race track at up to 19.3 m/s and 9
g), on MuJoCo-Warp directly (no Isaac Lab; `ndm_gym/sim/rigid/quadrotor_sim.py`).

It is the library's flying embodiment: an underactuated rigid body without contacts, with fast dynamics and four
commands.

## The drone

No MJCF of the dataset's drone is published. `ndm_gym/robots/quadrotor.py` writes one from the paper's specification:
one rigid body of 870 g (with the battery), 215 mm between diagonal propellers, a thrust-to-weight ratio of 7.5.

Three things are not in the paper and are estimates: the inertia (2.9, 2.4 and 5.0 g m², of the size of a 5-inch racing
quadrotor's of this mass), a linear drag of 0.35 N s/m, and the rate controller's gains. `evaluate_quadrotor
--inertia_scale`, `--drag_scale` and `--mass_scale` fly a trained policy on a model with other values
([results](../../benchmarks/quadrotor_racing_tracking/results.md)).

The drone is commanded as its flight controller is, by a collective thrust and body rates (CTBR). The thrust is a force
along the body's z axis; each body rate is tracked by a proportional controller's torque about its axis, with time
constants of 20 ms (roll, pitch) and 50 ms (yaw) and the torque limited.

Both are MuJoCo actuators, so the rate loop runs at the physics rate (400 Hz) inside the simulator, and a policy's
command is held for a control step (100 Hz).

**How the model fits the data.** The force that the flights' accelerations need, against gravity and the model's drag,
lies along the motion-captured body z axis (the cosine's median is 1.000 on the three tasks' flights, its 5th percentile
0.987 or more) and stays below the model's largest thrust (at most 58.5 of 64.0 N, on the ellipse).

These flights are therefore flyable by the model; the professional pilot's race track needs up to 77 N at its peaks,
where the command is clamped ([the piloted
flights](../../benchmarks/quadrotor_racing_tracking/results.md#the-piloted-flights)). The results are tracking in
simulation; nothing is claimed about the real drone.

## Task

| | |
|---|---|
| reference | a flight's part above 0.5 m (its hover, its laps, its hover): the motion-captured poses smoothed with a Gaussian of 12 ms and resampled at 100 Hz; velocities by central differences |
| state | position, rotation, linear velocity (world) and body rates (13 numbers: MuJoCo's qpos and qvel of the free joint) |
| action | four offsets in [-1, 1] about the reference's feedforward command: 17 N of thrust, 6 rad/s of roll and pitch rate, 3 rad/s of yaw rate |
| feedforward | the thrust along the reference's body z that gives its acceleration against gravity and drag; its body rates |
| observation | the world's up axis and the linear velocity in the body's frame, the body rates, the previous action |
| goal | 5 reference frames 1, 6, 11, 16 and 21 control steps ahead (`--goal_frames`, `--goal_stride`), about the state in the body's frame: the position's offset, the relative rotation, the reference's velocity |
| reward | tracking kernels on position (0.3 m), rotation (0.5 rad), linear velocity (2 m/s) and body rates (4 rad/s), with weights 2, 1, 0.5 and 0.25; an action-rate penalty |
| termination | the position more than 1 m from its reference |
| episode | from a random frame of the reference, at its state with noise (0.1 m, 0.1 rad, 0.3 m/s, 0.5 rad/s), for at most 5 s (`--episode`) |

Everything is an analytic function of the state and the reference frame (`ndm_gym/tasks/quadrotor_tracking.py`), so the
simulator's transitions and the world model's imagined rollouts share it. The policy's inputs and the world model's are in
the body's frame: they do not depend on the position or the heading.

## Method

Both algorithms fit an MLP world model of the rigid body (`ndm_gym/worldmodels/quadrotor.py`: 13 inputs, the up axis and
the linear velocity in the body's frame, the body rates and the command) on 8-step windows of simulator transitions and
train the policy through imagined rollouts of the frozen world model from replayed states
(`ndm_gym/algos/quadrotor_algos.py`).

Training takes `ndm_gym.train`'s arguments with its own defaults (`ndm_gym.train_quadrotor.QUAD_DEFAULTS`, the hand
task's); those it does not implement are refused.

[SuperTrack](../algorithms/supertrack.md) (`--algo supertrack`): the world model predicts the linear acceleration in the
body's frame and the body rates' derivative, integrated over a control step in closed form for the simulator's four
substeps.

The policy minimizes the L1 errors of the position, the rotation, the linear velocity and the body rates over the
imagined window, plus a failure penalty on the task's soft termination (`--st_fail_w`) and a regularizer on the actions;
no reward, no critic.

`--st_task_weights`: each term weighs the reward's weight over its kernel's width, in place of the calibration that
weighs every term 1 at the first update.

[SuperMimic](../algorithms/supermimic.md) (the default): the world model predicts the increments of the state in the body's
frame; the policy maximizes the imagined tracking return with a soft survival weight and a critic beyond the horizon.

**The imagined window.** A body rate changes the position only through the attitude and the acceleration: over a window
of length t its effect on the position grows as t cubed.

SuperTrack, which has no critic, needs a window long enough for a position error to be worth correcting (`--horizon 64`,
0.64 s); with the hand task's 16 steps its position error does not fall. The most accurate configurations of both
algorithms imagine 100 steps (1 s, [why](#configurations)).

With the calibrated weights the body rates' term, whose first error is small, weighs much and holds the policy at the
feedforward command; the task's weights do not ([results](../../benchmarks/quadrotor_racing_tracking/results.md)).

## Systems options

The hand task's (`ndm_gym/algos/hand_fast.py`, [their table](hand.md#systems-options)), off by default: `--fused_adam`,
`--reset_masked`, `--no_sync`, `--collect_graph`, `--update_graphs`. `--compile_eager` is refused: the collection step
has no forward kinematics to compile.

`QUAD_PROFILE=1` prints, with every log row, the time of the collection step, the world-model updates and the policy
update.

The same module's optimizer options change what is trained and which policy is evaluated: `--pi_opt muon`, `--wm_opt
muon`, `--pi_ema`, `--pi_lr_mult` with its ramp. Both algorithms take them.

The most accurate configurations of both have HOI's set; the fast ones have Muon for both networks without the policy
average, SuperTrack's also with the policy's doubled learning rate and its ramp ([why](#configurations)).

## Configurations

The named configurations (`train_quadrotor --config NAME`, add `--flight`), seeds 0-2 on one A100 40GB SXM4 per run
([results](../../benchmarks/quadrotor_racing_tracking/results.md#the-named-configurations-on-an-a100-40gb-sxm4)):

- **Most accurate:** `quadrotor-supertrack-accurate`, `quadrotor-supermimic-accurate`, each at a success rate of 100 %.
- **Time to the target, not engineered:** `quadrotor-supertrack-fast`, `quadrotor-supermimic-fast`.

Their results appear [above](#results), and what each option changes appears under [What makes the difference](#what-makes-the-difference).

## Evaluation and videos

`ndm_gym.evaluate_quadrotor` rolls the policy out over each whole flight without resets and without exploration noise:
once from the unperturbed first frame (saved for rendering, beside the same start under the reference's command and the
flight's gates), and from `--num_envs` perturbed starts, and as many with the reference's feedforward command alone in
the policy's place (open loop).

A rollout succeeds if it never terminates. The errors are means over the frames of the rollouts that succeed, the
largest position error is taken after the flight's first second (the perturbed start); `flown_s` is the mean time in the
air. `--flight` evaluates on other flights than the checkpoint's.

`tools/render_quadrotor.py` renders a saved rollout under the sky and over the checker floor of
`tools/render_musclevae.py` (`--look noir`: the dark stage of `tools/render_hand.py`; `--look studio`:
`tools/render.py`'s light one): the simulated drone solid with its trail of the last 0.7 s in orange, the flown
reference a translucent blue drone with its path through the arena, the flight's gates where the dataset's motion
capture placed them (their openings' edges), a camera behind the reference's direction of flight (`--view follow`: from
a fixed side; `--view arena`: the whole path in view), the NDM Gym mark; at 1920x1080 and 60 fps, in real time.

`--hud` adds the simulated drone's speed, its distance from the reference and a map of the path from above. `--source
reference_command` renders the same start under the reference's command, open loop.

No mesh of the dataset's drone is published: the renderer builds one after it from the paper's specification, a carbon
H-frame with the battery, the camera and the antenna, and 5.1-inch tri-blade propellers of its own making (the shape of
the T-Motor T5147 it flies, in size) that turn as it flies.

The drones are drawn 1.5 times their size; a dark disc on the floor stands for the drone's shadow.

The grid under Clips (`tools/make_grid.py`, the command in its docstring) joins the 30-fps previews of twelve such renders of 9 s, one lap
of each flight from a second after it reaches 3 m/s (the piloted flights use `--path_seconds 2`, since a pilot's dozen laps drawn whole are
a tangle). The animations below are the `--preview` of the same 9 s of each task's autonomous flight (960 pixels wide, 30 fps).

Tasks and results: [`benchmarks/quadrotor_racing_tracking`](../../benchmarks/quadrotor_racing_tracking/results.md).
