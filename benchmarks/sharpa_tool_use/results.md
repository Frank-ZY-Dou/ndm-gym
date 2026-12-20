# Results so far

## Stage 1: the scene's step time

The scene is `build_scene.py`'s claw hammer scene, from SimToolReal at commit `313d5aea`. It has 36 position coordinates,
29 actuators and 42 collision geoms. `step_time.py` times one 60 Hz control step: its physics substeps, replayed as one
CUDA graph. Each run has 600 timed control steps after 60 warm-up steps. The robot's targets are the home pose plus up to
0.3 rad, redrawn every 30 steps. Every world stayed finite.

The runs used one NVIDIA B200 (driver 580.95.05), MuJoCo 3.15.0, MuJoCo-Warp with Warp 1.17.0, and torch 2.15.0+cu132.
Slurm job 12443852.

| physics step | substeps | worlds | ms per control step | world control steps per s |
|---|---|---|---|---|
| 1/240 s | 4 | 1,024 | 19.2 | 53,300 |
| 1/240 s | 4 | 4,096 | 29.2 | 140,100 |
| 1/240 s | 4 | 16,384 | 74.6 | 219,800 |
| 1/480 s | 8 | 1,024 | 36.2 | 28,300 |
| 1/480 s | 8 | 4,096 | 54.7 | 74,900 |
| 1/480 s | 8 | 16,384 | 137.0 | 119,600 |

Halving the physics step roughly doubles the cost, as expected. Whether 1/240 s is fine enough for the strike forces is
stage 2's timestep check.

## The training environment on the B200

The study trains with torch 2.11.0+cu130, the version Isaac Lab's lock pins for drivers 580 and newer (`scripts/setup.sh`),
with MuJoCo and MuJoCo-Warp 3.15.0 and Warp 1.17.0. Without Isaac Lab, the fast suite (`pytest -m "not slow"`) on one B200
passes every hand test (`tests/test_hand_*`). The failures that remain are outside the hand pipeline:

- the fused RigidFormer Triton kernels, which ask for more shared or tensor memory than the B200 has;
- the tests that need Isaac Lab;
- a few compiled-path comparisons of the G1 trainer.

With torch 2.15.0+cu132, 12 hand tests fail, and CUDA-graph capture in the hand trainer fails with "operation would make
the legacy stream depend on a capturing blocking stream". Slurm jobs 12447962 (2.11) and 12445037 (2.15).

## Stage 1: SimToolReal's released policy in the scene

SimToolReal's released policy (`pretrained_policy.zip` from `download.cs.stanford.edu/juno/simtoolreal/`, SHA-256
`59f5a39bac2d5e0032f70d35fda686fe18ea42362cb9385f3ae7c44eedd3cd1e`) is scored on DexToolBench's four hammer tasks in two
simulators:

- **Isaac Sim**, SimToolReal's own environment (Isaac Sim 5.1, Isaac Lab 2.3.2, 1/120 s physics with two substeps per
  control step), through `simtoolreal/isaacsim_policy_check.py`, which keeps DexToolBench's Isaac Sim evaluation
  (`dextoolbench/eval_isaacsim.py`) unchanged and only sets each episode's start;
- **MuJoCo**, the study's scene from `build_scene.py --table plain` at a 1/240 s step, stepped on the CPU through
  `simtoolreal/mujoco_policy_check.py`, which uses SimToolReal's own player, observation and joint targets.

Both follow DexToolBench's evaluation: the table without the nail, the tool's start raised by 0.03 m, no randomization or
delays, a goal reached within 0.01 m × 1.5 for one control step. Each task runs 10 episodes, the first from the task's
start pose and the other nine with the tool's start shifted by up to 1 cm in x and y (uniform, seed 0). The two simulators
use the same 10 starts. Mean percentage of goals reached, and the episodes that reached every goal:

| tool | task | goals | Isaac Sim | MuJoCo |
|---|---|---|---|---|
| claw hammer | swing_down | 37 | 100.0 (10/10) | 100.0 (10/10) |
| claw hammer | swing_side | 40 | 100.0 (10/10) | 100.0 (10/10) |
| mallet | swing_down | 36 | 100.0 (10/10) | 72.5 (7/10) |
| mallet | swing_side | 32 | 85.6 (8/10) | 92.8 (9/10) |
| mean of the four | | | 96.4 | 91.3 |

DexToolBench's unmodified `eval_isaacsim.py` gives the same Isaac Sim score on `claw_hammer/swing_down`: 100.0 (10/10)
from the start pose. Its episodes vary in length (8.9 s to 9.7 s) although their starts are the same, as Isaac Sim's
physics on the GPU is not deterministic; MuJoCo's on the CPU is.

The claw hammer scores the same in both. The mallet's failures fall on different starts in the two simulators: in MuJoCo,
three of swing_down's episodes drop the tool; in Isaac Sim, two of swing_side's end early. Over the 40 episodes, Isaac
Sim reaches every goal in 38 and MuJoCo in 36. The scene is close enough to SimToolReal's to train and score the study's
conditions in; the mallet's swing_down is the task to watch.

### The physics step

Before the evaluation's table and start height were matched, the same policy was run on the table with the nail and with
the tool's start not raised, at three physics steps. Ten episodes per cell, the same starts as above:

| tool | task | 1/240 s | 1/300 s | 1/600 s |
|---|---|---|---|---|
| claw hammer | swing_down | 100.0 (10/10) | 90.0 (9/10) | 90.0 (9/10) |
| claw hammer | swing_side | 94.0 (8/10) | 100.0 (10/10) | 100.0 (10/10) |
| mallet | swing_down | 71.1 (7/10) | 90.0 (9/10) | 92.5 (9/10) |
| mallet | swing_side | 80.0 (8/10) | 84.7 (8/10) | 70.0 (7/10) |
| mean of the four | | 86.3 | 91.2 | 88.1 |

The failed episodes are falls and goal timeouts, spread over the three steps: no step is better on every task, so the
policy's score does not choose the step. Whether 1/240 s measures the strikes' forces well enough is stage 2's check.

## Stage 2: the strike measure

### The strike nail

`swing_down`'s head dips to one spot again and again. `build_scene.py --table strike` stands SimToolReal's 3 × 3 cm nail
block there, its top at the head's deepest point:

| tool | strike goals | nail centre (x, y) | nail top above the table | SimToolReal's nail |
|---|---|---|---|---|
| claw hammer | 22, 27, 33 | (−0.210, 0.046) m | 6.8 cm | (−0.16, 0.06) m, 5.5 cm |
| mallet | 22, 29 | (−0.241, 0.019) m | 5.8 cm | same |

With the tool placed at the goal poses, the head touches the nail at the deepest strike goal (gap 0.0 cm) and comes
within 0.8 cm of it at the others; no goal pose sinks the tool into it.

### Scripted strikes

`scripted_strike.py` sends the tool alone straight down onto the nail from its deepest strike goal, without gravity or
the robot, at four speeds and two physics steps. The strike's impulse (its first two control steps of contact), and that
impulse as a fraction of the tool's momentum `m v`:

| tool | speed | 1/240 s | 1/480 s | `J / m v` |
|---|---|---|---|---|
| claw hammer | 0.25 m/s | 0.0090 N·s | 0.0091 N·s | 0.75 |
| claw hammer | 0.5 m/s | 0.0176 N·s | 0.0173 N·s | 0.73 |
| claw hammer | 1 m/s | 0.0360 N·s | 0.0355 N·s | 0.75 |
| claw hammer | 2 m/s | 0.0689 N·s | 0.0693 N·s | 0.72 |
| mallet | 0.25 m/s | 0.0387 N·s | 0.0389 N·s | 0.46 |
| mallet | 0.5 m/s | 0.0743 N·s | 0.0734 N·s | 0.45 |
| mallet | 1 m/s | 0.149 N·s | 0.145 N·s | 0.44 |
| mallet | 2 m/s | 0.274 N·s | 0.272 N·s | 0.41 |

The impulse grows with the speed and changes by at most 3% when the physics step is halved. The two-step window holds 95%
to 100% of the contact's whole impulse. A free tool, struck at its head, turns as it stops and delivers less than its
momentum: 0.75 of it for the claw hammer, 0.45 for the longer mallet. With `J_min` at the tool's mass times 1 m/s
(0.048 N·s and 0.333 N·s), a free claw hammer reaches it at about 1.4 m/s and a free mallet at about 2.4 m/s; a tool held
by the hand, with the hand and the arm behind it, reaches it slower.

### Held strikes

`simtoolreal/held_strike.py` lets SimToolReal's released policy grasp the tool and carry it along `swing_down` to three
goals before the first strike goal. A script then drives the arm, the policy still driving the fingers: a wind-up of 0,
15 or 30 control steps raising the head, then the head's striking point driven at the nail as fast as the action allows.
Six strikes per tool and arm setting (three wind-ups, at 1/240 s and 1/480 s). The arm's moving average is SimToolReal's
0.1, or the study's 1.0:

| tool | arm moving average | speed at the nail | impulse / `J_min` | strikes that count | tool held after |
|---|---|---|---|---|---|
| claw hammer | 0.1 | 0.16 to 0.22 m/s | 2.1 to 4.9 | 0 / 6 | 6 / 6 |
| claw hammer | 1.0 | 1.19 to 2.61 m/s | 4.1 to 35.9 | 6 / 6 | 6 / 6 |
| mallet | 0.1 | 0.11 to 0.27 m/s | 0.3 to 1.1 | 0 / 6 | 6 / 6 |
| mallet | 1.0 | 0.70 to 2.57 m/s | 1.2 to 6.5 | 5 / 6 | 6 / 6 |

A strike counts at 1 m/s (`v_min`) and `J_min`. With SimToolReal's 0.1, an arm target moves at most 0.15 rad/s, and the
head meets the nail below 0.3 m/s, wind-up or not. The arm still presses the slow head into the nail through the grasp:
the claw hammer's impulse is 2 to 5 times `J_min`, 10 to 24 times its own momentum. The impulse alone would count that
push as a strike; the speed does not. With 1.0, the arm's targets move at up to 1.5 rad/s, the head meets the nail at 0.7
to 2.6 m/s, 11 of the 12 strikes count, and the hand holds the tool after every one. The held impulses vary much more
than the free tool's, from strike to strike and between the physics steps, since the arm's push through the grasp adds to
them; the runs at the two steps are not the same motion, as the policy's carry differs between them.

### The released policy on the strike nail

SimToolReal's released policy, run on `swing_down` in the strike scenes as in stage 1 (10 episodes, the same starts):

| tool | physics step | goals reached | strikes | strike goals struck |
|---|---|---|---|---|
| claw hammer | 1/240 s | 100.0 (10/10) | 0 | 0 / 30 |
| claw hammer | 1/480 s | 100.0 (10/10) | 0 | 0 / 30 |
| mallet | 1/240 s | 72.5 (7/10) | 0 | 0 / 14 |
| mallet | 1/480 s | 100.0 (10/10) | 0 | 0 / 20 |

The policy reaches the goals and never touches the nail: in the claw hammer's first episode, the tool comes no closer than
9 mm to it. The goal tolerance, 1.5 cm on the keypoints, lets a policy pass over the strike goals above the nail, and
nothing in SimToolReal's reward asks for contact. With the strike goals gated by the strike rule, its goal fraction would fall to
62.2% (claw hammer) and 47.2% to 63.9% (mallet), the goals up to the first strike goal. The force requirement is what
makes the task a strike.

## Stage 4: Saw and Cut, first check

`scripted_strokes.py` checks the scenes from `build_scene.py --table work` and their goals from `blade_tools.py`:

- **Start.** Each tool is dropped from 3 cm above its start pose beside the robot at its home pose. It settles within
  6 mm and 2.5° of the start pose. The robot does not touch the workpiece.
- **Goals.** On all 97 goals on the cut line, the edge touches the workpiece. At no goal does the tool go into the
  workpiece or the table.
- **Strokes.** The tool alone, with the robot made non-colliding, is driven through the goals at 0.25 m/s by a
  critically damped wrench, at 5 Hz in position and 10 Hz in rotation. On the cut line it is pressed down above the
  cut line's centre. There is no resistance or cut depth yet: this is the contact alone.

Mean over the strokes:

| tool | press | normal force | friction along the stroke | stroke speed | edge below the cut line, at most |
|---|---|---|---|---|---|
| saw | 2 N | 2.02 N | 0.61 N | 0.24 m/s | 0.8 mm |
| saw | 5 N | 5.01 N | 1.48 N | 0.24 m/s | 0.9 mm |
| saw | 10 N | 9.92 N | 2.93 N | 0.22 m/s | 1.8 mm |
| knife | 2 N | 1.99 N | 0.59 N | 0.24 m/s | 1.4 mm |
| knife | 5 N | 4.92 N | 1.42 N | 0.22 m/s | 1.8 mm |
| knife | 10 N | 9.84 N | 2.64 N | 0.18 m/s | 4.4 mm |

The normal force matches the press within 2%, and friction stays at or below the workpieces' 0.3 times the normal
force. Getting there took three changes to the first design:

- **The press's point.** Pressed at its centre of mass, which lies toward the handle, the knife turned about its single
  contact with the cucumber and dropped 2 to 3 cm. It is now pressed above the cut line.
- **The edge capsule.** With the blade's thin box as the edge, the edge sank further into the drywall than the blade's
  half thickness. Where the saw runs past the panel's end, MuJoCo then pushed it out through the end face, along the
  stroke: friction read 0.65 times the normal force. A 2 mm capsule as the edge keeps the contact on its round surface.
- **The drywall's top stays flat.** A round top (a capsule along the cut line) let the blade roll off it sideways.

Saw's handle loop also starts at the blade's mid-height, so that its lower bar clears the drywall at the forward
stroke's end. Without the robot pressing a tool over the cut, the press here stands in for the hand's. `F_min` and
`k_res` are still to be set from these strokes.
