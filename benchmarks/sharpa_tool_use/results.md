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
