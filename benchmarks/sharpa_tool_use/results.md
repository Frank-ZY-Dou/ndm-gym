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

`simtoolreal/mujoco_policy_check.py` runs SimToolReal's released policy (`pretrained_policy.zip` from
`download.cs.stanford.edu/juno/simtoolreal/`, SHA-256 `59f5a39bac2d5e0032f70d35fda686fe18ea42362cb9385f3ae7c44eedd3cd1e`)
in the study's scene, through SimToolReal's own player, observation and joint targets. Only the physics is the study's,
stepped by MuJoCo on the CPU. The episode follows DexToolBench's Isaac Sim evaluation, with no randomization; the score
is the percentage of the task's goals reached.

From the task's start pose (one episode, as the policy and the physics are deterministic):

| tool | task | goals | 1/240 s | 1/300 s | 1/360 s | 1/600 s |
|---|---|---|---|---|---|---|
| claw hammer | swing_down | 37 | 100 | | | 100 |
| claw hammer | swing_side | 40 | 100 | | | 100 |
| mallet | swing_down | 36 | 0 (falls before the first goal) | 100 | 100 | 100 |
| mallet | swing_side | 32 | 100 | | | 100 |

Ten episodes per cell: the first from the start pose, the other nine with the tool's start shifted by up to 1 cm in x
and y (uniform, seed 0). Mean percentage of goals reached, and episodes that reached every goal:

| tool | task | 1/240 s | 1/300 s | 1/600 s |
|---|---|---|---|---|
| claw hammer | swing_down | 100.0 (10/10) | 90.0 (9/10) | 90.0 (9/10) |
| claw hammer | swing_side | 94.0 (8/10) | 100.0 (10/10) | 100.0 (10/10) |
| mallet | swing_down | 71.1 (7/10) | 90.0 (9/10) | 92.5 (9/10) |
| mallet | swing_side | 80.0 (8/10) | 84.7 (8/10) | 70.0 (7/10) |
| mean of the four | | 86.3 | 91.2 | 88.1 |

The failed episodes are falls and goal timeouts, spread over the three physics steps: no step is better on every task.
The mallet's fall from the start pose at 1/240 s is one of those failures, not a failure of every start. Isaac Sim's
score of the same policy on the same starts is still to be measured.
