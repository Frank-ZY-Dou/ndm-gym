# Results

## Stage 1: the scene's step time

The scene is `build_scene.py`'s claw hammer scene, from SimToolReal at commit `313d5aea`. It has 36 position coordinates,
29 actuators and 42 collision geoms. `step_time.py` times one 60 Hz control step: its physics substeps, replayed as one
CUDA graph. Each run has 600 timed control steps after 60 warm-up steps. The robot's targets are the home pose plus up to
0.3 rad, redrawn every 30 steps. Every world stayed finite.

The runs used one NVIDIA B200, MuJoCo 3.15.0, MuJoCo-Warp with Warp 1.17.0, and torch 2.15.0+cu132.

| physics step | substeps | worlds | ms per control step | world control steps per s |
|---|---|---|---|---|
| 1/240 s | 4 | 1,024 | 19.2 | 53,300 |
| 1/240 s | 4 | 4,096 | 29.2 | 140,100 |
| 1/240 s | 4 | 16,384 | 74.6 | 219,800 |
| 1/480 s | 8 | 1,024 | 36.2 | 28,300 |
| 1/480 s | 8 | 4,096 | 54.7 | 74,900 |
| 1/480 s | 8 | 16,384 | 137.0 | 119,600 |

Halving the physics step roughly doubles the cost. Stage 2 checks the strike's impulse at 1/240 s and 1/480 s.

## The training environment on the B200

The study trains with torch 2.11.0+cu130, the version that Isaac Lab's lock (`scripts/setup.sh`) pins for this GPU's CUDA,
with MuJoCo and MuJoCo-Warp 3.15.0 and Warp 1.17.0. Without Isaac Lab, the fast suite (`pytest -m "not slow"`) on one B200
passes every hand test (`tests/test_hand_*`). The failures that remain are outside the hand pipeline:

- the fused RigidFormer Triton kernels, which ask for more shared or tensor memory than the B200 has;
- the tests that need Isaac Lab;
- a few compiled-path comparisons of the G1 trainer.

With torch 2.15.0+cu132, 12 hand tests fail, and CUDA-graph capture in the hand trainer fails with "operation would make
the legacy stream depend on a capturing blocking stream".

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
three of swing_down's episodes drop the tool; in Isaac Sim, two of swing_side's end early.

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
policy's score does not choose the step.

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
| claw hammer | 0.1 | 0.14 to 0.19 m/s | 2.1 to 4.9 | 0 / 6 | 6 / 6 |
| claw hammer | 1.0 | 0.96 to 2.34 m/s | 4.1 to 35.9 | 5 / 6 | 6 / 6 |
| mallet | 0.1 | 0.10 to 0.21 m/s | 0.3 to 1.1 | 0 / 6 | 6 / 6 |
| mallet | 1.0 | 0.61 to 2.09 m/s | 1.2 to 6.5 | 5 / 6 | 6 / 6 |

A strike counts at 1 m/s (`v_min`) and `J_min`. With SimToolReal's 0.1, an arm target moves at most 0.15 rad/s, and the
head meets the nail below 0.3 m/s, wind-up or not. The arm still presses the slow head into the nail through the grasp:
the claw hammer's impulse is 2 to 5 times `J_min`, 12 to 30 times its own momentum. The impulse alone would count that
push as a strike; the speed does not. With 1.0, the arm's targets move at up to 1.5 rad/s, the head meets the nail at 0.6
to 2.3 m/s, 10 of the 12 strikes count (the two that do not, at 0.96 and 0.61 m/s), and the hand holds the tool after every one. The held impulses vary much more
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

## Stage 3: SuperTrack and SuperMimic on the hammer tasks

### At 41M simulator steps, both methods

Each run trains one policy on one task: `ndm_gym.train_sharpa` with 2,048 worlds, 20,000 iterations (41.0M simulator
steps, the replay's warmup included), the learning rate decayed over the 20,000 iterations, and seed 0. The tolerance
follows SimToolReal's curriculum: it starts at 7.5 cm and shrinks by 0.9 every 3,000 iterations at the most, when the
episodes reach 3 goals on average. `swing_down` trains on the strike table, with and without `--strike`. `swing_side`
trains on the table without the nail. The `--strike` runs are repeats, trained after the strike rules were corrected (the
first ones are under [Runs not in the comparison](#runs-not-in-the-comparison)). They ran, and were scored, on one NVIDIA
L40S each, with torch 2.11.0+cu128 and Warp 1.17.0 built for CUDA 12; the other runs on a 45 GB MIG slice of an NVIDIA
B200 each. The two methods have the same runs: one of each per row below, and no other run in the comparison.

The last checkpoint (iteration 20,000) is scored with `ndm_gym.evaluate_sharpa`. This is DexToolBench's protocol: the table
without the nail, and 10 episodes, the first from the task's start pose and nine with the tool's start shifted by up to
1 cm. A goal counts within 1 cm × 1.5. The same 10 episodes are also scored at one looser tolerance for every run,
4.5 cm, where a tool that nobody touches reaches no goal. With no policy (`evaluate_sharpa --untouched`: the robot holds
its start targets, and the tool settles on the table), the 10 episodes reach none at 4.5 cm on any of the four tasks; at
the curriculum's 6.8 and 7.5 cm they reach the first goal, or on the mallet's `swing_side` at 7.5 cm the first two: 2.5
to 4.7% of a task's goals. `swing_down`'s runs are scored on the strike table too, with each strike
required (the [measures](README.md#measures)).

| tool | task | SuperTrack, 1 cm | SuperMimic, 1 cm | SuperTrack, 4.5 cm | SuperMimic, 4.5 cm |
|---|---|---:|---:|---:|---:|
| claw hammer | `swing_down` | 0.0 | 0.0 | 7.0 | 0.0 |
| claw hammer | `swing_down`, `--strike` | 0.0 | 0.0 | 0.0, 0 / 30 struck | 0.0, 0 / 30 struck |
| claw hammer | `swing_side` | 0.0 | 0.0 | 0.0 | 0.0 |
| mallet | `swing_down` | 0.0 | 0.0 | 0.0 | 0.3 |
| mallet | `swing_down`, `--strike` | 0.0 | 0.0 | 0.0, 0 / 20 struck | 3.1, 0 / 20 struck |
| mallet | `swing_side` | 0.0 | 0.0 | 0.0 | 2.2 |

Mean percentage of goals reached over the 10 episodes; for `--strike`, on the strike table, also the goal fraction with
each strike required and the strike goals struck. These strike measures come from the same episodes for every policy,
in which the goals advance without the gate. At 4.5 cm on the strike table, three of the four `--strike` policies reach no
goal in any of the ten episodes. The fourth, SuperMimic's on the mallet, reaches 11 of 360 goals: the first in all ten
episodes, and the second in one. No episode gets as far as a strike goal, so none is struck, with the gate on or off, and
the goal fractions with each strike required are the same. On the table without the nail, the same three policies reach
no goal, and SuperMimic's on the mallet 3.3% (12 of 360).

SuperTrack's claw hammer `swing_down` policy, trained without `--strike`, reaches 7.0% at 4.5 cm: 26 of 370 goals, in
three of the ten episodes (10, 5 and 11 goals).

The training logs show where the runs stand, over iterations 19,001 to 20,000:

| tool | task | SuperTrack: lifted | SuperMimic: lifted | SuperTrack: goals | SuperMimic: goals |
|---|---|---:|---:|---:|---:|
| claw hammer | `swing_down` | 17% | 4% | 6.4% (4.9 cm) | 0.4% (7.5 cm) |
| claw hammer | `swing_down`, `--strike` | 14% | 31% | 1.8% (5.5 cm) | 0.5% (7.5 cm) |
| claw hammer | `swing_side` | 2% | 31% | 0.2% (7.5 cm) | 1.2% (7.5 cm) |
| mallet | `swing_down` | 0% | 89% | 0.1% (7.5 cm) | 2.5% (6.8 cm) |
| mallet | `swing_down`, `--strike` | 0% | 16% | 0.2% (7.5 cm) | 3.4% (7.5 cm) |
| mallet | `swing_side` | 2% | 95% | 0.4% (7.5 cm) | 30.5% (4.4 cm) |

"Lifted" is the fraction of ended episodes in which the tool rose 10 cm above its start; "goals" is the mean fraction of
the task's goals that an ended episode reached, at the tolerance of the time.

The repeated `--strike` runs do not all end where the first ones did. SuperMimic's first mallet run lifted the mallet in
100% of the episodes over these iterations and reached 74.6% of the goals (4.0 cm). The repeat also lifted it in 95 to
100% of them from iteration 6,001 to 16,000, but reached at most 6.8% of the goals over any 1,000 iterations, never shrank
its tolerance, and then lost the lift: 60% up to iteration 17,000, 16% at the end. On the claw hammer, SuperMimic lifts
more often than the first run (31% against 6%) with about as few goals (0.5% against 0.2%, both at 7.5 cm), and SuperTrack
reaches 1.8% (5.5 cm) against 3.2% (6.8 cm). SuperTrack's mallet run again lifts nothing. The strike rules, the GPU and
the CUDA build all changed between the two sets, and each has one seed, so these runs do not show which of them, or
chance, made the difference.

The runs without `--strike` took 1.4 to 1.6 h (SuperTrack) and 3.6 to 4.5 h (SuperMimic) on the MIG slice, which shared
its GPU with other jobs. The `--strike` runs took 1.5 and 1.7 h (SuperTrack) and 6.3 and 6.6 h (SuperMimic) on an L40S. The
two sets of times are not comparable with each other, nor with the repository's.

### Runs not in the comparison

Every other training run of this stage, each with one seed (0) and the settings above unless named. SuperTrack has none
of them, so they are not compared; the longer and the resumed runs wait until both methods have them.

- **The first `--strike` runs** (four, 41M steps). They were trained before the two strike rules above were the
  evaluation's: SuperTrack's impulse error took every step's impulse near the nail, and training counted a strike that
  starts on the step reaching the goal before. At their training tolerance: claw hammer 2.7% (6.8 cm, SuperTrack) and
  3.0% (7.5 cm, SuperMimic), no strike goal struck; mallet 2.8% (7.5 cm, SuperTrack), no strike goal struck, and 89.4%
  (4.0 cm, SuperMimic), 10 of 20 struck (11 of 20 with the gate on). None reaches a goal within 1 cm.
- **SuperMimic resumed** (two, the first mallet `--strike` run and mallet `swing_side`). Both peak before the end: 99.6%
  and 91.2% of the goals at 5.5 cm, in the 1,000 iterations up to 12,000; their goal fractions then fall as the tolerance
  shrinks. Resumed from iteration 20,000 with the learning rate held, they fell to 0.9% (2.6 cm) and 0.0% (2.9 cm) and
  were stopped at iterations 40,100 and 44,700.
- **SuperMimic to 133M steps, on the mallet** (two, the 70% curriculum), below.
- **The drop rule** (one, mallet `swing_side`, the 70% curriculum, to 65,000 iterations). With `--drop_margin 0.03`, a
  lifted tool back within 3 cm of its start height ended a training episode. Its goal fraction fell from 65.8% (7.5 cm)
  over iterations 9,001 to 10,000 to 0.2% (6.1 cm) at the end, and it lifted the mallet in 11% of the episodes against
  about 90% without the rule. The rule was reverted.
- **SuperMimic before the reward's clip** (two, claw hammer `swing_down` and `swing_side`, stopped at 1,200 iterations).
  Unclipped, the critic diverged on imagined states far from the replay's: its value loss rose to 1.1e3 and 1.3e6 by
  iteration 900 to 1,000. Each imagined step's reward is since clipped to five steps near the goal either way, and the
  critic's values and targets to their discounted sum (`sharpa_algos.REWARD_CLIP`); the runs above have the clip.

Short smoke runs of 200 iterations or fewer, which checked the pipeline, are not listed.

#### SuperMimic to 133M simulator steps, on the mallet

SuperMimic's two mallet runs were also trained to 65,000 iterations (133.2M simulator steps), SimToolReal's first
evaluated checkpoint. The settings are those above, with one change: the curriculum shrinks the tolerance only once the
episodes reach 70% of the goals (26 of `swing_down`'s 36, 23 of `swing_side`'s 32), not 3. SuperTrack was not run past
41M steps and had no such change. One seed (0), on 45 GB MIG slices of a B200.

| task | peak in training | at the end of training (65,000) | last checkpoint, 1 cm | last checkpoint, training tolerance |
|---|---|---|---:|---:|
| `swing_down`, `--strike` | 99.7% of the goals at 5.5 cm (iterations 19,001 to 20,000) | 22.0% at 2.9 cm, no strike goal struck | 3.3; with the nail 3.1, 0 / 20 struck | 50.0 (2.9 cm, with the nail), 0 / 20 struck |
| `swing_side` | 88.8% at 6.1 cm (14,001 to 15,000) | 13.8% at 4.4 cm | 0.0 | 18.4 (4.4 cm) |

The peak and the end are the training log's goal fractions, over 1,000 iterations. The last two columns are scored as
above. Within 1 cm, the last `swing_down` checkpoint reaches the first goal in all 10 episodes and the second in 2 of them;
at the training tolerance, all 10 time out after 18 of the 36 goals.
The fall does not come from the tolerance alone. `swing_side`'s tolerance stayed at 4.4 cm from iteration 47,100
to the end, and its goal fraction fell from 42.4% to 13.8% over that time; `swing_down`'s stayed at 2.9 cm from 43,100,
and fell from 74.3% to 22.0%. Earlier checkpoints, scored the same way, show what the policies do:

| checkpoint | 1 cm | training tolerance | episodes |
|---|---:|---:|---|
| `swing_down` 20,000 | 0.0 | 100.0 (5.5 cm), 1 / 20 struck; 20 / 20 with the gate on | every goal in all 10 |
| `swing_down` 50,000 | 0.0 | 40.8 (2.9 cm), 0 / 20 struck | all 10 time out, after 17 goals (5), 13 (4) or 10 (1), the mallet held high |
| `swing_side` 16,000 | 0.0 | 68.4 (6.1 cm) | 3 reach every goal, 5 time out, 2 end |
| `swing_side` 60,000 | 0.0 | 21.6 (4.4 cm) | all 10 time out, after 5 to 9 goals (7 in 5 of them), the mallet dropped on the table |

The runs took 14.7 h (`swing_down`) and 12.1 h (`swing_side`).

## SimToolReal's recipe, trained per task

SimToolReal's code, unmodified, trains one policy per task through `simtoolreal/train_task.py`, in Isaac Sim 5.1 with
Isaac Lab 2.3.2. Its settings are its own (24,576 environments in 6 SAPG blocks, its network, reward, curriculum and
randomization), with the arm's moving average at 1.0 and the task's tool, goals and start pose as its DexToolBench
evaluation gives them ([conditions](README.md#conditions)). One seed (0), on a 90 GB MIG slice of an NVIDIA B200, to
21,696 epochs (8.53G frames) in 19.9 h per task.

Its training log, per ended episode:

| epoch (frames) | beside | `swing_down`: tolerance, goals, every goal, tool fell | `swing_side`: tolerance, goals, every goal, tool fell |
|---|---|---|---|
| 104 (40.9M) | the world models' 41M steps | 7.5 cm, 0.5 of 36, 0%, 67% | 7.5 cm, 0.5 of 32, 0%, 69% |
| 339 (133.3M) | 3.25× | 7.5 cm, 0.9, 0%, 82% | 6.8 cm, 4.2, 0%, 78% |
| 1,356 (533M) | 13× | 4.4 cm, 35.4, 98%, 2% | 4.0 cm, 4.4, 0%, 63% |
| 5,424 (2.13G) | 52× | 1.0 cm, 34.5, 91%, 3% | 1.0 cm, 30.5, 93%, 5% |
| 21,696 (8.53G) | 208× | 1.0 cm, 35.3, 97%, 2% | 1.0 cm, 31.7, 99%, 1% |

Its checkpoints at 133M, 533M, 2.13G and 8.53G frames are scored on DexToolBench's protocol in its own simulator
(`simtoolreal/isaacsim_policy_check.py`) and in the study's MuJoCo scene (`simtoolreal/mujoco_policy_check.py`), both with
`--arm_moving_average 1.0`, from the 10 starts above. Mean percentage of goals reached, and the episodes that reached every
goal:

| checkpoint | `swing_down`, Isaac Sim | `swing_down`, MuJoCo | `swing_side`, Isaac Sim | `swing_side`, MuJoCo |
|---|---:|---:|---:|---:|
| 133M (epoch 339) | 0.0 (0/10) | 0.0 (0/10) | 0.0 (0/10) | 0.0 (0/10) |
| 533M (1,356) | 0.0 (0/10) | 0.0 (0/10) | 0.0 (0/10) | 0.0 (0/10) |
| 2.13G (5,424) | 77.8 (7/10) | 17.8 (0/10) | 43.1 (2/10) | 2.5 (0/10) |
| 8.53G (21,696) | 77.8 (7/10) | 20.6 (0/10) | 99.7 (9/10) | 6.6 (0/10) |
| the released generalist, for reference | 100.0 (10/10) | 72.5 (7/10) | 85.6 (8/10) | 92.8 (9/10) |

At 533M frames, `swing_down` reached 35.4 goals in training at 4.4 cm and none at 1 cm. In Isaac Sim, the 8.53G-frame `swing_down`
policy's three failed episodes stop at goals 9 to 10. In MuJoCo, its episodes all time out at goals 6 to 8, before the
first strike goal (22): on the strike table, it strikes none of the 20 strike goals. The released generalist, trained on
procedural shapes with an arm moving average of 0.1, scores higher in MuJoCo than these per-task policies.

## Beside SimToolReal's recipe

At the world models' 41M steps, SimToolReal's recipe is at epoch 104 (40.9M frames), with no checkpoint saved; its training
log has 0.5 of `swing_down`'s 36 goals and 0.5 of `swing_side`'s 32 per ended episode, at 7.5 cm. Its first checkpoint,
at 133M frames, reaches no goal within 1 cm on either task, in Isaac Sim or in MuJoCo. Within 1 cm, then, no policy
reaches a goal at 41M steps, and SimToolReal's recipe reaches 77.8% of `swing_down`'s goals and 99.7% of `swing_side`'s
at 8.53G frames, in its own simulator.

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
- **The edge capsule.** With the blade's thin box as the edge, the edge sank further into the panel than the blade's
  half thickness. Where the saw runs past the panel's end, MuJoCo then pushed it out through the end face, along the
  stroke: friction read 0.65 times the normal force. A 2 mm capsule as the edge keeps the contact on its round surface.
- **The panel's top stays flat.** A round top (a capsule along the cut line) let the blade roll off it sideways.

Saw's handle loop also starts at the blade's mid-height, so that its lower bar clears the panel at the forward
stroke's end. Without the robot pressing a tool over the cut, the press here stands in for the hand's. No pressing
minimum or resistance is set, and no policy is trained on these scenes.
