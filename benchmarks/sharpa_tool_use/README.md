# Tool use with a Sharpa hand on a KUKA arm: DexToolBench's hammer, and a saw and a knife under task forces (plan)

This is a study plan. No policy has been trained yet, and no results are reported here. Every setting marked *fixed in the
draft pull request* is set there, before any run.

## Question

How much simulator interaction do policies trained through a world model need to move a tool through a demonstrated
sequence of poses, compared with SimToolReal's model-free recipe on the same robot, tasks and budget? And do they keep the
tool in the hand while the task pushes back on it?

The main reference is SimToolReal (K. Kedia, T. G. W. Lum, J. Bohg, C. K. Liu,
[arXiv:2602.16863](https://arxiv.org/abs/2602.16863); code [tylerlum/simtoolreal](https://github.com/tylerlum/simtoolreal),
MIT, at commit `313d5aea1f507c6cfe097b672b62945d7b0bbff5`). Its robot, its hammer tasks, its success measure and its
training recipe are used as they are. Grasp to Act (H. Gupta, M. A. Mirzaee, W. Yuan,
[arXiv:2602.20466](https://arxiv.org/abs/2602.20466)) supplies the two further tasks, Saw and Cut, and the way their forces are
modelled.

## Plan

| | |
|---|---|
| robot | SimToolReal's KUKA iiwa14 arm with a left Sharpa HA4 hand: 7 arm joints and 22 finger joints, 29 position targets |
| tasks | DexToolBench's four hammer tasks, with the nail; Saw and Cut, with resistance on the tool |
| conditions | SuperTrack and SuperMimic in this library on MuJoCo-Warp; SimToolReal's released code, trained per task in its own simulator |
| regime | one policy per task, with the same interaction budget for every condition |
| primary measure | simulator interaction to reach a target success, under a cap, the same for all conditions |
| GPUs | each run alone on one A100- or H100-class GPU |

## Robot and simulator

SimToolReal's robot is `assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf`. It ships an MJCF
of the hand with 22 position actuators (`assets/urdf/left_sharpa_ha4/left_sharpa_ha4_v2_1.xml`). The study converts the arm
and the hand to one MuJoCo-Warp scene, with `tools/urdf_to_mjcf.py` where it applies. The scene keeps SimToolReal's joint
limits, its gains and its 60 Hz control. The table and the tools come from SimToolReal's URDFs; their collision shapes are its
convex decompositions, made with CoACD. Every file is pinned to the commit above and checked against its SHA-256 sum.

This is a new system for the library: an arm with a hand, and a tool. It is neither the floating palm of the hand-object
task (`ndm_gym.train_hand`) nor robomimic's Panda with a gripper. Its state is the 29 joints' positions and velocities, and
the tool's position, rotation, and linear and angular velocity. The nail and the work surfaces are fixed, so they add nothing
to the state.

## Tasks

### DexToolBench's hammer tasks

The tasks are DexToolBench's four hammer tasks, which SimToolReal ships in `dextoolbench/trajectories/hammer/`:

| tool | task | goals |
|---|---|---:|
| claw hammer | `swing_down` | 37 |
| claw hammer | `swing_side` | 40 |
| mallet hammer | `swing_down` | 36 |
| mallet hammer | `swing_side` | 32 |

Each task is a start pose of the tool and a sequence of goal poses for it, taken from a human's RGB-D demonstration with
FoundationPose. No pose is given for the hand. The table carries the nail, a fixed 3 × 3 × 6 cm block
(`assets/urdf/table_narrow_nail.urdf`).

The task here is written again in this library, as an analytic function of the state, the way the library's other tasks are,
so that the simulator's transitions and the world model's rollouts share it:

- **observation:** the joints, the palm, the fingertips about the palm, and the tool's keypoints about the palm and about the
  goal, after SimToolReal's `obsList`;
- **goal:** the current goal pose and the ones after it;
- **reward:** the distance of the tool's keypoints from the goal;
- **advance:** the goal advances when it is reached.

The goal index is part of the task's state, as the reference frame is in the library's tracking tasks.

### Saw and Cut

Saw and Cut are not in DexToolBench. They are adapted from Grasp to Act's real-world tasks:

| task | tool | episode |
|---|---|---|
| Saw | hand saw, 365 g, fingers through the handle's loop | 12 forward-and-back strokes |
| Cut | knife, 155 g | 16 forward-and-back strokes |

Their meshes are prepared with SimToolReal's object tools: `interactive_adjust_object.py` and
`generate_collision_meshes.py`. Their goal sequences come from a recorded demonstration processed with SimToolReal's
pipeline, or are made with its `interactive_create_task_trajectory.py`. The source is *fixed in the draft pull request*.
Every file is pinned with its SHA-256 sum.

**Forces.** As in Grasp to Act, the material is not simulated. A resisting force `-k_res (v · d) d` acts on the tool's
working point, where `v` is that point's velocity and `d` the stroke direction. On Cut, a fixed reaction force also acts
against the blade. Both act only while the working point is inside the task's cut region. That makes them functions of the
state alone, so the world model can learn them from the simulator's transitions. They sit behind an option that is off by
default. The constants are *fixed in the draft pull request*, at values where the tool's start grasp alone, with no policy,
does not hold it through the nominal episode.

## Conditions

The conditions share the scenes, the tasks, the forces, the evaluation starts and the interaction budget. Each trains one
policy per task.

- **SuperTrack** and **SuperMimic**, through the library's acceleration and increment world models of the arm, the hand and
  the tool, on MuJoCo-Warp.
- **SimToolReal's recipe, from its released code.** The code runs unmodified at the commit above, in a folder of its own,
  `benchmarks/sharpa_tool_use/simtoolreal/`, as NablaPO's does in `benchmarks/xhand_tracking/nablapo/`. Its Isaac Gym
  pipeline is the one behind the paper's results. The training follows `isaacgymenvs/launch_training.py`:
  - PPO with SAPG, in 24,576 environments and 6 blocks;
  - an LSTM of 1024 units before an MLP of 1024, 1024, 512 and 512, with a critic that reads privileged state;
  - its reward terms (approach, lift bonus, keypoint progress, goal bonus);
  - a goal tolerance that shrinks from 7.5 cm to 1 cm;
  - its domain randomization, observation and action delays, pose noise and random pushes on the tool.

  Per task, its environment is given the task's tool and goal sequence (`task.env.objectName`, `task.env.useFixedGoalStates`),
  in place of its procedural shapes and random goals. Stage 2 checks that these options train as they evaluate.

  Its policies are evaluated in its own simulator. They are also evaluated in this study's MuJoCo-Warp scene, as
  `benchmarks/xhand_tracking/nablapo/warp_eval.py` does for NablaPO, so that every condition is scored on the same physics.

SimToolReal's released generalist, trained on procedural shapes and tested zero-shot, is reported beside these results as a
reference. It is not a matched comparison, since its budget and its training tasks differ.

For Saw and Cut, SimToolReal's environment needs the resistance forces added. How that is done is *fixed in the draft pull
request*: a patch kept in the study's folder and stated beside every result, or SimToolReal on the hammer tasks only.

## Measures

**Success follows DexToolBench**, as `dextoolbench/eval_isaacgym.py` runs it:

- the tool starts at the task's start pose, with no start noise, delays, pose noise or pushes;
- a goal counts as reached when the largest distance between the tool's fixed-size keypoints and the goal's is at most
  0.01 m × 1.5 (`evalSuccessTolerance` × `keypointScale`), for one step;
- the score is the fraction of the task's goals reached;
- each task is run for 10 episodes.

Perturbed starts are added beside these episodes: arm and finger joints, and the tool's start pose. Their number and size are
*fixed in the draft pull request*, and they are reported apart from DexToolBench's protocol.

**Added measures**, which are not DexToolBench's:

- **held:** whether the tool is still in the hand at the end of the episode;
- **Hammer, strike speed:** the hammer head's speed along the strike direction when it first touches the nail. It is
  measured in physics and reported against a minimum;
- **Saw and Cut:** the goal fraction and held, with the resistance on.

**The primary measure** is the simulator interaction each condition needs to reach a target goal fraction, under a cap. Both
are *fixed in the draft pull request*, the same for all conditions. Reported beside it:

- the goal fraction at matched budgets;
- the wall-clock time, with what the clock includes;
- every seed, on seeds 0-2.

## Stages

1. **The robot in MuJoCo-Warp.** The KUKA and Sharpa scene matches SimToolReal's joint limits, gains and control rate. As a
   check, SimToolReal's released policy runs in that scene on `claw_hammer/swing_down` and is scored beside its own Isaac Gym
   evaluation. The step time is reported.
2. **The hammer tasks and the baseline.** The object-centric task goes into the library, with CPU tests. SimToolReal's code
   goes in its own folder, trained per task, with its training options checked. The strike-speed measure is added.
3. **SuperTrack and SuperMimic** on the four hammer tasks.
4. **Saw and Cut:** the tools, their goal sequences, the forces, and all conditions.

Every new component has a CPU test in `tests/`, with stub world models where needed. The SimToolReal folder's scripts that do
not use the library stay in that folder.

## Related work in this repository

- **Adroit Hammer** ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11), [task](../../docs/tasks/adroit_suite.md)): the
  Adroit hand drives a nail to a goal within 10 mm, tracking a DAPG demonstration of the whole hand. Here the robot is the
  KUKA arm with the Sharpa hand, the reference is the tool's poses alone, and a minimum strike speed is measured.
- **Hand-object tracking** ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
  [#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
  [#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18)): a floating palm tracks a reference of the hand and a free object.
  Stirring a beaker is tracked there, with no resistance on the tool.
- **Manipulation demonstration tracking** ([#10](https://github.com/Frank-ZY-Dou/ndm-gym/pull/10)): Panda arms with
  grippers on robomimic's demonstrations, the library's fixed-base arms.

## Not in scope

- The generalist regime: training on procedural shapes and testing zero-shot on DexToolBench. That could be a later stage.
- DexToolBench's other tool types: marker, eraser, brush, spatula and screwdriver.
- Simulating the material itself: driving the nail, a saw kerf, or the cut.
- Real hardware, perception and tactile sensing.

## Licences to confirm before any download

- **SimToolReal's code and assets:** MIT.
- **DexToolBench's recorded demonstrations:** hosted at `download.cs.stanford.edu`. Their terms are checked before use, and the
  study pins its own SHA-256 sums, since none are published.
- **The Sharpa meshes in SimToolReal's assets:** their terms are confirmed before they are converted.
