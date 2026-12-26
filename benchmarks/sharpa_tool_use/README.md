# Tool use with a Sharpa hand on a KUKA arm: DexToolBench's hammer, and a saw and a knife under task forces (plan)

This is a study plan. No policy has been trained yet, and no results are reported here. Every setting marked *fixed in the
draft pull request* is set there, before any run.

## Question

How much simulator interaction do policies trained through a world model need to move a tool through a demonstrated
sequence of poses, compared with SimToolReal's model-free recipe on the same robot, tasks and budget? And can they apply
force through the tool: strike the nail hard enough, and press the blade hard enough to cut, while the task pushes back on
the tool and the hand has to keep hold of it?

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
| forces | a minimum impulse on the nail per strike; a minimum pressing force on the workpiece to cut; contact forces measured in physics and predicted by the world models |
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
FoundationPose. No pose is given for the hand. The goals are poses only: following them never touches the nail of
SimToolReal's table (`assets/urdf/table_narrow_nail.urdf`, a fixed 3 × 3 × 6 cm block), and DexToolBench's evaluation
leaves the nail out.

`swing_down` is a hammering motion: the head dips to one spot again and again, at goals 22, 27 and 33 for the claw hammer
and 22 and 29 for the mallet. That spot is 5 to 9 cm from SimToolReal's nail, and 0.3 to 1.3 cm above its top. The study
moves the nail there (`build_scene.py --table strike`): for each tool, the same block stands under the strikes, its top at
the head's deepest point, so that the head touches it at the deepest strike goal. The goals are not changed. `swing_side`
is a sideways swing that never comes near the nail; it is run on the table without the nail and has no force requirement.

The tools keep DexToolBench's masses, which are those of its real objects. The claw hammer is a 3D-printed toy (Cults3D's
"Toddler Toy Hammer and Nail Set"): 20 cm long, 48 g in SimToolReal's assets. The mallet is an 8-oz rubber mallet with a
wooden handle: 30 cm, 333 g. The strike-force measure says the most on the mallet, since the toy hammer carries little
momentum.

The task here is written again in this library, as an analytic function of the state, the way the library's other tasks are,
so that the simulator's transitions and the world model's rollouts share it:

- **observation:** the joints, the palm, the fingertips about the palm, and the tool's keypoints about the palm and about the
  goal, after SimToolReal's `obsList`;
- **goal:** the current goal pose and the ones after it;
- **reward:** SimToolReal's reward terms ([the world-model methods' objective](#the-world-model-methods-objective));
- **advance:** the goal advances when it is reached.

The goal index is part of the task's state, as the reference frame is in the library's tracking tasks.

### Saw and Cut

Saw and Cut are not in DexToolBench. They are adapted from Grasp to Act's real-world tasks:

| task | tool | episode |
|---|---|---|
| Saw | hand saw, 365 g, fingers through the handle's loop | 12 forward-and-back strokes |
| Cut | knife, 155 g | 16 forward-and-back strokes |

Grasp to Act releases no tool models or demonstrations, so both tasks are rebuilt here from the paper's description
(`blade_tools.py`):

- **Tools.** Each tool is built from boxes to the paper's sizes and masses: the saw has a 26 cm blade and a closed loop
  handle (365 g), and the knife an 8-inch blade (155 g). The blade's edge is a 2 mm capsule, for stable contacts.
- **Workpieces.** Each is fixed geometry on SimToolReal's table without the nail: a 4 cm thick panel standing on edge for
  Saw, and a cucumber on a cutting board for Cut. Grasp to Act saws 12.7 mm drywall; the panel is thicker so that the
  blade has room on its top edge. The blade presses on them through real contacts. Their friction is 0.3.
- **Goals.** The tool starts lying flat beside the workpiece. It is lifted, turned upright with the edge down, and
  lowered onto the cut line, then strokes forward and back along it: 12 strokes of 14 cm for Saw, and 16 of 10 cm for
  Cut. That gives 109 and 107 goals, 97 of them on the cut line. The goals are written in DexToolBench's format, with
  the indices of the goals on the cut line.
- **Scenes.** `build_scene.py --tool saw|knife --table work` builds them.

The first check is `scripted_strokes.py`. The tool alone is driven through the goals and pressed onto the cut line.
The normal force it measures matches the press within 2% at 2 to 10 N, and friction is 0.27 to 0.30 times the normal
force ([results](results.md)). The forces on these tasks are described next.

## Forces

Forces enter the study in four ways: what the tool must deliver, what the task does to the tool, what the world models
predict, and what is measured in physics. Each new term sits behind an option that is off by default. The existing tasks and
DexToolBench's own protocol are unchanged.

### What the tool must deliver

- **Hammer: impulse on the nail.** On `swing_down`, each strike goal needs a strike of at least `J_min`
  (`benchmarks/sharpa_tool_use/strike.py`):
  - a control step's impulse is the time integral of the normal contact force between the tool and the nail over its
    physics substeps;
  - a strike starts at the first step with impulse after a step without. Its impulse is the sum over its first two
    control steps (33 ms), and its speed is the downward speed of the tool's striking point at the start of that first
    step;
  - a strike counts when its speed is at least `v_min` = 1 m/s and its impulse at least `J_min`, the tool's mass times
    1 m/s: 0.048 N·s for the claw hammer and 0.333 N·s for the mallet. The speed is the tool's own motion. With the
    hand on the tool, the arm can press a slow head into the nail with an impulse many times the tool's momentum; the
    speed keeps that push from counting as a strike ([results](results.md));
  - a strike goal is struck when a counting strike starts between the goals before and after it. The goal after a
    strike goal advances only once the strike goal is struck. The other goals advance as in DexToolBench.

  The strike state (in contact, the steps in contact, the current strike's impulse and speed, the struck flag) is part of
  the task's state, as the goal index is. SuperMimic's reward adds, at a strike goal, the striking point's downward speed
  up to `v_min` while the head approaches the nail, `w_v · min(v, v_min) / v_min`, the impulse of a strike at least
  `v_min` fast up to `J_min`, `w_J · min(j, J_min − J)⁺ / J_min`, and a strike bonus when the strike goal is struck.
  SuperTrack's loss adds, while a strike goal is not struck and the striking point is within 10 cm of the nail, the
  shortfalls `max(0, v_min − v) / v_min` of its downward speed and `max(0, J_min − Ĵ) / J_min` of the predicted impulse
  `Ĵ`. The nail is fixed and does not move. All of this is `--strike` in `ndm_gym.train_sharpa`
  ([task page](../../docs/tasks/sharpa_tool.md)); its weights are a first choice, not tuned.
- **Saw and Cut: pressing force.** The blade has to press on the workpiece with a normal force above `F_min` while it moves
  along the stroke. The material is not simulated. A task variable, the cut depth, stands in for it. It grows at the rate
  `c · max(0, F_n - F_min) · |v_t|`, where `F_n` is the blade's normal force on the workpiece and `v_t` its speed along the
  stroke. Like the goal index, the cut depth is part of the task's state. A stroke that does not press makes no progress.

### What the task does to the tool

Saw and Cut also resist the stroke, as in Grasp to Act. A resisting force `-k_res (v · d) d` acts on the tool's working
point, where `v` is that point's velocity and `d` the stroke direction. It acts only while the working point is inside the
task's cut region, so it is a function of the state alone. The hand has to keep hold of the tool while it pushes the tool
against this force and presses it into the workpiece. On the hammer tasks, the impacts load the grasp in the same way.

### Forces in the world models

The library's HOI world model (`ndm_gym/worldmodels/hoi.py`) already predicts contact forces: the end effectors' and the
feet's, supervised by the simulator's sensors. Following it, the methods here also predict, for each control step:

- the impulse between the tool and the nail or the workpiece, over the step's physics substeps;
- the net force of the fingers and the palm on the tool.

The hammer's impulse is predicted by a small model of its own (`ImpulseModel` in `ndm_gym/algos/sharpa_algos.py`), fit
beside the world model on the same transitions, from the striking point's position about the nail and the tool's motion
before and after the step. It predicts whether the tool touches the nail, and how hard in units of J_min, since a 1 N·s
floor would sit far above the claw hammer's 0.048 N·s. Where it predicts no contact, the impulse is zero, so a strike
starts in imagination as it does in the simulator. In imagination, the predicted impulse and normal force drive the strike
measure and the cut depth. SuperTrack's loss adds the predicted
force's shortfall below the minimum, as `--st_contact_force` does on the HOI tasks. SuperMimic's reward gets the matching
term. The world models' force errors on held-out transitions, during contact, are reported in N and N·s.

### Measuring forces in physics

The forces are read from MuJoCo-Warp's contacts between named geoms: the hammer head and the nail, the blade and the
workpiece, and the fingers and palm with the tool. They are summed over each control step's substeps. The study records:

- **per strike:** the impulse, the peak normal force, and the head's speed along the strike direction at first contact;
- **per stroke:** the blade's mean normal force, the cut depth gained, and the work done against the resistance,
  `∫ F_res · v dt`;
- **per episode:** the grip force on the tool, and the time without contact between the hand and the tool.

MuJoCo's contacts are soft, so impact forces depend on the contact parameters and the timestep; peak forces depend on them
more than impulses do. The study keeps the contact settings converted from SimToolReal and reports them. In stage 2 it
measures how a scripted strike's impulse and peak force change when the physics timestep is halved.

`J_min`, `F_min`, `c` and `k_res` are *fixed in the draft pull request*, from scripted strikes and strokes, before any
run. The demonstrations' goals carry no timing, so `J_min` is set from the tool's mass, at 1 m/s, and `v_min` at 1 m/s.
Scripted strikes of the free tool on the nail (`scripted_strike.py`) check that the impulse measure grows with the speed
and does not depend on the physics step. Scripted strikes of the tool in the hand (`simtoolreal/held_strike.py`) check
that the arm can strike at `v_min` and keep the tool ([results](results.md)). `k_res` is set so that the tool's start grasp alone, with no policy, does not hold the tool through the nominal
episode.

## Conditions

The conditions share the scenes, the tasks, the forces, the evaluation starts and the interaction budget. Each trains one
policy per task. Interaction is counted alike for every condition: every simulator step of every environment, carried
across resumes. For SimToolReal, that is rl_games' frame count. For SuperTrack and SuperMimic, it is `train_sharpa`'s
`sim_steps`, which includes the replay's warmup at every start.

- **SuperTrack** and **SuperMimic**, through the library's acceleration and increment world models of the arm, the hand and
  the tool, on MuJoCo-Warp, with the force predictions and terms described under [Forces](#forces). Their objective is
  SimToolReal's reward ([below](#the-world-model-methods-objective)).
- **SimToolReal's recipe, from its released code.** The code runs unmodified at the commit above, in a folder of its own,
  `benchmarks/sharpa_tool_use/simtoolreal/`, as NablaPO's does in `benchmarks/xhand_tracking/nablapo/`. It runs through its
  recommended Isaac Sim path (`isaacsimenvs/train.py`), on the same GPUs as the other conditions. The paper's results came
  from its Isaac Gym pipeline, which predates these GPUs; the settings below are that pipeline's
  (`isaacgymenvs/launch_training.py`), as its Isaac Sim path also sets them:
  - PPO with SAPG, in 24,576 environments and 6 blocks;
  - an LSTM of 1024 units before an MLP of 1024, 1024, 512 and 512, with a critic that reads privileged state;
  - its reward terms (approach, lift bonus, keypoint progress, goal bonus);
  - a goal tolerance that shrinks from 7.5 cm to 1 cm;
  - its domain randomization, observation and action delays, pose noise and random pushes on the tool;
  - its action, with one change for every condition: the arm's moving average at 1.0, not 0.1 (below).

  Per task, its environment is given what its own DexToolBench evaluation (`dextoolbench/eval_isaacsim.py`) gives it, in
  place of its procedural shapes and random goals: the task's tool and scale, the goals as a fixed trajectory that ends the
  episode after the last, the task's start pose and the arm's higher start, on its default table
  (`simtoolreal/train_task.py`, which runs its `train.py` unmodified). This differs from the world-model methods' training
  in three ways:
  - the tool starts at the task's start pose without position noise (its code turns the noise off with a fixed start
    pose), where theirs is shifted by up to 0.1 m;
  - it trains without the nail, on the table its evaluation uses by default; the strike is measured when its policies are
    scored in MuJoCo-Warp;
  - its curriculum is its own: it tightens after 3 goals on average.

  Its budget is matched at epoch 339 of 24,576 environments × 16 steps (133.3M frames), the world-model methods' 65k
  iterations (133.2M simulator steps). SAPG saves checkpoints at `save_frequency` × k² epochs, so with `save_frequency=339`
  they fall at 1, 4, 9, … times the budget, and it also trains on past it, to 64 times.

  Its policies are evaluated in its own simulator. They are also evaluated in this study's MuJoCo-Warp scene, as
  `benchmarks/xhand_tracking/nablapo/warp_eval.py` does for NablaPO, so that every condition is scored on the same physics.

**The arm's speed.** Every condition acts through SimToolReal's action: absolute targets for the hand's joints, and for the
arm's, a change of at most `dofSpeedScale · dt` per control step (1.5 rad/s), followed by a moving average. SimToolReal
trains with an arm moving average of 0.1, which holds an arm target to 0.15 rad/s and the hammer head to about 0.3 m/s:
a strike at `v_min` is out of reach. Every condition here sets the arm's moving average to 1.0
(`env.action.arm_moving_average=1.0` for SimToolReal's training, `armMovingAverage` in its observation and action
utilities), so the arm's targets move at up to 1.5 rad/s. Held strikes reach 1 to 2.6 m/s with it, and the hand keeps the
tool. The hand's moving average stays at 0.1.

SimToolReal's released generalist, trained on procedural shapes and tested zero-shot, is reported beside these results as a
reference, with its own arm moving average of 0.1. It is not a matched comparison, since its budget and its training tasks differ.

### The world-model methods' objective

Every condition starts as DexToolBench does: the tool on the table, the hand above it. The world-model methods optimize
SimToolReal's reward (`compute_kuka_reward` in its `env.py`), so that they face the same task as its recipe:

- **before the tool is lifted:** fingertip approach to the tool, and the tool's height above its start (lifting);
- **at the lift threshold:** the lift bonus;
- **after the lift:** progress of the tool's keypoints toward the goal, and the goal bonus when a goal is reached;
- **always:** the action penalties on the arm's and the hand's joint speeds.

The approach and keypoint terms reward improvement over the best value reached so far in the episode. Those best values,
the lift flag and the goal index are part of the task's state, carried through imagined rollouts as the frame is.

- **SuperMimic** maximizes this reward as it is, with its critic.
- **SuperTrack** minimizes differentiable versions of the same terms, since it optimizes errors, not a reward:
  - before the lift: the fingertips' distance to the tool and the tool's height shortfall below the lift threshold;
  - after the lift: the largest distance between the tool's keypoints and the goal's;
  - always: the action penalties.

  The weights of these terms follow SimToolReal's reward scales, and the switch between them follows its lift flag.

Both add the force terms under [Forces](#forces).

SimToolReal's environment has none of the force terms: no resistance, no cut depth, and no impulse or pressing term in its
reward, and its table's nail stands where SimToolReal put it. For `swing_down`, its environment is given the strike
table, the same block moved as in the study's scene, through a table URDF written to the study's folder. How it gets the
force terms is *fixed in the draft pull request*. One way is a patch kept in the study's folder, stated beside
every result, that adds the resistance, the cut depth and the matching reward terms. The other is to score its policies on
the force measures as they are, saying that they were not trained for them. Either way, its force measures come from the
MuJoCo-Warp evaluation, so they are read from the same contacts as the other conditions'.

## Measures

**Success follows DexToolBench**, as `dextoolbench/eval_isaacgym.py` runs it:

- the tool starts at the task's start pose raised by 0.03 m (`z_offset`), above the table without the nail
  (`force_table_urdf`), with no start noise, delays, pose noise or pushes;
- a goal counts as reached when the largest distance between the tool's fixed-size keypoints and the goal's is at most
  0.01 m × 1.5 (`evalSuccessTolerance` × `keypointScale`), for one step;
- the score is the fraction of the task's goals reached;
- each task is run for 10 episodes.

Perturbed starts are added beside these episodes: arm and finger joints, and the tool's start pose. Their number and size are
*fixed in the draft pull request*, and they are reported apart from DexToolBench's protocol.

**Added measures**, which are not DexToolBench's:

- **held:** whether the tool is still in the hand at the end of the episode;
- **Hammer, force success:** on `swing_down`, the fraction of goals reached with each strike required, beside
  DexToolBench's goal fraction from the same episode, and the strike goals struck. A strike goal is struck when
  `Strikes.struck_between` finds a strike at least `v_min` fast and `J_min` strong between the goals before and after it.
  With strikes required, an episode's goals count up to the first strike goal it reached without a strike.
  (`episode_strikes` in `strike.py`, which both the policy checks and `ndm_gym.evaluate_sharpa` report.) Each strike's
  impulse, speed and peak force are reported beside them;
- **Saw and Cut, force success:** the cut depth reached at the end of the episode, against its target, and the fraction of
  strokes whose mean normal force exceeds `F_min`. The goal fraction and held are measured with the resistance on;
- **grip under load:** the grip force on the tool, and the time without contact, during strikes and strokes.

**The primary measures** are the simulator interaction each condition needs to reach a target goal fraction, and, on every
task, a target force success. Each is measured under a cap. The targets and the cap are *fixed in the draft pull request*,
the same for all conditions. Reported beside them:

- the goal fraction at matched budgets;
- the wall-clock time, with what the clock includes;
- every seed, on seeds 0-2.

## Stages

1. **The robot in MuJoCo-Warp.** The KUKA and Sharpa scene matches SimToolReal's joint limits, gains and control rate. As a
   check, SimToolReal's released policy runs in that scene on the four hammer tasks and is scored beside its own Isaac Sim
   evaluation, from the same starts. The step time is reported ([results.md](results.md)).
2. **The hammer tasks and the baseline.** The object-centric task goes into the library, with CPU tests. SimToolReal's code
   goes in its own folder, trained per task, with its training options checked. The force measures are added, and two
   checks are run. Scripted strikes check `J_min`'s measure, with their impulse and peak force compared at the physics
   timestep and at half of it. The world model's predicted impulse is checked against the simulator's on held-out transitions.
3. **SuperTrack and SuperMimic** on the four hammer tasks, with the force predictions and terms.
4. **Saw and Cut:** the tools, their goal sequences, the resistance, the cut depth, `F_min` and `k_res` set from scripted
   strokes, and all conditions.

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
- **HDMI's human-object interaction** ([task](../../docs/tasks/hoi.md), [design](../../docs/hoi_design.md)): the world
  models predict the end effectors' and the feet's contact forces, and SuperTrack's `--st_contact_force` counts a predicted
  force's shortfall below a minimum. The force predictions and terms here follow them.

## Not in scope

- The generalist regime: training on procedural shapes and testing zero-shot on DexToolBench. That could be a later stage.
- DexToolBench's other tool types: marker, eraser, brush, spatula and screwdriver.
- Simulating the material itself. The nail does not move, and the cut depth is a task variable, not a change in the
  workpiece's shape.
- Real hardware, perception and tactile sensing.

## Licences to confirm before any download

- **SimToolReal's code and assets:** MIT.
- **DexToolBench's recorded demonstrations:** hosted at `download.cs.stanford.edu`. Their terms are checked before use, and the
  study pins its own SHA-256 sums, since none are published.
- **The Sharpa meshes in SimToolReal's assets:** their terms are confirmed before they are converted.
