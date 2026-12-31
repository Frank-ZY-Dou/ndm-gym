# Tool use with a Sharpa hand on a KUKA arm: DexToolBench's hammer tasks, with a strike on the nail

A KUKA iiwa14 arm with a left Sharpa HA4 hand picks up a hammer and moves it through a demonstrated sequence of poses. On
`swing_down`, the hammer must also strike a nail at least 1 m/s fast, with an impulse of at least the tool's mass × 1 m/s.
SuperTrack and SuperMimic train on MuJoCo-Warp. SimToolReal's released code, trained per task in its own Isaac Sim
environment, is the baseline.

| goal | configuration | result |
|---|---|---|
| goals within DexToolBench's 1 cm, the four hammer tasks, 41M simulator steps | SuperTrack and SuperMimic, 2,048 worlds, seed 0 | 0.0% / 0.0% on every task |
| goals within 4.5 cm, where a tool nobody touches reaches none, the four tasks, 41M steps | SuperTrack and SuperMimic, seed 0 | 0.0% to 7.0% (claw hammer `swing_down`) / 0.0% to 3.1% (mallet `swing_down --strike`) |
| strike goals struck at 4.5 cm, `swing_down --strike`, claw hammer and mallet, 41M steps | SuperTrack and SuperMimic `--strike`, seed 0 | claw hammer 0 / 30, mallet 0 / 20 / claw hammer 0 / 30, mallet 0 / 20 |
| goals within 1 cm, the mallet's two tasks | SimToolReal's recipe, seed 0 | 0.0% / 0.0% at 133M frames; 77.8% / 99.7% at 8.53G (Isaac Sim) |

No policy reaches a goal within 1 cm at 41M simulator steps, nor SimToolReal's recipe at three times that; it reaches
77.8% and 99.7% at 8.53G frames. All numbers:
[results.md](results.md).

The main reference is SimToolReal (K. Kedia, T. G. W. Lum, J. Bohg, C. K. Liu,
[arXiv:2602.16863](https://arxiv.org/abs/2602.16863); code [tylerlum/simtoolreal](https://github.com/tylerlum/simtoolreal),
MIT, at commit `313d5aea1f507c6cfe097b672b62945d7b0bbff5`). Its robot, its hammer tasks, its success measure and its
training recipe are used as they are. Grasp to Act (H. Gupta, M. A. Mirzaee, W. Yuan,
[arXiv:2602.20466](https://arxiv.org/abs/2602.20466)) supplies Saw and Cut, of which this study builds the scenes only.

## Robot and simulator

SimToolReal's robot is `assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf`: 7 arm joints and
22 finger joints, 29 position targets. `build_scene.py` converts the arm, the hand, the table and a tool to one MJCF from a
SimToolReal checkout at the commit above. The scene keeps SimToolReal's joint limits, gains, efforts and 60 Hz control,
with a 1/240 s physics step. The table and the tools are SimToolReal's URDFs, with their CoACD convex decompositions as
collision shapes. The library runs the scene on MuJoCo-Warp (`ndm_gym/sim/rigid/sharpa_sim.py`).

The state is the 29 joints' positions and velocities, and the tool's position, rotation, and linear and angular velocity.
The nail is fixed, so it adds nothing to the state. The task and the methods are on the
[task page](../../docs/tasks/sharpa_tool.md).

SimToolReal's released policy, scored from the same starts in this scene and in Isaac Sim, reaches 91.3% and 96.4% of the
four tasks' goals ([results](results.md#stage-1-simtoolreals-released-policy-in-the-scene)).

## Tasks

DexToolBench's four hammer tasks, which SimToolReal ships in `dextoolbench/trajectories/hammer/`:

| tool | task | goals | training scene |
|---|---|---:|---|
| claw hammer (48 g) | `swing_down` | 37 | the strike table |
| claw hammer | `swing_side` | 40 | the table without the nail |
| mallet (333 g) | `swing_down` | 36 | the strike table |
| mallet | `swing_side` | 32 | the table without the nail |

Each task is a start pose of the tool and a sequence of goal poses for it, from a human's RGB-D demonstration. No pose is
given for the hand. The masses are DexToolBench's, those of its real objects: the claw hammer is a 3D-printed toy, and the
mallet an 8-oz rubber mallet.

`swing_down` is a hammering motion: the head dips to one spot again and again, at goals 22, 27 and 33 for the claw hammer
and 22 and 29 for the mallet. SimToolReal's nail stands 5 to 9 cm from that spot. `build_scene.py --table strike` moves
the same 3 × 3 cm block under it, its top at the head's deepest point, so that the head touches it at the deepest strike
goal. The goals are not changed. `swing_side` never comes near the nail and has no force requirement.

**Saw and Cut.** Grasp to Act releases no tool models or demonstrations, so `blade_tools.py` and
`build_scene.py --tool saw|knife --table work` build its two tasks from the paper's description:

- **Tools:** a 365 g hand saw with a 26 cm blade and a closed loop handle, and a 155 g knife with an 8-inch blade, built
  from boxes. The edge is a 2 mm capsule.
- **Workpieces:** a 4 cm thick panel standing on edge, and a cucumber on a cutting board, on the table without the nail.
- **Goals:** in DexToolBench's format, 109 and 107 goals. The tool is lifted, turned upright and lowered onto the cut line,
  then strokes along it: 12 strokes of 14 cm (Saw) and 16 of 10 cm (Cut).

`scripted_strokes.py` checks the scenes' contacts ([results](results.md#stage-4-saw-and-cut-first-check)). No policy is
trained on them, and they have no resistance, cut depth or pressing requirement.

## The strike

On `swing_down`, each strike goal needs a strike (`strike.py`):

- a control step's impulse is the time integral of the normal contact force between the tool and the nail over its four
  physics steps;
- a strike starts at the first step with impulse after a step without. Its impulse is the sum over its first two control
  steps (33 ms), and its speed is the downward speed of the tool's striking point before that first step;
- a strike counts when its speed is at least `v_min` = 1 m/s and its impulse at least `J_min`, the tool's mass times
  1 m/s: 0.048 N·s for the claw hammer and 0.333 N·s for the mallet;
- a strike goal is struck when a strike that counts starts while the strike goal or the goal after it is current.
  Strike goals must be at least two goals apart, so that no strike counts for two.

The speed keeps a slow push from counting: with the hand on the tool, the arm can press a slow head into the nail with an
impulse many times the tool's momentum. Scripted strikes of the free tool check that the impulse grows with the speed and
changes by at most 3% when the physics step is halved. Scripted strikes of the tool in the hand check that the arm can
strike at `v_min` and keep the tool ([results](results.md#stage-2-the-strike-measure)).

`train_sharpa --strike` adds the strike to training:

- **the gate:** the goal after a strike goal advances only once the strike goal is struck;
- **SuperMimic's reward:** the striking point's downward speed up to `v_min` near the nail, a strike's impulse up to
  `J_min`, and a bonus when the goal is struck;
- **SuperTrack's errors:** the shortfall of that speed below `v_min` near the nail, and of a strike's impulse so far below
  `J_min`;
- **one strike for both and the evaluation:** a strike's impulse counts over its first two steps when it is at least
  `v_min` fast, by the goal current at the start of its first step;
- **the predicted impulse:** in imagination, the impulse comes from `ImpulseModel` (`ndm_gym/algos/sharpa_algos.py`), a
  small network fit beside the world model. It predicts whether the tool touches the nail, and how hard in units of
  `J_min`.

The terms' weights are on SimToolReal's reward scale and are not tuned.

**The arm's speed.** Every condition acts through SimToolReal's action: absolute targets for the hand's joints, and for the
arm's a change of at most 1.5 rad/s · dt per control step, followed by a moving average. SimToolReal's moving average of
0.1 holds the hammer head to about 0.3 m/s, below `v_min`. Every condition here sets the arm's to 1.0. Held strikes then
reach 0.6 to 2.3 m/s, and the hand keeps the tool. The hand's moving average stays at 0.1.

## Conditions

Each condition trains one policy per task, with seed 0. Interaction is counted alike: every simulator step of every
environment, the replay's warmup included, carried across resumes (`sim_steps` in `train_sharpa`, rl_games' frames for
SimToolReal).

- **SuperTrack and SuperMimic** (`python -m ndm_gym.train_sharpa`), with the library's acceleration and increment world
  models of the arm, the hand and the tool. Their objective is SimToolReal's reward. SuperMimic maximizes it with its
  critic. SuperTrack minimizes its differentiable counterparts: before the lift, the fingertips' distance and the height
  still to lift; after it, the keypoints' distance to the goal; always, the joint speeds. Both use 2,048 worlds, 16-step
  imagined rollouts, SimToolReal's start noise, and its curriculum: from 7.5 cm, × 0.9 when the episodes reach 3 goals on
  average, down to 1 cm. Every task with both methods to 20,000 iterations (41.0M steps); `swing_down` with and without
  `--strike`, one run of each method per task. SuperMimic's other runs, which SuperTrack does not have, are listed apart
  and not compared ([results](results.md#runs-not-in-the-comparison)).
- **SimToolReal's recipe**, its released code unmodified, through its Isaac Sim path (`isaacsimenvs/train.py`) on Isaac
  Sim 5.1 and Isaac Lab 2.3.2. It uses PPO with SAPG in 24,576 environments and 6 blocks; an LSTM of 1024 units before an
  MLP of 1024, 1024, 512 and 512, with a privileged critic; its reward and curriculum (from 7.5 cm to 1 cm, after 3
  goals); and its domain randomization, delays and pushes. `simtoolreal/train_task.py` gives its environment what its
  DexToolBench evaluation gives it: the task's tool and scale, the goals as a fixed trajectory, and the task's start pose
  with the arm's higher start, on its default table. This differs from the world-model methods' training in three ways,
  which follow from its code: the tool starts without position noise (theirs is shifted by up to 0.1 m), there is no
  nail, and the curriculum is its own. It trains the mallet's two tasks to epoch 21,696 (8.53G frames). The world models' 41M steps fall at epoch 104, with no
  checkpoint; with `save_frequency=339`, its checkpoints fall every 133.3M frames.

SimToolReal's released generalist is reported beside them as a reference. It is trained on procedural shapes and run
zero-shot with its own arm moving average of 0.1, so its budget and training tasks differ.

## Measures

**Goals, DexToolBench's protocol** (`dextoolbench/eval_isaacsim.py`). The table has no nail, the tool's start is raised by
0.03 m, and there is no randomization, delay or push. A goal is reached when the largest distance between the tool's
keypoints and the goal's is at most 0.01 m × 1.5 for one step. The score is the fraction of the task's goals reached.
Each task runs 10 episodes: the first from the task's start pose, and nine with the tool's start shifted by up to 1 cm in
x and y (seed 0), the same in every simulator. `ndm_gym.evaluate_sharpa` scores the world-model policies in MuJoCo-Warp.
`simtoolreal/isaacsim_policy_check.py` and `simtoolreal/mujoco_policy_check.py` score SimToolReal's policies in Isaac Sim
and in the study's MuJoCo scene.

**Goals within 4.5 cm:** the same episodes, with one looser tolerance for every run, at which a tool that nobody touches
reaches no goal (`evaluate_sharpa --untouched`); at the curriculum's 6.8 and 7.5 cm, it reaches 2.5 to 4.7% of the
goals. The runs not in the comparison are also given at their own training tolerance.

**Strikes:** on `swing_down`'s strike table, the strike goals struck, and the goal fraction with each strike required. An
episode's goals then count up to the first strike goal it reached without a strike (`episode_strikes` in `strike.py`).
Both come from the same episodes for every policy, in which the goals advance without the gate. A `--strike` policy sees
the gate and can swing again when it holds the next goal back, so its episodes are also run with the gate on, and
reported apart.

**Checkpoints:** each run's last checkpoint. Earlier checkpoints are scored where the results say so.

## Reproduce

Put SimToolReal's checkout, at the commit above, in `data/simtoolreal`. Then build the scenes, train a run and evaluate it:

```bash
for t in claw_hammer mallet_hammer; do for k in strike plain; do
  python benchmarks/sharpa_tool_use/build_scene.py --simtoolreal data/simtoolreal --tool $t --table $k --out data/sharpa_tool_use
done; done
python -m ndm_gym.train_sharpa --algo supermimic --tool mallet_hammer --task swing_down --strike --num_envs 2048 \
  --iterations 20000 --lr_decay_iters 20000 --seed 0 --log_dir logs/mallet_down_sm_strike
python -m ndm_gym.evaluate_sharpa --ckpt logs/mallet_down_sm_strike/last.pt --table strike --out mallet_down_sm_strike.json
```

The variants:

- `--algo supertrack` trains SuperTrack;
- `--task swing_side`, without `--strike`, trains the other task;
- `--iterations 65000 --tol_threshold 26` (23 for `swing_side`) gives SuperMimic's 133M-step runs, not compared;
- `evaluate_sharpa --tolerance 0.045` scores at 4.5 cm, `--untouched` with no policy (the robot holds its start
  targets), and `--table plain` on the table without the nail.

SimToolReal's recipe runs in its Isaac Sim environment (its `docs/isaacsim_installation.md`), from its checkout:

```bash
OMNI_KIT_ACCEPT_EULA=YES python ../../benchmarks/sharpa_tool_use/simtoolreal/train_task.py --tool mallet_hammer \
  --task swing_down --out ../../logs/mallet_down_simtoolreal -- --headless env.scene.num_envs=24576 \
  agent.params.config.expl_coef_block_size=4096 agent.params.seed=0 agent.params.config.save_frequency=339 \
  agent.params.config.max_epochs=21696
python ../../benchmarks/sharpa_tool_use/simtoolreal/isaacsim_policy_check.py --policy <dir> --tool mallet_hammer \
  --task swing_down --episodes 10 --start_noise 0.01 --arm_moving_average 1.0 --out result.json
```

- `<dir>` holds a checkpoint as `model.pth` beside SimToolReal's released `config.yaml`, whose network and player
  settings are those of the training.
- `mujoco_policy_check.py --scene ../../data/sharpa_tool_use/mallet_hammer_plain_table.xml` takes the same arguments. It
  runs on the CPU in SimToolReal's own environment.
- `render_strike.py` renders a run recorded with `evaluate_sharpa --record` or the policy checks' `--record`.

## Not covered by these results

- More than one seed, and SuperTrack past 41M simulator steps.
- SimToolReal's recipe on the claw hammer, and on the strike table.
- Training on Saw and Cut, and their forces: resistance on the stroke, a cut depth and a minimum pressing force.
- The world models' force errors, and the grip forces during strikes.
- Perturbed starts beyond the 1 cm shifts of DexToolBench's protocol.
- The generalist regime (training on procedural shapes), DexToolBench's other tool types, and real hardware.

## Related work in this repository

- **Adroit Hammer** ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11), [task](../../docs/tasks/adroit_suite.md)): the
  Adroit hand drives a nail to a goal within 10 mm, tracking a DAPG demonstration of the whole hand. Here the robot is the
  KUKA arm with the Sharpa hand, the reference is the tool's poses alone, and a minimum strike speed and impulse are
  measured.
- **Hand-object tracking** ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
  [#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
  [#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18)): a floating palm tracks a reference of the hand and a free object.
- **Manipulation demonstration tracking** ([#10](https://github.com/Frank-ZY-Dou/ndm-gym/pull/10)): Panda arms with
  grippers on robomimic's demonstrations, the library's fixed-base arms.
- **HDMI's human-object interaction** ([task](../../docs/tasks/hoi.md), [design](../../docs/hoi_design.md)): the world
  models predict contact forces, and SuperTrack's `--st_contact_force` counts a predicted force's shortfall below a
  minimum. The strike's terms follow them.

## Licences

- **SimToolReal's code and DexToolBench's hammer trajectories:** MIT, in its repository at the commit above. Its assets
  carry their own licences where it lists them (`assets/licenses/`: the KUKA iiwa model's BSD 2-Clause, and YCB's). The
  study's scenes are built from a local checkout and are not redistributed.
- **SimToolReal's released policy:** `pretrained_policy.zip` from `download.cs.stanford.edu/juno/simtoolreal/`, checked
  against the SHA-256 in [results.md](results.md); not redistributed.
- **Isaac Sim:** NVIDIA's Omniverse licence, accepted by whoever installs it.
