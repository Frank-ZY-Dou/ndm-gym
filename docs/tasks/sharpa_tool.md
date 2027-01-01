# Tool use with a Sharpa hand on a KUKA arm

Contributed by [TimSong412](https://github.com/TimSong412) ([#27](https://github.com/Frank-ZY-Dou/ndm-gym/pull/27)).

A KUKA iiwa14 arm with a left Sharpa HA4 hand picks up a tool and moves it through a sequence of goal poses: DexToolBench's
hammer tasks, with SimToolReal's reward, goal advance and action (K. Kedia, T. G. W. Lum, J. Bohg, C. K. Liu,
[arXiv:2602.16863](https://arxiv.org/abs/2602.16863); code [tylerlum/simtoolreal](https://github.com/tylerlum/simtoolreal),
MIT). On `swing_down`, `--strike` also requires the hammer to strike a nail at least 1 m/s fast, with an impulse of at
least its mass × 1 m/s. The scene runs on MuJoCo-Warp directly (`ndm_gym/sim/rigid/sharpa_sim.py`). One policy learns
one task.

| goal | configuration | result |
|---|---|---|
| goals within DexToolBench's 1 cm, the four hammer tasks, 41M simulator steps | SuperTrack and SuperMimic, 2,048 worlds, seed 0 | 0.0% / 0.0% on every task |
| goals within 4.5 cm, where a tool nobody touches reaches none, the four tasks, 41M steps | SuperTrack and SuperMimic, seed 0 | 0.0% to 7.0% (claw hammer `swing_down`) / 0.0% to 3.1% (mallet `swing_down --strike`) |
| strike goals struck at 4.5 cm, `swing_down --strike`, claw hammer and mallet, 41M steps | SuperTrack and SuperMimic `--strike`, seed 0 | claw hammer 0 / 30, mallet 0 / 20 / claw hammer 0 / 30, mallet 0 / 20 |
| goals within 1 cm, the mallet's two tasks | SimToolReal's recipe, seed 0 | 0.0% / 0.0% at 133M frames; 77.8% / 99.7% at 8.53G (Isaac Sim) |

No policy reaches a goal within 1 cm at 41M simulator steps, nor SimToolReal's recipe at three times that; it reaches
77.8% and 99.7% at 8.53G frames. The study, its SimToolReal baseline and every result are in
[`benchmarks/sharpa_tool_use/`](https://github.com/Frank-ZY-Dou/ndm-gym/tree/main/benchmarks/sharpa_tool_use)
([results](https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/sharpa_tool_use/results.md)).

## Results

The last checkpoint of each run at 41M simulator steps (20,000 iterations, 2,048 worlds), scored on DexToolBench's
protocol in MuJoCo-Warp: 10 episodes, the tool's start shifted by up to 1 cm after the first. Mean percentage of goals
reached within 1 cm, and within 4.5 cm, where a tool that nobody touches reaches none (`evaluate_sharpa --untouched`),
seed 0, one GPU per run (an L40S for the `--strike` runs, a 45 GB MIG slice of a B200 for the others):

| tool · task | SuperTrack, 1 cm | SuperMimic, 1 cm | SuperTrack, 4.5 cm | SuperMimic, 4.5 cm |
|---|---:|---:|---:|---:|
| claw hammer · `swing_down` | 0.0 | 0.0 | 7.0 | 0.0 |
| claw hammer · `swing_down --strike` | 0.0 | 0.0 | 0.0, 0 / 30 struck | 0.0, 0 / 30 struck |
| claw hammer · `swing_side` | 0.0 | 0.0 | 0.0 | 0.0 |
| mallet · `swing_down` | 0.0 | 0.0 | 0.0 | 0.3 |
| mallet · `swing_down --strike` | 0.0 | 0.0 | 0.0, 0 / 20 struck | 3.1, 0 / 20 struck |
| mallet · `swing_side` | 0.0 | 0.0 | 0.0 | 2.2 |

No policy reaches a goal within 1 cm. Within 4.5 cm, the highest scores are SuperTrack's 7.0% on the claw hammer's
`swing_down` without the strike and SuperMimic's 3.1% on the mallet's with it, the first goal of 36 in every episode and
the second in one. No `--strike` policy gets as far as a strike goal, so none is struck.

The clips show the first evaluation episode (no start shift) of each mallet run's last checkpoint at 4.5 cm, their first
10 seconds. They were recorded in a separate evaluation, whose episodes are not identical to the scored ones: the GPU
simulation is not deterministic.

- **SuperTrack, `swing_down`:** no goal. The hand pushes the mallet across the table without lifting it, until its head
  hangs over the edge.
- **SuperMimic, `swing_down`:** the first two of the 36 goals. The hand tips the mallet up and holds it loosely, then drops
  it beside the nail. The mallet touches the nail as it falls and lies there, long before the first strike goal (22).
- **SuperTrack, `swing_side`:** no goal. The hand rests on the handle, and the mallet stays on the table.
- **SuperMimic, `swing_side`:** no goal. The hand tips the mallet up, drops it within a second and moves away.

<table>
<tr><td><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/sharpa_tool/swing_down_supertrack.webp" alt="SuperTrack on the mallet's swing_down"/></td>
<td><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/sharpa_tool/swing_down_supermimic.webp" alt="SuperMimic on the mallet's swing_down"/></td></tr>
<tr><td><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/sharpa_tool/swing_side_supertrack.webp" alt="SuperTrack on the mallet's swing_side"/></td>
<td><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/sharpa_tool/swing_side_supermimic.webp" alt="SuperMimic on the mallet's swing_side"/></td></tr>
</table>

SuperTrack, left; SuperMimic, right. Top: `swing_down` with the strike; bottom: `swing_side`.

## Commands

```bash
pip install -e '.[hand]'                                    # MuJoCo-Warp
# SimToolReal's checkout in data/simtoolreal (its robot, tools and DexToolBench's trajectories), then the scenes:
python benchmarks/sharpa_tool_use/build_scene.py --simtoolreal data/simtoolreal --tool mallet_hammer --table strike \
  --out data/sharpa_tool_use                                # and --table plain, and claw_hammer
python -m ndm_gym.train_sharpa --algo supertrack --tool mallet_hammer --task swing_down --strike --num_envs 2048 \
  --iterations 20000 --lr_decay_iters 20000 --seed 0 --log_dir logs/mallet_down_st
python -m ndm_gym.evaluate_sharpa --ckpt logs/mallet_down_st/last.pt               # DexToolBench's protocol
python -m ndm_gym.evaluate_sharpa --ckpt logs/mallet_down_st/last.pt --table strike   # with each strike required
```

## Scene

`benchmarks/sharpa_tool_use/build_scene.py` converts SimToolReal's robot (7 arm joints and 22 finger joints, 29 position
servos with its gains and limits), its table and the tool to one MJCF at a 1/240 s physics step; a 60 Hz control step holds
the targets for four physics steps. `--table strike` moves SimToolReal's nail under the spot where `swing_down`'s head
dips, so that the head meets it; `--table plain` is DexToolBench's evaluation table without the nail.
`ndm_gym/robots/sharpa_scene.py` reads what the task needs of the scene.

| tool | task | goals | scene for training |
|---|---|---:|---|
| claw hammer (48 g) | `swing_down` | 37 | strike table |
| claw hammer | `swing_side` | 40 | table without the nail |
| mallet (333 g) | `swing_down` | 36 | strike table |
| mallet | `swing_side` | 32 | table without the nail |

## Task

`ndm_gym/tasks/sharpa_tool.py`. The state is MuJoCo's `(qpos, qvel)` of the scene. The task carries its own state beside it
(`ToolState`), through the simulator's steps and the world model's imagined steps alike:

- the previous targets;
- the goal index;
- the steps near the current goal;
- the best-so-far keypoint and fingertip distances;
- the lift flag;
- the tool's start height.

- **Action** (SimToolReal's): absolute targets for the hand's joints with a moving average of 0.1, and for the arm a
  change of at most 1.5 rad/s · dt per step with a moving average. The arm's moving average is 1.0 here (SimToolReal: 0.1)
  so that a strike can reach 1 m/s; `--arm_moving_average` sets it.
- **Reward** (SimToolReal's `compute_rewards`, times 0.01):
  - before the lift: the fingertips' progress toward the tool, and the tool's height;
  - at the lift threshold: a one-time bonus;
  - after the lift: the keypoints' progress toward the goal, and a bonus per step near the goal;
  - always: L1 penalties on the joint speeds.
- **Goal advance:** a goal is reached after 10 steps (not consecutive) with the keypoints' largest distance within the
  tolerance × 1.5. The tolerance follows SimToolReal's curriculum: it starts at 7.5 cm and is multiplied by 0.9 down to 1 cm
  when the episodes reach three goals on average.
- **Episode:**
  - **Start:** the tool at the task's start pose raised by 3 cm, with SimToolReal's start noise.
  - **End:** when the tool falls below 0.1 m, when a fingertip is 1.5 m from it, when every goal is reached, or after
    600 steps without a goal.
- **Nail impulse:** on a scene with the nail, the simulator sums each physics step's normal force between the tool and
  the nail over the control step, inside the physics' CUDA graph, and the replay keeps it.

## The strike (`--strike`)

On `swing_down` on the strike table, `--strike` adds the study's force requirement: each strike goal is to be struck
(`StrikeSpec`, from the scene with `robots.sharpa_scene.striking_point` and `nail_top`). The strike measure
(`benchmarks/sharpa_tool_use/strike.py`) works as follows:

- **A strike:** it starts at a control step with impulse on the nail after a step without.
- **Its impulse:** the sum over its first two steps.
- **Its speed:** the striking point's downward speed before its first step.
- **When it counts:** at least 1 m/s fast and J_min strong, where J_min is the tool's mass × 1 m/s (0.048 N·s for the claw
  hammer, 0.333 N·s for the mallet).
- **Struck:** a strike goal is struck by a strike that counts while it, or the goal after it, is current (at the start
  of the strike's first step). Strike goals must be at least two goals apart, so that no strike counts for two.
- **The gate:** the goal after a strike goal is not near until the strike goal is struck.

The strike's state (the striking point's speed, the steps in contact, the current strike's impulse and speed, the struck
flag) is carried in `ToolState`.

**Reward.** While the strike goal is not struck, the reward adds three terms (`ToolCfg`, on SimToolReal's scale, not tuned):
- the striking point's downward speed up to 1 m/s, within 10 cm of the nail's top (20 a step at 1 m/s);
- the impulse of a strike at least 1 m/s fast, up to J_min (200 for J_min);
- a bonus of 200 when the goal is struck.

**Observation.** The policy also sees the striking point about the nail, its speed, and the strike goal's flags.

**Impulse model.** In imagination the impulse comes from `ImpulseModel`, a small network fit beside the world model on the
replay's transitions:
- Its inputs are the striking point about the nail, its velocity, and the tool's angular velocity and rotation, before
  and after the step.
- It predicts whether the tool touches the nail (a classifier with the two classes weighted alike), and how hard (on the
  steps in contact).
- Where it predicts no contact, the impulse is zero.

**Each method's terms.** SuperMimic's reward then holds the strike's terms. SuperTrack's errors add, while the goal is not
struck, the striking point's speed shortfall below 1 m/s within 10 cm of the nail, and the strike's impulse so far (the
predicted impulse of this step included) short of J_min, each as a fraction. Both methods count a strike's impulse as the
evaluation does: over the first two steps of a strike at least 1 m/s fast, by the goal current at its start.

**Log.** The trainer logs the strike goals struck per 1,000 steps, and the impulse model's recall, false-positive rate and
mean error on the steps in contact, in units of J_min.

**Evaluation.** `evaluate_sharpa --table strike` measures the strikes as the stage-2 checks do, for any policy, with
`strike.py`'s `Strikes` and `episode_strikes`. A strike goal counts as struck only if `Strikes.struck_between` finds a
strike at least 1 m/s fast and J_min strong while the strike goal or the goal after it is current, so a slow push past
J_min fails. The goals advance without the gate, and each episode reports three measures, for every policy alike:
- DexToolBench's goal fraction;
- the goal fraction with each strike required: the goals up to the first strike goal reached without a strike;
- the strike goals struck.

A policy trained with `--strike` sees the gate and can swing again when it holds the next goal back, so its episodes are
also run with the gate on. Their two strike measures are reported apart (`gated_*`), still decided by
`Strikes.struck_between`; they are not comparable with a policy that cannot see the gate.

## Methods

`ndm_gym/algos/sharpa_algos.py`, after the robomimic task's.

**World model.** Both methods use the scene's generalized-coordinate world model (`MjcfWorldModel`) over one control
step, fit on 8-step windows of the simulator's transitions:
- SuperTrack's predicts accelerations;
- SuperMimic's predicts increments.

**Policy.** Both methods train the policy through 16-step imagined rollouts from replayed states, with the task's state
carried by the task's own transition:
- **SuperTrack** minimizes the reward's differentiable counterparts: before the lift, the fingertips' distances and the
  height still to lift; after it, the keypoints' largest distance to the goal; always, the joint speeds. Each is weighted
  by SimToolReal's scale of the matching term.
- **SuperMimic** maximizes the imagined return of SimToolReal's reward with a critic. Each imagined step's reward is
  clipped to that of five steps near the goal, either way, and the critic's values and targets to the clipped rewards'
  discounted sum (`REWARD_CLIP`): unclipped, the critic diverged on imagined states far from the replay's (claw hammer
  `swing_side`, value loss 1.3e6 by iteration 1,000).

**Evaluation** (`ndm_gym.evaluate_sharpa`) follows DexToolBench's protocol:
- the table without the nail;
- no noise but a shift of up to 1 cm of the tool's start in x and y;
- a goal is reached within 1 cm × 1.5 for one step;
- the score is the fraction of goals reached.

**Interaction count.** `sim_steps`, in the log and in every checkpoint, counts every control step of every world. That
includes the warmup at each start: a `--resume` refills the replay, which is not saved. The count carries across
`--resume`, as SimToolReal's rl_games counts and saves its frames.

No named configuration (`--config`) is defined for this task.
