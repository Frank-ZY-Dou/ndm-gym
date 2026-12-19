# Tool use with a Sharpa hand on a KUKA arm

A KUKA iiwa14 arm with a left Sharpa HA4 hand picks up a tool and moves it through a sequence of goal poses: DexToolBench's
hammer tasks, with SimToolReal's reward, goal advance and action (K. Kedia, T. G. W. Lum, J. Bohg, C. K. Liu,
[arXiv:2602.16863](https://arxiv.org/abs/2602.16863); code [tylerlum/simtoolreal](https://github.com/tylerlum/simtoolreal),
MIT). The scene runs on MuJoCo-Warp directly (`ndm_gym/sim/rigid/sharpa_sim.py`). One policy learns one task. The study
that uses it, its baseline and its results are in [`benchmarks/sharpa_tool_use/`](https://github.com/Frank-ZY-Dou/ndm-gym/tree/main/benchmarks/sharpa_tool_use).

```bash
pip install -e '.[hand]'                                    # MuJoCo-Warp
# SimToolReal's checkout in data/simtoolreal (its robot, tools and DexToolBench's trajectories), then the scenes:
python benchmarks/sharpa_tool_use/build_scene.py --tool claw_hammer --table strike   # and --table plain, and mallet_hammer
python -m ndm_gym.train_sharpa --algo supertrack --tool claw_hammer --task swing_down --log_dir logs/claw_down_st
python -m ndm_gym.evaluate_sharpa --ckpt logs/claw_down_st/last.pt --episodes 10            # DexToolBench's protocol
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
- **SuperMimic** maximizes the imagined return of SimToolReal's reward with a critic.

**Evaluation** (`ndm_gym.evaluate_sharpa`) follows DexToolBench's protocol:
- the table without the nail;
- no noise but a shift of up to 1 cm of the tool's start in x and y;
- a goal is reached within 1 cm × 1.5 for one step;
- the score is the fraction of goals reached.

No named configuration (`--config`) is measured yet.
