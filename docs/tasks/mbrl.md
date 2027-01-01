# mbrl-lib's planner on a world model

A sampling planner scores hundreds of candidates at every step. On a simulator, each candidate's control step runs its
physics steps, each with collision detection and a constraint solver. On a world model it is one network evaluation for
all candidates at once, whose cost grows slowly with their number.

At one world only that evaluation's latency is left, and a CPU core is as fast or faster. Here
[mbrl-lib](https://github.com/facebookresearch/mbrl-lib)'s CEM controller plans PETS' cart-pole and pusher on the world
model of each task's MuJoCo model.

**SuperTrack and SuperMimic plan 9.9–20.9× faster than MuJoCo Warp.** Both reached the return threshold on 28 of 30 pusher plans.
[How does RWM do on the same tasks?](#planning-with-a-state-adapter)

| goal | configuration | cart-pole | pusher |
|---|---|---:|---:|
| planning time, not engineered: s a step | SuperTrack's model | 0.0151 | 0.0303 |
| | SuperMimic's model, level | 0.0150 | 0.0286 |

SuperTrack uses an acceleration model and SuperMimic an increment model. Both are MLPs as bf16 copies.

## Results

| | CPU MuJoCo, 16 processes | MuJoCo Warp | SuperTrack's model | SuperMimic's model |
|---|---:|---:|---:|---:|
| **cart-pole** | | | | |
| planning time of a step, s&nbsp;↓ | 1.566 | 0.314 | 0.0151 | 0.0150 |
| times faster than CPU MuJoCo&nbsp;↑ | | | 103.8 | 104.3 |
| times faster than MuJoCo Warp&nbsp;↑ | | | 20.8 | 20.9 |
| plans at the bar&nbsp;↑ | | | 30 of 30 | 30 of 30 |
| of 10, fit seeds 0 / 1 / 2 | | | 10 / 10 / 10 | 10 / 10 / 10 |
| **pusher** | | | | |
| planning time of a step, s&nbsp;↓ | 0.950 | 0.300 | 0.0303 | 0.0286 |
| times faster than CPU MuJoCo&nbsp;↑ | | | 31.3 | 33.2 |
| times faster than MuJoCo Warp&nbsp;↑ | | | 9.9 | 10.5 |
| plans at the bar&nbsp;↑ | | | 28 of 30 | 28 of 30 |
| of 10, fit seeds 0 / 1 / 2 | | | 10 / 8 / 10 | 8 / 10 / 10 |

PETS' cart-pole and pusher at `control_env.py`'s PETS settings: seconds per executed step on one A100 80GB SXM4, the
median over planner seeds 0-2, both world models timed in one session
([results](../../benchmarks/mbrl_lib/results.md)).

- **Plans at the bar:** three fits per model, planner seeds 10-19, which no recording used. The threshold is the lowest of the 20
  simulator returns minus 5 % of their mean's magnitude.
- **The pusher's planning time,** each episode's median: SuperTrack's 30.2-30.4 ms, SuperMimic's 28.4-31.7 ms a step. The
  slow plans are in mbrl-lib's CEM work on the CPU, not in the world models.
- **The step alone** at 4,096 worlds is 17.7x (cart-pole) and 8.7x / 8.8x (pusher) faster than MuJoCo Warp's; at one
  world it is no faster than one CPU process.

At 4,096 worlds the two models' steps are within 1.2 % of each other. Their pusher planning times differ by less than
the variation between runs of one model.

## Planning with a state adapter

We timed the planner again with all three models. The adapter converts RWM's predictions to the state the planner needs.
It accounts for 10.9% of a model step on both tasks. RWM's network runs unchanged in float32.

| mbrl-lib | SuperTrack | SuperMimic | RWM + adapter |
|---|---:|---:|---:|
| cart-pole, speedup | 20.5× | 20.8× | 5.8× |
| pusher, speedup | 10.0× | 10.4× | 5.4× |
| cart-pole, plans at the threshold | 30 of 30 | 30 of 30 | 30 of 30 |
| pusher, plans at the threshold | 28 of 30 | 28 of 30 | 7 of 30 |

- **Time.** Each speedup uses MuJoCo Warp in the same session on one A100 80GB SXM4. We timed planner seeds 0–2.
- **Returns.** Each model used ten other planner seeds on three fits. Every plan ran in CPU MuJoCo.
  The threshold was 162.3 on cart-pole and −72.9 on pusher.

We timed RWM on the first pusher fit. Its three timed plans missed the threshold. For the return test, all three models
trained again with four extra recordings per fit. RWM reached the threshold on 3, 2 and 2 of the ten plans per fit.
[Times and individual returns](../../benchmarks/mbrl_lib/results.md#planning-with-a-state-adapter).

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/mbrl/grid.webp" alt="mbrl-lib's controller planning on a world model: the cart-pole swinging up and balancing, the pusher pushing the puck onto its goal" width="804"/></p>
<p align="center"><i>mbrl-lib's CEM controller planning on a world model, each plan executed in MuJoCo, at half speed; the pusher's goal in red.<br>One episode per task (planner seeds 10 and 17), recorded on a CPU.</i></p>
<p align="center"><sub>Renders of mbrl-lib's cartpole.xml and pusher.xml (MIT) in this library's look (<a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">see NOTICE</a>).</sub></p>

## How the planner is run

[mbrl-lib](https://github.com/facebookresearch/mbrl-lib) (MIT) ships a true-dynamics controller,
`mbrl/diagnostics/control_env.py`: CEM over action sequences, each candidate scored by rolling out the environment's own
MuJoCo model in a pool of CPU processes. Here its candidates are scored on this library's world model of the same MuJoCo
model (`ndm_gym.worldmodels.mjcf`) or on MuJoCo Warp.

Every plan still executes on CPU MuJoCo, the controller's own environment, and no file of mbrl-lib's is changed. These
are results of mbrl-lib's controller, not of PETS, whose models are learned ensembles.

- **World models:** MLPs fitted by the same rule on the same recordings, run as bf16 copies, each with its step as one CUDA graph. The
  pusher's models are fitted again after one round of four plans on each model's own first fit. Their steps share one code path and differ
  in the last operation: an acceleration integrated, an increment applied.
- **What differs:** the fitting recipe (the stop rule, the pusher's contact inputs and its round) was developed on
  SuperTrack's acceleration model and applied to SuperMimic's increment model unchanged.

    The acceleration model also has an option of its own, `--accel_mean_velocity`: its position advances with the mean
    velocity of the step's physics steps. The increment model has no counterpart.

The setup, the returns, the fits and the step's timing alone are in the
[results](https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/mbrl_lib/results.md).

## Setup

mbrl-lib at `3f93ccc` runs in an environment of its own, with torch and this library importable.
`benchmarks/mbrl_lib/scripts/setup_env.sh` builds it with uv from the pinned versions the results were measured with
(Python 3.12, MuJoCo and MuJoCo Warp 4.0.1, Warp 1.19.0, torch 2.14.1), beside mbrl-lib's own environment (MuJoCo 2.3.3).

```bash
bash benchmarks/mbrl_lib/scripts/setup_env.sh "$PWD"
# the controller with its candidates on mbrl-lib's pool of CPU MuJoCo processes, on MuJoCo Warp and on a fit of the world model
python -m ndm_gym.wmbench.plan_mbrl --env pets_cartpole --setting pets --own_mujoco --sim cpu --num_processes 16 --out plan_cpu.json
python -m ndm_gym.wmbench.plan_mbrl --env pets_cartpole --setting pets --own_mujoco --sim warp --out plan_warp.json
python -m ndm_gym.wmbench.plan_mbrl --env pets_cartpole --setting pets --own_mujoco --sim ndm --ndm fit.pt --fused --out plan_ndm.json
```

`--own_mujoco` steps the models as mbrl-lib's own MuJoCo steps them. Hopper and Walker2d need local-coordinate copies of
gymnasium's models, made once in mbrl-lib's own environment (`python tools/convert_mbrl_models.py`, then
`--local_models data/mbrl_models`); `setup_env.sh` makes them.

## The pipeline

| step | module | what it does |
|---|---|---|
| record | `ndm_gym.wmbench.collect_mbrl` | the CPU planner's candidate rollouts at recorded plan starts and its executed trajectory, replayed on CPU MuJoCo |
| fit | `ndm_gym.wmbench.fit_mjcf` | a world model of the environment's MuJoCo model on the recordings, one step per control step (`--substeps`): SuperTrack's accelerations (`--wm_param accel`) or SuperMimic's increments (`--wm_param increment`) |
| plan | `ndm_gym.wmbench.plan_mbrl` | `control_env.py`, unmodified, with `--sim cpu`, `warp` or `ndm` (the fit of `--ndm`) |
| time | `ndm_gym.wmbench.speed_mbrl` | the model's control step alone on CPU MuJoCo, on MuJoCo Warp and on the world model, from recorded states |
| check | `ndm_gym.wmbench.check_mbrl_rewards` | the batched rewards and terminations against the environments' own step |

`ndm_gym.sim.mbrl_envs` builds the environments as `control_env.py` does, and `ndm_gym.sim.mbrl_ndm` runs the batched
rollouts on MuJoCo Warp and on the world model with the environments' rewards and terminations. The commands for both
tasks and both world models are in the results'
[Reproducing](https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/mbrl_lib/results.md#reproducing).
