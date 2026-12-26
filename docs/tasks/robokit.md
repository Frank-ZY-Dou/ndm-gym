# RoboKit's planner on a world model

[RoboKit](https://github.com/openrobokit/robokit)'s sampling MPC plans on the world model of the example's MuJoCo model,
and each plan executes on MuJoCo Warp. Planning time is the simulator's steps plus the planner's own share (2 s, 2 s and
9 s with a simulator whose step does nothing), so a 3.2-10.0x faster step plans 1.8-3.0x faster.

**On either world model the three examples plan 1.8-3.0x faster than on MuJoCo Warp, and every plan passes the example's own check;
the two are level (their planning times within 1 s).**

| goal | configuration | G1 box carrying | G1 climbing | Go2 jumping |
|---|---|---:|---:|---:|
| planning time, not engineered: times faster | SuperTrack's model | 3.0 | 1.8 | 2.1 |
| | SuperMimic's model, level | 3.0 | 1.8 | 2.2 |

SuperTrack uses an acceleration model and SuperMimic an increment model. Both are MLPs as bf16 copies.

## Results

| | MuJoCo Warp | SuperTrack's model | SuperMimic's model |
|---|---:|---:|---:|
| **simulation step, ms&nbsp;↓** | | | |
| G1 box carrying | 1.81 | 0.18 | 0.21 |
| G1 climbing | 1.32 | 0.35 | 0.28 |
| Go2 jumping | 0.69 / 0.68 | 0.21 | 0.21 |
| **the step, times faster&nbsp;↑** | | | |
| G1 box carrying | | 10.0 | 8.7 |
| G1 climbing | | 3.8 | 4.8 |
| Go2 jumping | | 3.2 | 3.3 |
| **planning time, s&nbsp;↓** | | | |
| G1 box carrying | 9 | 3 | 3 |
| G1 climbing | 7 | 4 | 4 |
| Go2 jumping | 65 | 31 | 30 |
| **plans that pass&nbsp;↑** | | | |
| each task | 10 of 10 | 20 of 20 | 20 of 20 |

On Go2 jumping, MuJoCo Warp was timed beside each of the two models.

G1 box carrying / G1 climbing / Go2 jumping; one A100 40GB SXM4, the median over the planner's seeds 0-9 run twice, one fit
of each world model per task (fit seed 0). SuperTrack's model on G1 box carrying was timed over seeds 0-9 once, in a
session of its own; its 20 plans were counted in two earlier runs ([details](../../benchmarks/robokit_ndm/results.md)).

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/grid.webp" alt="RoboKit's G1 box carrying, G1 climbing and Go2 jumping, planned on the world model" width="100%"/></p>
<p align="center"><sub>In translucent blue, the example's reference: the motion the G1 tracks and the box's, and Go2's foot targets. G1 box carrying tracks an OMOMO clip: for non-commercial illustration only (<a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">see NOTICE</a>).</sub></p>

<details markdown="1">
<summary>Each clip by itself</summary>

| G1 box carrying | G1 climbing | Go2 jumping |
|---|---|---|
| ![A G1 carrying a box, planned on the world model](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/g1_carry.webp) | ![A G1 climbing a box, planned on the world model](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/g1_climb.webp) | ![A Go2 jumping between targets, planned on the world model](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/go2_jump.webp) |

The world model in the planner, MuJoCo Warp executing.

</details>

## How the planner is run

[RoboKit](https://github.com/openrobokit/robokit) (MIT) plans with sampling MPC over batched MuJoCo Warp rollouts. Here its
planner's simulator is this library's world model of the same MuJoCo model (`ndm_gym.worldmodels.mjcf`): RoboKit's examples
run unmodified, their simulator class swapped at run time, and every plan still executes on MuJoCo Warp.

One A100 40GB SXM4, the planner's own worlds (2,047 for the G1s, 1,228 for Go2), the median over twenty plans (the planner's
seeds 0-9, twice; SuperTrack's model on G1 box carrying: ten, seeds 0-9 once); each plan read by the example's own check;
SuperTrack's acceleration model and SuperMimic's increment model, one fit per task and model (fit seed 0). The method and every command are in the
[results](https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/robokit_ndm/results.md).

## Setup

RoboKit at `736f112` in its own environment, with torch and this library importable. The results were measured with
Python 3.12, mujoco and mujoco-warp 4.0.1, warp-lang 1.19.0 and torch 2.14. The examples fetch their own assets (robot
models, motion clips) on first use.

```bash
git clone https://github.com/openrobokit/robokit && git -C robokit checkout 736f112
# in RoboKit's environment (its own installation instructions), with torch installed:
pip install -e /path/to/ndm-gym --no-deps
EX=robokit/src/robokit/examples/sim_mpc
```

## The pipeline

```bash
# 1. record the example as published, planner seeds 0-2 (seed 2 held out): 64 of its rollout worlds and the executed trajectory
for s in 0 1 2; do python -m ndm_gym.wmbench.collect_robokit --example $EX/03_g1_climb.py --out data/g1_climb_s$s --record 64 --seed $s; done
# 2. fit SuperTrack's acceleration model with LayerNorm on seeds 0 and 1; held-out errors after 1, 8, 20 and 40 steps
python -m ndm_gym.wmbench.fit_mjcf --model data/g1_climb_s0_planner0.mjb \
  --train data/g1_climb_s0_rollout_dt20.npz data/g1_climb_s1_rollout_dt20.npz \
  --test held=data/g1_climb_s2_rollout_dt20.npz executed=data/g1_climb_s2_executed0.npz \
  --steps 20000 --batch 512 --window 8 --compile --cut 300 --eval_every 2000 --eval_k 1 8 20 40 \
  --out fits/rfit_g1_climb_dt20_acc_ln.csv --save fits/rfit_g1_climb_dt20_acc_ln.pt
# 3. time the world model's step inside the planner's simulator against MuJoCo Warp's, restarting from the executed
#    states every horizon as the planner does
python -m ndm_gym.wmbench.speed_mjcf --meta data/g1_climb_s0.json --states data/g1_climb_s2_executed0.npz --nworld 2047 8192 \
  --what physics ndm ndmsim --dtype bf16 --ckpt fits/rfit_g1_climb_dt20_acc_ln.pt --derived kinematics sensor_pos \
  --reset_every 40 --out speed.csv
# 4. plan on the world model (planner seeds 0-9); the plan executes on MuJoCo Warp
python -m ndm_gym.wmbench.plan_robokit --example $EX/03_g1_climb.py --seed 0 --ndm 0.02=fits/rfit_g1_climb_dt20_acc_ln.pt \
  --dtype bf16 --derived kinematics sensor_pos --save_executed runs/g1_climb.npz --out runs/g1_climb.json
# 5. the example's reference (no planning), then a render of the executed motion with it in blue
python -m ndm_gym.wmbench.plan_robokit --example $EX/03_g1_climb.py --save_reference runs/g1_climb_ref.npz --out runs/ref.json
MUJOCO_GL=egl python tools/render_robokit.py runs/g1_climb.npz g1_climb.webp --reference runs/g1_climb_ref.npz \
  --azimuth 45 --distance 2.9 --elevation -13 --lookat_z 0.8
```

Go2 jumping and G1 box carrying: the [results](https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/benchmarks/robokit_ndm/results.md#reproducing)'
settings. `plan_robokit` without `--ndm` plans as the example does, on MuJoCo Warp; with `--null`, on a simulator whose
step does nothing (the planner's own share of the time).

## How it works

- **The world model** (`worldmodels.mjcf.MjcfWorldModel`) reads an `MjModel` once (`MjcfLayout`: free, ball, hinge and
  slide joints; joint and fixed-tendon actuators with a fixed gain and an affine or no bias; joint equalities, which
  every step then satisfies exactly) and predicts one step of the generalized coordinates (qpos, qvel) from the
  controls.

    SuperTrack's parameterization predicts the accelerations and integrates them as MuJoCo's semi-implicit Euler does;
    SuperMimic's predicts the step's increments. The inputs do not depend on the robot's heading and horizontal
    position, and the error is taken in the tangent space, in units of one true step's spread.

- **The planner's simulator** (`sim.robokit_ndm.ndm_sim`) is a subclass of RoboKit's `MjWarpSim` whose step runs the
  world model's bf16 inference copy as one CUDA graph inside RoboKit's captured rollouts, plus the MuJoCo Warp stages
  the task's costs read (`--derived`).

    A step length without a world model is an error; `--physics` names step lengths that run MuJoCo Warp's own step
    instead (a hybrid planner).

- **The recordings** (`sim.robokit_rec.recording_sim`) come from a subclass of RoboKit's simulator that writes the first
  worlds' transitions into a ring buffer on the device, inside RoboKit's graph captures.

## References

- RoboKit: J. Ye, X. Peng, C. Mc Gartoll, C. Jing, L. Wei, J. Chen, X. Zou, X. Wang. *RoboKit: Accelerating Parallel
  Differentiable Optimization for Robot Learning.* CoRL 2026. [code](https://github.com/openrobokit/robokit)
- G1 box carrying's clip: OMOMO (J. Li, J. Wu, C. K. Liu. *Object Motion Guided Human Motion Synthesis.* ACM Transactions
  on Graphics 42(6), 2023. [DOI](https://doi.org/10.1145/3618333)), as InterMimic processed it (S. Xu et al., CVPR 2025,
  [arXiv:2502.20390](https://arxiv.org/abs/2502.20390)).
- G1 climbing's motion: OmniRetarget (L. Yang et al., ICRA 2026, [arXiv:2509.26633](https://arxiv.org/abs/2509.26633)), from
  [Holosoma](https://github.com/amazon-far/holosoma).
- The G1's scene: SPIDER's example data
  ([retarget/retarget_example](https://huggingface.co/datasets/retarget/retarget_example); C. Pan et al., IROS 2026,
  [arXiv:2511.09484](https://arxiv.org/abs/2511.09484)). Go2: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- The simulator: [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

Every entry in full: the README's [Papers and repositories](../../README.md#-papers-and-repositories).
