# RoboKit's planner on a world model

[RoboKit](https://github.com/openrobokit/robokit) (at `736f112`, MIT) plans with sampling MPC over batched MuJoCo Warp
rollouts. Here its planner's simulator is this library's world model of the same MuJoCo model
(`ndm_gym/worldmodels/mjcf.py`), SuperTrack's acceleration model or SuperMimic's increment model, fitted alike; every plan
still executes on MuJoCo Warp. On G1 box carrying, G1 climbing and Go2 jumping, planning is 1.8-3.0 times faster on either,
and every plan passes the example's own check: 20 of 20 per task for each, as MuJoCo Warp's planner passes 10 of 10. Every
time is from an A100 40GB SXM4. The simulation steps were timed one at a time on one GPU. Each plan had a GPU to itself, with
up to four plans at once on one machine, MuJoCo Warp's as well as the models'.

<table>
<tr>
<td align="center" width="33%"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/g1_carry.webp" alt="A G1 carrying a box, planned on the world model" width="100%"><br><sub>G1 box carrying</sub></td>
<td align="center" width="33%"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/g1_climb.webp" alt="A G1 climbing a box, planned on the world model" width="100%"><br><sub>G1 climbing</sub></td>
<td align="center" width="33%"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit/go2_jump.webp" alt="A Go2 jumping between targets, planned on the world model" width="100%"><br><sub>Go2 jumping</sub></td>
</tr>
</table>
<p align="center"><sub>The world model in the planner, MuJoCo Warp executing; planner seed 0; in translucent blue, the example's reference and Go2's foot targets.<br>G1 box carrying tracks an OMOMO clip: for non-commercial illustration only (<a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">see NOTICE</a>).</sub></p>

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/robokit_speedups.webp" alt="The world model's simulation step and planning time against MuJoCo Warp's" width="760"/></p>
<p align="center"><sub>Bars: SuperTrack's model's time against MuJoCo Warp's at full width, at the planner's own worlds (SuperMimic's in the table). Made by <code>tools/make_robokit_chart.py --tasks g1_carry g1_climb go2_jump --no_outcomes</code> from <code>benchmarks/robokit_ndm/summarize.py</code>'s json.</sub></p>

| Task | Simulation step, MuJoCo Warp → SuperTrack's / SuperMimic's model | Planning time, MuJoCo Warp → SuperTrack's / SuperMimic's model | Plans that pass, SuperTrack's / SuperMimic's model (MuJoCo Warp) |
|---|---|---|---|
| G1 box carrying | 1.81 → 0.18 / 0.21 ms (10.0x / 8.7x), 2,047 worlds | 9 → 3 / 3 s (3.0x / 3.0x) | 20 of 20 / 20 of 20 (10 of 10) |
| G1 climbing | 1.32 → 0.35 / 0.28 ms (3.8x / 4.8x), 2,047 worlds | 7 → 4 / 4 s (1.8x / 1.8x) | 20 of 20 / 20 of 20 (10 of 10) |
| Go2 jumping | 0.69 / 0.68 → 0.21 / 0.21 ms (3.2x / 3.3x), 1,228 worlds | 65 → 31 / 30 s (2.1x / 2.2x) | 20 of 20 / 20 of 20 (10 of 10) |

## Setup

- **Tasks.** RoboKit's MPC examples `04_g1_carry.py`, `03_g1_climb.py` and `12_go2_jump.py`, run as published.
- **Data.** Each example ran with its simulator recording 64 of its rollout worlds and the executed trajectory: G1 climbing and
  Go2 jumping three times (planner seeds 0-2), seeds 0 and 1 training; G1 box carrying nine times (seeds 0-8), all but seed 2
  training. Seed 2 is held out.
- **World models.** SuperTrack's acceleration model and SuperMimic's increment model, each with LayerNorm: an MLP of
  3 x 1024, 20,000 updates of 512 windows of 8 steps on the same recordings, one fit per task and model (fit seed 0). Their
  held-out errors at the planning horizon (40 steps of 20 ms for the G1s, 20 for Go2), in units of one true step's spread
  (`fit_mjcf`'s `norm`), SuperTrack's / SuperMimic's: 0.555 / 0.643 (G1 box carrying), 0.531 / 0.619 (G1 climbing), 0.0283 /
  0.0297 (Go2 jumping).
- **Simulation step.** MuJoCo Warp's step as RoboKit runs it (replayed as a CUDA graph) against the world model's step inside
  the planner's simulator (`NdmSim`: the world model in bf16 as one CUDA graph, plus the MuJoCo Warp stages the task's costs
  read: none for G1 box carrying; kinematics and sensor positions for G1 climbing, and also collisions for Go2). Both start
  from the held-out run's executed states, copied back every horizon as the planner restarts its rollouts; 20 warm-up and 200
  timed steps, the median of three; each task's planning fits, with MuJoCo Warp's step timed again beside each model's.
  - At 8,192 worlds, SuperTrack's / SuperMimic's model: G1 box carrying 4.52 → 0.47 / 4.53 → 0.48 ms (9.5x / 9.3x), G1
    climbing 3.14 → 0.64 / 3.13 → 0.65 ms (4.9x / 4.8x), Go2 jumping 1.38 → 0.60 / 0.60 ms (2.3x / 2.3x).
  - The network alone, SuperTrack's / SuperMimic's: 0.18 / 0.23 ms (G1 box carrying) and 0.21 / 0.17 ms (G1 climbing), at
    2,047 worlds, and 0.15 / 0.12 ms (Go2 jumping, 1,228 worlds).
- **Planning.** The example's own planning time for its whole motion, the median over twenty plans (the planner's seeds 0-9,
  twice; each within 1 s of it); MuJoCo Warp's planner with seeds 0-9 once.
  - Up to four plans ran at once, each on its own A100 40GB SXM4 of one machine. MuJoCo Warp's ran in one session with the
    models', in the same way.
  - SuperTrack's model on G1 box carrying was timed apart, in the same way, over ten plans (seeds 0-9 once, every plan 3 s). Its
    20 plans of the table below ran on an A100 40GB SXM4 with other work beside them and are counted for their passes, not
    their times.
  - With a simulator whose step does nothing, planning takes 2 s (G1 box carrying and G1 climbing) and 9 s (Go2 jumping), and
    the plans fail: the planner's own share, which no simulator removes.
  - Corrected on 2026-12-28: this page said that the plans, too, were timed on one GPU with nothing else running. No number of
    the table has changed.
- **Plans that pass.** Each plan is read by the example's own check:
  - G1 box carrying: the pelvis within 10 cm of the reference on average, no fall, and the box set down within 10 cm of its
    goal;
  - G1 climbing: the pelvis within 10 cm and 0.5 rad on average, no fall, and standing on the box at the end;
  - Go2 jumping: every landing on its target (a landing score of at least 0.99 of 1) with the torso upright.

## Plans

Planner seeds 0-9, twice (20 plans) on the world model; MuJoCo Warp's planner, seeds 0-9 once.

| Task | SuperTrack's model | SuperMimic's model | MuJoCo Warp |
|---|---|---|---|
| G1 box carrying | 20 of 20; the box 1.8-9.2 cm from its goal | 20 of 20; 1.1-8.5 cm | 10 of 10; 0.6-3.3 cm |
| G1 climbing | 20 of 20; the final pelvis at 1.47 m, the lowest at 0.89 m | 20 of 20; the same | 10 of 10; the same |
| Go2 jumping | 20 of 20; landing score 1.00, the torso tilted at most 17 degrees | 20 of 20; 1.00, at most 18 degrees | 10 of 10; 1.00, at most 13 degrees |

On G1 box carrying, a second fit of each model was also read. Each was fitted from its model's fit on one round of its own
planner's draws: sixteen runs of the planner on the fit, whose candidates were recorded in MuJoCo Warp, then 10,000 updates
on those runs and the eight seeds. On this code both pass 20 of 20: SuperTrack's boxes within 2.8 cm of the goal,
SuperMimic's 0.7-9.3 cm.

The same fits were also planned on a development revision of the planner code, which this repository does not hold. The
eight-seed fits passed 20 of 20 each (boxes within 9.8 and 9.0 cm). The second fits passed 20 of 20 (SuperTrack's, within
3.6 cm) and 17 of 20 (SuperMimic's: three boxes 11.3-13.7 cm from the goal). In an earlier session on that revision, with
planner seeds 0-4 once, SuperTrack's eight-seed fit passed 4 of 5 (one box 10.1 cm from its goal, where the check allows
10.0) and SuperMimic's 5 of 5; planned twice more there, SuperTrack's passed 5 of 5 both times. G1 climbing and Go2
jumping passed 5 of 5 for each.

## Reproducing

RoboKit at `736f112` in its own environment (Python 3.12; mujoco and mujoco-warp 4.0.1, warp-lang 1.19.0, torch 2.14), with
this library importable. G1 climbing below. Go2 jumping: `12_go2_jump.py`, `--eval_k 1 8 20`, `--derived kinematics collision
sensor_pos`, `--nworld 1228 8192 --reset_every 20`, and `--stages fine` for the plans. G1 box carrying: `04_g1_carry.py`
recorded with seeds 0-8 and fitted on all but seed 2, `--derived` with no stage.

```bash
EX=robokit/src/robokit/examples/sim_mpc
# record the example three times (planner seeds 0-2), 64 rollout worlds each
for s in 0 1 2; do python -m ndm_gym.wmbench.collect_robokit --example $EX/03_g1_climb.py --out data/g1_climb_s$s --record 64 --seed $s; done
# fit SuperTrack's acceleration model with LayerNorm
python -m ndm_gym.wmbench.fit_mjcf --model data/g1_climb_s0_planner0.mjb \
  --train data/g1_climb_s0_rollout_dt20.npz data/g1_climb_s1_rollout_dt20.npz \
  --test held=data/g1_climb_s2_rollout_dt20.npz executed=data/g1_climb_s2_executed0.npz \
  --steps 20000 --batch 512 --window 8 --compile --cut 300 --eval_every 2000 --eval_k 1 8 20 40 \
  --out fits/rfit_g1_climb_dt20_acc_ln.csv --save fits/rfit_g1_climb_dt20_acc_ln.pt
# SuperMimic's increment model: the same command with --wm_param increment (files rfit_g1_climb_dt20_inc_ln.*)
# time the step against MuJoCo Warp's
python -m ndm_gym.wmbench.speed_mjcf --meta data/g1_climb_s0.json --states data/g1_climb_s2_executed0.npz --nworld 2047 8192 \
  --what physics ndm ndmsim --dtype bf16 --ckpt fits/rfit_g1_climb_dt20_acc_ln.pt --derived kinematics sensor_pos \
  --reset_every 40 --out speed.csv
# plan on the world model (the plan executes on MuJoCo Warp); the example's reference (no planning); render both
python -m ndm_gym.wmbench.plan_robokit --example $EX/03_g1_climb.py --seed 0 --ndm 0.02=fits/rfit_g1_climb_dt20_acc_ln.pt \
  --dtype bf16 --derived kinematics sensor_pos --save_executed runs/g1_climb.npz --out runs/g1_climb.json
python -m ndm_gym.wmbench.plan_robokit --example $EX/03_g1_climb.py --save_reference runs/g1_climb_ref.npz --out runs/ref.json
MUJOCO_GL=egl python tools/render_robokit.py runs/g1_climb.npz g1_climb.webp --reference runs/g1_climb_ref.npz \
  --azimuth 45 --distance 2.9 --elevation -13 --lookat_z 0.8
```

The Go2 animation: `--azimuth 45 --distance 1.15 --elevation -8 --lookat_z 0.22 --grid 0.25 --targets FR FL RR RL`; G1 box
carrying's: `--azimuth 45 --distance 3.0 --elevation -13 --lookat_z 0.7`.

`plan_robokit` without `--ndm` plans as the example does, on MuJoCo Warp.
