# Study reports

Summary tables live on the [Leaderboard](leaderboard.md). Full per-seed tables, tuning logs, timing breakdowns, and
reproduction commands for every benchmark study are stored under `benchmarks/` in the repository (or on dedicated site
pages for the deformable backends).

## Whole-body and locomotion

| Study | Scope | Report |
|---|---|---|
| **LAFAN1 motion tracking (G1)** | SuperTrack and SuperMimic, MLP and RigidFormer, 1-GPU & 4-GPU speed, push tests | [results](../benchmarks/g1_lafan1_tracking/results.md) · [ablations](../benchmarks/g1_lafan1_tracking/ablations.md) |
| **Humanoid on MuJoCo-Warp (H1)** | One policy tracking 34 LAFAN1 clips on H200 | [results](../benchmarks/h1_lafan1_tracking/results.md) |
| **Two G1s** | Two-person InterHuman boxing clip, 1-GPU & 3-GPU speed | [results](../benchmarks/g1_boxing/results.md) |
| **Human-object interaction (HDMI)** | All 13 HDMI tasks, SuperTrack and SuperMimic, 3 seeds each | [results](../benchmarks/hdmi_hoi/results.md) |
| **Muscle-actuated character** | MuscleVAE walk/run, MLP and body-token RigidFormer | [results](../benchmarks/musclevae/results.md) |
| **Quadruped motion tracking (Go2)** | Unitree Go2 tracking Lifelike Labrador mocap | [results](../benchmarks/go2_lifelike_tracking/results.md) |
| **Animal motion tracking** | MIMIC-MJX stick insect (rat and fruit fly in progress) | [results](../benchmarks/mimic_mjx_animal_tracking/results.md) |

## Hands, manipulation and aerial

| Study | Scope | Report |
|---|---|---|
| **Dexterous hand-object tracking** | XHand, Allegro and Inspire hands, 1-GPU & 3-GPU speed, NablaPO on NablaEngine | [results](../benchmarks/xhand_tracking/results.md) |
| **Wuji Hand piano** | Two floating Wuji Hand 2 hands playing Eden's *Ode to Joy* | [results (A100)](../benchmarks/wuji_piano/results_a100.md) |
| **Adroit Door** | Native MuJoCo door opening from DAPG demonstrations | [results (A100)](../benchmarks/adroit_door/results_a100.md) |
| **Adroit suite** | Native Pen, Hammer and Relocate demonstration tracking | [results](../benchmarks/adroit_suite/results_v1.md) |
| **Manipulation demonstrations** | Franka Panda arms on robomimic Lift, Square and Transport | [results](../benchmarks/robomimic_manipulation_tracking/results.md) |
| **Racing quadrotor** | Autonomous and piloted flights on Race Against the Machine | [results (A100)](../benchmarks/quadrotor_racing_tracking/results_a100.md) |

## World-model speed, drift and planners

| Study | Scope | Report |
|---|---|---|
| **NDMs as simulators** | NDM batched throughput beside MuJoCo-Warp, MJX, NablaEngine and Genesis | [results](../benchmarks/ndm_speed/results.md) |
| **NDMs beside Steel** | G1 world models beside Skild AI Steel on 1 and 4 A100 GPUs, per-phase timing; LAFAN1 trained on Steel | [results](../benchmarks/steel/results.md) |
| **Open-loop drift** | How 1- to 128-step open-loop drift relates to closed-loop tracking accuracy | [results](../benchmarks/ndm_drift/results.md) |
| **Policy ranking in a learned simulator** | Spearman correlation with physics on contact-free and contact tasks | [Policy ranking](ranking.md) |
| **RoboKit planner on NDMs** | Sampling MPC on G1 box carrying, G1 climbing and Go2 jumping | [results](../benchmarks/robokit_ndm/results.md) |
| **mbrl-lib planner on NDMs** | CEM controller on PETS cart-pole and pusher | [results](../benchmarks/mbrl_lib/results.md) |
| **Multi-body contact & CEM MPC** | `domino_cascade`, `rigid_pile`, `clutter_push_mpc` (6–32 objects); RigidFormer and MLP, fixed object order | [Multi-body contact](multibody_contact.md) |

## Deformable and multiphysics backends

| Study | Scope | Report |
|---|---|---|
| **NeDO** | Newton `SolverNeDO` beside `SolverVBD` (4 base + 4 high-res scenes; a fifth not measured) and standalone `zhojyu/nedo` (2 scenes) | [NeDO](nedo.md) |
| **libuipc** | Multiphysics IPC world models (rods, ABD+FEM stack, hand+apple, bunny cloth; RigidFormer and MLP) | [libuipc](libuipc.md) |
