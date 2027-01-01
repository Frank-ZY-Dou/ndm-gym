# Study reports

Summary tables live on the [Leaderboard](leaderboard.md). Full per-seed tables, tuning logs, timing breakdowns, and
reproduction commands for every benchmark study are stored under `benchmarks/` in the repository (or on dedicated site
pages for the deformable backends). "Transformer" in the tables is a Transformer-based network structure (i.e.,
RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)).

## Whole-body and locomotion

| Study | Scope | Report |
|---|---|---|
| **LAFAN1 motion tracking (G1)** | SuperTrack and SuperMimic, MLP and Transformer, 1-GPU & 4-GPU speed, push tests | [results](../benchmarks/g1_lafan1_tracking/results.md) · [ablations](../benchmarks/g1_lafan1_tracking/ablations.md) |
| **Humanoid on MuJoCo-Warp (H1)** | One policy tracking 34 LAFAN1 clips on H200 | [results](../benchmarks/h1_lafan1_tracking/results.md) |
| **Two G1s** | Two-person InterHuman boxing clip, 1-GPU & 3-GPU speed | [results](../benchmarks/g1_boxing/results.md) |
| **Partner dance** | Two G1s dancing hand in hand on seven InterHuman clips; the grip and the shared state, alone and together | [results](../benchmarks/g1_partner_dance/results.md) |
| **Human-object interaction (HDMI)** | All 13 HDMI tasks, SuperTrack and SuperMimic, 3 seeds each | [results](../benchmarks/hdmi_hoi/results.md) |
| **Muscle-actuated character** | MuscleVAE walk/run, MLP and body-token Transformer | [results](../benchmarks/musclevae/results.md) |
| **Quadruped motion tracking (Go2)** | Unitree Go2 tracking Lifelike Labrador mocap | [results](../benchmarks/go2_lifelike_tracking/results.md) |
| **Animal motion tracking** | MIMIC-MJX stick insect (rat and fruit fly in progress) | [results](../benchmarks/mimic_mjx_animal_tracking/results.md) |

## Hands, manipulation and aerial

| Study | Scope | Report |
|---|---|---|
| **Dexterous hand-object tracking** | XHand, Allegro and Inspire hands, 1-GPU & 3-GPU speed, NablaPO on NablaEngine, a G1 with Inspire hands making tea | [results](../benchmarks/xhand_tracking/results.md) |
| **Wuji Hand 2 cube reorientation** | A fixed hand turning a cube to successive targets, SuperMimic, three training seeds | [results (RTX 6000D)](../benchmarks/wuji_reorientation/README.md#three-training-seeds) |
| **Wuji Hand piano** | Two floating Wuji Hand 2 hands playing Eden's *Ode to Joy* | [results (A100)](../benchmarks/wuji_piano/results_a100.md) |
| **Adroit Door** | Native MuJoCo door opening from DAPG demonstrations | [results (A100)](../benchmarks/adroit_door/results_a100.md) |
| **Adroit suite** | Native Pen, Hammer and Relocate demonstration tracking | [results](../benchmarks/adroit_suite/v2/results.md), [historical single-seed results](../benchmarks/adroit_suite/results_v1.md) |
| **Manipulation demonstrations** | Franka Panda arms on robomimic Lift, Square and Transport | [results](../benchmarks/robomimic_manipulation_tracking/results.md) |
| **Bimanual demonstrations** | ALOHA's two arms on ACT's simulated Transfer Cube and Insertion | [results](../benchmarks/aloha_bimanual_tracking/results.md) |
| **Drawer and folding door** | A Panda on two fixtures: SuperTrack and SuperMimic trained offline and online on the CPU | [online comparison](../benchmarks/folding_doors/online.md) · pilots: [drawer](../benchmarks/folding_doors/drawer_pilot.md), [door](../benchmarks/folding_doors/trifold_pilot.md) |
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
| **Multi-body contact & CEM MPC** | `domino_cascade`, `rigid_pile`, `clutter_push_mpc` (6–32 objects); Transformer and MLP, fixed object order | [Multi-body contact](multibody_contact.md) |

## Deformable and multiphysics backends

| Study | Scope | Report |
|---|---|---|
| **NeDO** | Newton `SolverNeDO` beside `SolverVBD` (4 base + 4 high-res scenes; a fifth not measured) and standalone `zhojyu/nedo` (2 scenes) | [NeDO](nedo.md) |
| **libuipc** | Multiphysics IPC world models (rods, ABD+FEM stack, hand+apple, bunny cloth; Transformer and MLP) | [libuipc](libuipc.md) |

## Folders and design pages

The documentation site: [frank-zy-dou.github.io/ndm-gym](https://frank-zy-dou.github.io/ndm-gym/).

| | |
|---|---|
| [`docs/index.md`](index.md) | guides and the API reference, a MkDocs site (`make docs`): [installation](installation.md), [quickstart](quickstart.md), [tasks](tasks.md), [world models](world_models.md), [algorithms](algorithms.md) |
| [`benchmarks/g1_lafan1_tracking/`](../benchmarks/g1_lafan1_tracking/) | the benchmark covering SuperTrack and SuperMimic: results and ablations |
| [`benchmarks/g1_boxing/`](../benchmarks/g1_boxing/) | two G1s tracking a two-person clip: tracking and speed |
| [`benchmarks/g1_partner_dance/`](../benchmarks/g1_partner_dance/) | two G1s dancing hand in hand: the rules, fixed before the runs, the measures, the tuning round, and the results on seven dances |
| [`benchmarks/hdmi_hoi/results.md`](../benchmarks/hdmi_hoi/results.md) | human-object interaction on HDMI's 13 tasks: setup, results, every seed, the runs' options |
| [`benchmarks/musclevae/results.md`](../benchmarks/musclevae/results.md) | the muscle-actuated character: setup, tuning and results |
| [`benchmarks/ndm_speed/`](../benchmarks/ndm_speed/) | NDMs as simulators: throughput and accuracy against physics on HDMI's scenes; the G1 against differentiable simulators |
| [`benchmarks/steel/results.md`](../benchmarks/steel/results.md) | the G1's world models beside Steel and MuJoCo Warp: throughput on one and four GPUs, per-phase time, errors; training on Steel |
| [`benchmarks/xhand_tracking/`](../benchmarks/xhand_tracking/) | hand-object tracking on the XHand, the Allegro hand and the Inspire hand: tasks and results |
| [`benchmarks/quadrotor_racing_tracking/`](../benchmarks/quadrotor_racing_tracking/) | a racing quadrotor on Race Against the Machine's flights: tasks and results |
| [`benchmarks/robokit_ndm/`](../benchmarks/robokit_ndm/results.md) | RoboKit's planner on a world model: setup, step and planning times, commands |
| [`benchmarks/mbrl_lib/`](../benchmarks/mbrl_lib/results.md) | mbrl-lib's planner on a world model: returns, fits, planning and step times, commands |
| [`benchmarks/adroit_suite/`](../benchmarks/adroit_suite/) | native Adroit Pen, Hammer and Relocate: full-budget three-seed tracking study and controls |
| [`benchmarks/pmm_locomotion/`](../benchmarks/pmm_locomotion/README.md) | PMM's released real-time locomotion on the CPU, from its own code: joystick, keyboard and routes; falls and route following in physics and in its world model |
| [`docs/rigidformer_backbone.md`](rigidformer_backbone.md) | Transformer world-model backbone: design, speed, validation |
| [`docs/blinkmimic.md`](blinkmimic.md) | BlinkMimic: its relation to SuperTrack and SuperMimic, its changes as options |
| [`docs/algorithms/xmimic.md`](algorithms/xmimic.md) | XMimic: why it is fast, what carries over to this library (measured), and its techniques as options |
| [`docs/algorithms/nablamimic.md`](algorithms/nablamimic.md) | NablaMimic: running its code, its evaluation beside this library's |
| [`docs/algorithms/nablapo.md`](algorithms/nablapo.md) | NablaPO: running its code, its evaluation, where an update's time goes |
| [`docs/hoi_design.md`](hoi_design.md), [`docs/hdmi_task_spec.md`](hdmi_task_spec.md) | human-object interaction: design, and HDMI's task as implemented, with references into HDMI's code |
| [`docs/musclevae_design.md`](musclevae_design.md) | MuscleVAE: simulator, muscle model, policy port, validation |
| [`docs/nedo.md`](nedo.md) | Deformable interaction: Newton `SolverNeDO` beside `SolverVBD` and standalone `zhojyu/nedo` |
| [`docs/libuipc.md`](libuipc.md), [`docs/libuipc_seeds.md`](libuipc_seeds.md) | Multiphysics IPC world models on `libuipc`: Transformer beside MLP across rods, ABD+FEM stacks, robot hand grasping and cloth draping, at equal steps and at equal training time; every seed |
| [`docs/multibody_contact.md`](multibody_contact.md) | Multi-body contact: Transformer beside MLP on MuJoCo scenes with varying object counts and CEM MPC |
| [`docs/coverage.md`](coverage.md) | everything the library covers, one line each with its link |

Each folder: [Repository layout](index.md#layout)
