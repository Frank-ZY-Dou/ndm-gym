# Simulators and solvers

NDM Gym separates **physics simulation backends** from **neural dynamics world models** ([World models](world_models.md)).
A simulator steps physical equations of motion and contacts to generate training trajectories, evaluate closed-loop
policies, or serve as a speed and accuracy baseline. Our neural world models learn from those transitions, using
flattened MLPs, a token-level Transformer-based network structure (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196)), and geodesic patch models. Neural physics solvers such as
[NeDO](nedo.md) sit inside the physics loop itself, accelerating implicit-Euler iterations while keeping the physical
energy gradient.

## Backends in NDM Gym

| Backend | Physics regime | Execution | Role here | Details |
|---|---|---|---|---|
| **Isaac Lab 3 + MuJoCo-Warp** | Rigid articulated bodies & contact | GPU batched (4,096+ worlds) | Humanoid tracking (G1, Two G1s), the partner dance with its grip, and HDMI human-object interaction | [LAFAN1](tasks/lafan1.md) · [partner dance](tasks/g1_partner_dance.md) · [HOI](tasks/hoi.md) |
| **MuJoCo-Warp** | Rigid articulated bodies & contact | GPU batched | Hands, Wuji piano and cube, quadrotor, Go2, robomimic, ALOHA, stick insect, H1; primary speed baseline | [NDM speed](../benchmarks/ndm_speed/results.md) |
| **MuJoCo (CPU)** | Rigid articulated bodies & contact | CPU | Native Adroit Door / suite; Wuji's evaluation of the cube reorientation; mbrl-lib execution; MJX in speed comparison | [Adroit Door](tasks/adroit_door.md) · [mbrl-lib](tasks/mbrl.md) |
| **Newton (`SolverVBD`)** | Rigid, muscles, volumetric soft bodies & cloth | GPU / CPU | MuscleVAE character simulation; classical VBD baseline beside `SolverNeDO` | [Muscles](tasks/muscles.md) · [NeDO](nedo.md) |
| **Steel (`SolverSteel`)** | Rigid articulated bodies & contact | GPU batched | Newton's fast rigid solver timed beside G1 world models on 1 and 4 A100 GPUs; LAFAN1's training simulator in MuJoCo-Warp's place | [Steel comparison](../benchmarks/steel/results.md) · [training on Steel](../benchmarks/steel/results.md#training-on-steel) |
| **NeDO** | Soft bodies, cloth & multi-layer garments | GPU (learned inner update + DAT) | Unmodified Newton `SolverNeDO` beside `SolverVBD`, plus standalone `zhojyu/nedo` | [NeDO](nedo.md) |
| **libuipc** | Coupled ABD rigid, FEM soft, cloth & Kirchhoff rods (IPC) | GPU (1 world/process) | Penetration-free multiphysics contact scenes for offline Transformer and MLP benchmarks | [libuipc](libuipc.md) |
| **NablaEngine** | Differentiable rigid articulated physics | GPU batched | Differentiable-simulator speed comparison and NablaMimic / NablaPO baselines | [NablaMimic](algorithms/nablamimic.md) · [NablaPO](algorithms/nablapo.md) |

## Dedicated simulator pages

- **[NeDO](nedo.md):** Newton `SolverNeDO` beside classical `SolverVBD` on four base and four high-resolution deformable
  scenes (a fifth not measured) and standalone `zhojyu/nedo` on Franka T-shirt folding and two-layer stair climbing.
- **[libuipc](libuipc.md):** coupled ABD, Neo-Hookean FEM, thin cloth, and Kirchhoff elastic rod IPC scenes, with the
  Transformer beside MLP world models at equal steps and at equal training time (seeds 10–15, 1× A100 40GB PCIe).

Python wrapper interfaces are documented in [API: Simulator](api/sim.md); the complete list of external engines,
datasets, and robot models is in [Coverage](coverage.md).
