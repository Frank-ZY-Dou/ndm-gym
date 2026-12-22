# Multiphysics contact world models (libuipc)

Incremental Potential Contact (IPC) couples affine rigid bodies (ABD), Neo-Hookean tetrahedral finite elements (FEM),
thin cloth shells, and Kirchhoff elastic rods inside one implicit barrier-potential step, guaranteeing intersection-free
frictional contact. When learning a neural dynamics model (NDM) of these multi-body scenes, the architecture faces a
structural trade-off: a flattened multilayer perceptron (MLP) mixes all bodies into one dense vector, whereas a
token-level attention backbone (**RigidFormer**) represents each physical unit (rod node, rigid/soft cube, hand link,
or geodesic cloth patch) as a token with pairwise interaction attention and updates dynamics through semi-implicit
acceleration integration.

NDM Gym wraps [`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc) (`pyuipc==0.0.30`, Apache-2.0) and
[`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) @ `6f53ba00b4` (Apache-2.0) through
`ndm_gym.sim.uipc` and evaluates the flattened MLP and token-level RigidFormer backbones side by side across four
multiphysics IPC workloads (five benchmark arms, three seeds each, 1× A100-SXM4-40GB).

## Results

*Four multiphysics IPC scenes randomized over physical stiffness, friction, geometry, and initial conditions: six
cantilevered elastic rods (`kirchhoff_rod_bending`), 128 interleaved rigid ABD and soft FEM cubes dropping onto a floor
(`abd_fem_cube_stack`, tested both with and without a non-affine floor-clearance input channel), a 17-link robot hand
picking, transporting, and placing a free rigid apple (`robot_hand_grasp_apple`, driven hand links teacher-forced), and
a deformable cloth draping over a rigid Stanford Bunny (`bunny_cloth`, encoded via `K=32` geodesic patches with `m=6`
local PCA modes; encoding reconstruction floor 10.42 mm). Both architectures share identical training data, rollout
windows, AdamW + cosine schedule, and plateau stopping (`eval_every=250`, `patience=4`, `min_gain=0.01`) within each
budget.*

| goal | configuration | result |
|---|---|---|
| `kirchhoff_rod_bending`: most accurate | `UipcWorldModel` RigidFormer (`dim=128, layers=3, heads=4`, 0.62M params) | 8f **0.74 ± 0.20 mm**, 32f **3.72 ± 0.73 mm** (−87.0% relative to MLP 28.58 mm); seeds 7–9, 1× A100 40GB |
| `abd_fem_cube_stack` (base): most accurate | `UipcWorldModel` RigidFormer (`dim=192, layers=3, heads=4`, 1.41M params) | 8f **6.22 ± 0.19 mm**, 32f **39.53 ± 0.62 mm** (−42.2% relative to MLP 68.42 mm); seeds 7–9, 1× A100 40GB |
| `abd_fem_cube_stack` (floor channel): most accurate | `UipcWorldModel` RigidFormer + `exp_min_y` clearance (1.41M params) | 8f **6.18 ± 0.17 mm**, 32f **38.82 ± 0.94 mm** (−44.0% relative to MLP 69.30 mm); seeds 7–9, 1× A100 40GB |
| `robot_hand_grasp_apple`: most accurate | `UipcWorldModel` RigidFormer (`dim=128, layers=3, heads=4`, 0.63M params) | 8f **5.59 ± 0.09 mm**, 32f **62.66 ± 0.66 mm** (−4.0% relative to MLP 65.25 mm); seeds 7–9, 1× A100 40GB |
| `bunny_cloth`: most accurate | `BunnyClothWorldModel` Patch-NDM RigidFormer (`K=32, m=6`, 0.63M params) | 8f **14.03 ± 0.09 mm**, 32f **38.70 ± 1.01 mm** (−41.7% relative to MLP 66.37 mm); seeds 7–9, 1× A100 40GB |

**Across all five benchmark arms and all 15 seed pairs in both training budgets, the token-level RigidFormer reduces
8-, 16-, and 32-frame open-loop position RMSE below the flattened MLP while using 1.4–4.3× fewer parameters.**

| `kirchhoff_rod_bending` (6 elastic rods) | `abd_fem_cube_stack` (64 ABD + 64 FEM cubes) |
|---|---|
| ![Kirchhoff rod bending](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/kirchhoff_rod_bending.webp) | ![ABD-FEM cube stack](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/abd_fem_cube_stack.webp) |
| **`robot_hand_grasp_apple` (17-link hand + free apple)** | **`bunny_cloth` (cloth draping on Stanford Bunny)** |
| ![Robot hand grasping apple](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/robot_hand_grasp_apple.webp) | ![Cloth draping on Stanford Bunny](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/bunny_cloth.webp) |

*Ground-truth `libuipc` trajectories (`pyuipc==0.0.30`) rendered with `tools/render_libuipc_rollout.py`.*

### Open-loop predictions

| `kirchhoff_rod_bending`, predicted | `abd_fem_cube_stack` (base), predicted | `bunny_cloth`, predicted |
|---|---|---|
| ![Kirchhoff rod bending, predicted by RigidFormer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/kirchhoff_rod_bending_rigidformer.webp) | ![ABD-FEM cube stack, predicted by RigidFormer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/abd_fem_cube_stack_rigidformer.webp) | ![Cloth draping on Stanford Bunny, predicted by RigidFormer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/bunny_cloth_rigidformer.webp) |

*RigidFormer's open-loop predictions (seed 7) of each scene's first test episode, from its first two recorded frames, with
no later correction.*

Each clip runs past the 32 frames of the tables below, and its error ends higher. The model learns contact from data and
has no barrier against penetration: small spots of the bunny show through the cloth from about frame 34, cubes overlap
from about frame 45, and the bunny's ears come through the cloth from about frame 76.

`robot_hand_grasp_apple` has no predicted clip, because the predicted apple does not stay in the hand: rolled out from
the grasp (frame 149) to the end of the 8 test episodes, it ends on average 739.7 ± 77.8 mm from its recorded position
with RigidFormer and 1,153.0 ± 439.2 mm with the MLP (seeds 7–9, 1× A100 40GB).

### Side-by-side summary (converged 12,000-step budget)

Every run below stopped naturally on the validation plateau criterion (`patience=4`, `min_gain=0.01` every 250 steps;
cosine schedule `T_max=12,000`). Parameter counts are unmatched (neither backbone was tuned; the MLP carries 1.4–4.3×
more parameters). Compare architectures only within the same training budget.

| benchmark arm | params (MLP → **RigidFormer**) | 8f RMSE (MLP → **RF**, mm) | 16f RMSE (MLP → **RF**, mm) | 32f RMSE (MLP → **RF**, mm) | 32f change |
|---|---|---:|---:|---:|---:|
| `kirchhoff_rod_bending` (6 rods, 48 nodes) | 0.85M → **0.62M** | 5.60 → **0.74** | 14.70 → **1.88** | 28.58 → **3.72** | **−87.0%** |
| `abd_fem_cube_stack` base (128 cubes) | 6.04M → **1.41M** | 13.13 → **6.22** | 28.92 → **14.60** | 68.42 → **39.53** | **−42.2%** |
| `abd_fem_cube_stack` floor† (128 cubes) | 6.10M → **1.41M** | 13.32 → **6.18** | 29.58 → **14.46** | 69.30 → **38.82** | **−44.0%** |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 1.27M → **0.63M** | 16.62 → **14.03** | 31.40 → **22.43** | 66.37 → **38.70** | **−41.7%** |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 1.12M → **0.63M** | 6.41 → **5.59** | 20.35 → **19.15** | 65.25 → **62.66** | **−4.0%** |

Full per-backbone metrics, parameter counts, and stopping steps:

| benchmark arm (episodes × frames, window) | backbone | params | stop steps (s7 / s8 / s9) | 8f RMSE (mm) | 16f RMSE (mm) | 32f RMSE (mm) | 32f p95 (mm) |
|---|---|---:|---|---:|---:|---:|---:|
| `kirchhoff_rod_bending` (60 × 150, W=8) | MLP | 848,528 | 2,250 / 4,250 / 3,250 | 5.60 ± 0.03 | 14.70 ± 0.10 | 28.58 ± 0.55 | 54.23 |
| `kirchhoff_rod_bending` (60 × 150, W=8) | **RigidFormer** | 621,763 | 5,000 / 2,500 / 6,500 | **0.74 ± 0.20** | **1.88 ± 0.45** | **3.72 ± 0.73** | **6.42** |
| `abd_fem_cube_stack` base (60 × 100, W=16) | MLP | 6,037,376 | 3,500 / 3,750 / 3,000 | 13.13 ± 0.30 | 28.92 ± 0.46 | 68.42 ± 1.51 | 102.11 |
| `abd_fem_cube_stack` base (60 × 100, W=16) | **RigidFormer** | 1,407,003 | 8,000 / 7,750 / 5,500 | **6.22 ± 0.19** | **14.60 ± 0.29** | **39.53 ± 0.62** | **59.51** |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | MLP | 6,102,912 | 3,750 / 2,250 / 3,000 | 13.32 ± 0.44 | 29.58 ± 0.80 | 69.30 ± 1.05 | 105.81 |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | **RigidFormer** | 1,407,195 | 7,000 / 6,500 / 6,750 | **6.18 ± 0.17** | **14.46 ± 0.32** | **38.82 ± 0.94** | **58.12** |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | MLP | 1,118,936 | 1,250 / 1,250 / 1,250 | 6.41 ± 0.77 | 20.35 ± 0.79 | 65.25 ± 0.20 | 47.17 |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | **RigidFormer** | 630,604 | 1,250 / 1,250 / 1,500 | **5.59 ± 0.09** | **19.15 ± 0.24** | **62.66 ± 0.66** | **44.89** |
| `bunny_cloth`§ (40 × 200, W=8) | MLP | 1,269,632 | 4,000 / 3,750 / 4,250 | 16.62 ± 0.08 | 31.40 ± 0.34 | 66.37 ± 0.79 | 118.24 |
| `bunny_cloth`§ (40 × 200, W=8) | **RigidFormer** | 630,860 | 2,750 / 1,750 / 2,250 | **14.03 ± 0.09** | **22.43 ± 0.22** | **38.70 ± 1.01** | **77.34** |

*Mean ± sample standard deviation across seeds 7, 8, 9 on 1× A100-SXM4-40GB. Per-seed 8f / 32f test RMSE (mm):*
- `kirchhoff_rod_bending`: MLP `5.58, 5.58, 5.63` / `29.07, 27.98, 28.68`; RigidFormer `0.64, 0.98, 0.62` / `3.13, 4.54, 3.48`.
- `abd_fem_cube_stack` base: MLP `13.33, 12.78, 13.28` / `68.00, 67.17, 70.09`; RigidFormer `6.12, 6.09, 6.43` / `39.87, 38.82, 39.92`.
- `abd_fem_cube_stack` floor: MLP `12.82, 13.64, 13.51` / `68.61, 70.51, 68.77`; RigidFormer `6.10, 6.38, 6.08` / `37.85, 39.72, 38.88`.
- `robot_hand_grasp_apple`: MLP `5.97, 7.30, 5.95` / `65.45, 65.23, 65.06`; RigidFormer `5.57, 5.52, 5.70` / `62.43, 62.14, 63.41`.
- `bunny_cloth`: MLP `16.56, 16.59, 16.72` / `66.38, 65.57, 67.16` (edge strain p99 `0.823, 0.861, 0.867`); RigidFormer
  `14.07, 14.08, 13.93` / `37.99, 39.85, 38.26` (edge strain p99 `0.484, 0.486, 0.503`).

*† `abd_fem_cube_stack` base and floor-clearance arms were generated in separate CUDA `libuipc` sessions; CUDA parallel
reductions are not bitwise identical across sessions (median 19.1 mm test-trajectory difference between the two datasets).
MLP and RigidFormer share identical data within each arm, so cross-arm absolute differences are not compared directly.*

*‡ On `robot_hand_grasp_apple`, the 17 driven hand links are teacher-forced from the recorded trajectory during open-loop
rollout; only the free apple's 12-DoF affine state is stepped autoregressively.*

*§ On `bunny_cloth`, vertices are encoded into `K=32` geodesic patches with `m=6` local modes (`shell_patches.py`),
giving a test-set encoding floor of 10.42 mm before dynamics prediction.*

### Short-budget comparison (4,000 max steps)

An earlier 30-run sweep with `max_steps=4,000` (`T_max=4,000`) shows the same ordering on every arm; in that shorter
budget all 15 MLP runs stopped early on the plateau rule while 10 of 15 RigidFormer runs hit the 4,000-step ceiling
while still improving, motivating the converged 12,000-step sweep above.

| benchmark arm | MLP 8f / 16f / 32f (mm) | RigidFormer 8f / 16f / 32f (mm) |
|---|---|---|
| `kirchhoff_rod_bending` | 5.63 / 14.63 / 28.00 | **0.64 / 1.57 / 2.95** |
| `abd_fem_cube_stack` base | 13.00 / 28.69 / 66.72 | **7.24 / 16.54 / 43.54** |
| `abd_fem_cube_stack` floor† | 13.15 / 29.23 / 68.22 | **7.05 / 15.96 / 42.13** |
| `robot_hand_grasp_apple`‡ | 6.30 / 20.16 / 64.89 | **5.47 / 18.37 / 59.37** |
| `bunny_cloth`§ | 16.74 / 32.23 / 69.29 | **13.99 / 22.32 / 38.03** |

*Mean across seeds 7, 8, 9 on 1× A100-SXM4-40GB. Cosine schedule `T_max` differs between the 4,000-step and 12,000-step
sweeps, so compare backbones only within a single table.*

### Throughput (not engineered)

The table compares single-world `libuipc` stepping against 512-world batched forward stepping of the trained PyTorch
world models on the same 1× A100-SXM4-40GB. Neither path is engineered for peak throughput (no `torch.compile`, no
fused Triton kernels, no bf16 inference copy, and `libuipc` steps one world per process).

| benchmark arm | `libuipc` 1-world (w/s; ms/f) | MLP 512-world (w/s) | RigidFormer 512-world (w/s) |
|---|---:|---:|---:|
| `kirchhoff_rod_bending` | 383.3 (2.61 ms/f) | 1,628,717 | 90,690 |
| `abd_fem_cube_stack` base | 116.8 (8.56 ms/f) | 699,054 | 19,498 |
| `abd_fem_cube_stack` floor | 116.3 (8.60 ms/f) | 578,509 | 19,835 |
| `robot_hand_grasp_apple` | 107.9 (9.27 ms/f) | 1,603,523 | 187,231 |
| `bunny_cloth` | 159.4 (6.27 ms/f) | — | — |

*Mean throughput across seeds 7–9 from the converged 12,000-step runs (`bunny_cloth` timed `libuipc` data collection
only; batched Patch-NDM rollout throughput was not logged in that script).*

## Why RigidFormer helps here

- **Permutation-structured multi-body coupling:** on `kirchhoff_rod_bending` (48 rod vertices, 36 dynamic) and
  `abd_fem_cube_stack` (128 cubes in 8 alternating rigid/soft layers), each token carries the same local state schema
  and interacts through shared attention weights rather than memorizing fixed index-to-index couplings across a wide
  flattened input vector (`128 × 27 = 3,456` state coordinates for the cube stack).
- **Local patch dynamics on thin cloth:** on `bunny_cloth`, compressing the 400-vertex mesh into 32 geodesic patches
  (`shell_patches.py`) gives a 32-frame vertex RMSE of 38.70 mm for RigidFormer and 66.37 mm for the flat MLP.
  The 99th percentile of edge strain is 0.49 and 0.85, respectively.
- **Small gain when only one free body moves:** on `robot_hand_grasp_apple`, 17 of 18 bodies are teacher-forced hand
  links and only one rigid apple is integrated, so the open-loop gap narrows to −12.7% at 8 frames and −4.0% at 32
  frames.

## Installation and Quickstart

Install `pyuipc` (`0.0.30`) in a CUDA Python environment (see
[`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc)) and clone
[`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) at commit `6f53ba00b4` for the scene
assets (`UIPC_SAMPLES_DIR`). No upstream meshes are redistributed in this repository.

**1. Generate randomized offline trajectories on one GPU:**

```bash
export UIPC_SAMPLES_DIR=/path/to/libuipc-samples
python benchmarks/libuipc/step1_data.py \
    --scene kirchhoff_rod_bending \
    --episodes 60 \
    --out-dir logs/libuipc/data/kirchhoff_rod_bending
```

**2. Train MLP and RigidFormer side by side:**

```bash
python benchmarks/libuipc/step1_train.py \
    --data-dir logs/libuipc/data/kirchhoff_rod_bending \
    --out-dir logs/libuipc/runs/rods_rf_s7 \
    --net rigidformer --size 128 --layers 3 --heads 4 \
    --steps 12000 --window 8 --seed 7

# Cloth patch world model (bunny_cloth):
python benchmarks/libuipc/step1_bunny_train.py \
    --data-dir logs/libuipc/data/bunny_cloth \
    --out-dir logs/libuipc/runs/bunny_rf_s7 \
    --net rigidformer --size 128 --layers 3 --heads 4 \
    --steps 12000 --window 8 --seed 7
```

**3. Render `.npz` rollouts headlessly with Open3D Filament:**

```bash
python tools/render_libuipc_rollout.py \
    --npz logs/libuipc/kirchhoff_rod_bending_traj.npz \
    --out logs/kirchhoff_rod_bending.webp
```

For asset-backed scenes (`abd_fem_cube_stack`, `robot_hand_grasp_apple`, `bunny_cloth`), pass
`--samples-dir "$UIPC_SAMPLES_DIR"`.

## Provenance

- `pyuipc==0.0.30` ([`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc), Apache-2.0)
- [`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) @
  `6f53ba00b4ffbacc3ce1857be5a6df664bbf9f7d` (Apache-2.0)
- PyTorch `2.11.0+cu126`, Triton `3.6.0`, NumPy `2.5.1`, NVIDIA driver `580.196.07`, 1× A100-SXM4-40GB

## References

- **libuipc:** K. Huang et al. *libuipc: Unified Incremental Potential Contact Library.*
  [code](https://github.com/spiriMirror/libuipc) · [samples](https://github.com/spiriMirror/libuipc-samples)
- **StiffGIPC:** K. Huang, X. Lu, H. Lin, T. Komura, M. Li. *StiffGIPC: Advancing GPU IPC for Stiff Affine-Deformable
  Simulation.* ACM Transactions on Graphics 44(4), 2025. [DOI](https://doi.org/10.1145/3735126) ·
  [arXiv:2411.06224](https://arxiv.org/abs/2411.06224)
- **GIPC:** K. Huang, F. M. Chitalu, H. Lin, T. Komura. *GIPC: Fast and Stable Gauss-Newton Optimization of IPC Barrier
  Energy.* ACM Transactions on Graphics 43(2), 2024. [DOI](https://doi.org/10.1145/3643028)
- **IPC:** M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman. *Incremental
  Potential Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics.* ACM Transactions on Graphics 39(4),
  2020. [DOI](https://doi.org/10.1145/3386569.3392425)
- **RigidFormer:** Z. Dou, M. Guo, H. Wu, D. Roble, T. Stuyck, W. Matusik. *RigidFormer: Learning Rigid Dynamics using
  Transformers.* NeurIPS 2026. [arXiv:2605.09196](https://arxiv.org/abs/2605.09196)
