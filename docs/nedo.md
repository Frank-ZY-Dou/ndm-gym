# Learned implicit-Euler optimization for deformable interaction (NeDO)

An implicit-Euler step minimizes an incremental potential over cloth, volumetric soft bodies, and rigid contacts.

Instead of replacing that optimization loop with a one-shot state predictor, **NeDO** (*Neural Deformable Optimizer*;
widened to *Neural Dynamics Optimizer* in the Newton solver port) keeps the exact physical energy gradient and replaces
only the inner update step with a compact graph neural network, paired with Divide and Truncate (DAT) collision
truncation at each iterate.

The authors report that it generalizes without retraining or fine-tuning to unseen scenarios (multi-layer garments,
stitched panels, volumetric elasticity) and gives penetration-free simulation.

NDM Gym wraps both unmodified Apache-2.0 upstream NeDO backends:

- **Robot and soft-body / cloth coupling (`NedoNewtonEnv`):** wraps a pinned snapshot of an open upstream **draft PR**
  ([`newton-physics/newton-neural` PR #8](https://github.com/newton-physics/newton-neural/pull/8) @ `64911417`,
  `newton_neural.nedo.SolverNeDO`) alongside [Newton](https://github.com/newton-physics/newton)'s classical Vertex Block
  Descent solver (`SolverVBD`) on identically built procedural models (`grasp_soft`, `grasp_cloth`, `box_on_soft`,
  `cloth_on_boxes`, plus five 4,225–10,201-vertex high-resolution scenes, four of them measured), supporting
  caller-supplied soft-body offsets on reset and per-frame gripper target inputs.

    Upstream caveat: *"NeDO rigid is an experiment. It may change drastically at any time, and its performance is not
    guaranteed."*

- **Human-garment and Franka cloth folding (`NedoStandaloneRunner`):** wraps standalone
  [`zhojyu/nedo`](https://github.com/zhojyu/nedo) @ `50b39c71` (`Solver`, `JointBody`, and DAT) to run official scene
  YAMLs (`franka`, `two-layers`, etc.) via unmodified `infer.py`, or custom human/robot collider mesh sequences
  (defaults to `use_joint_body=False` matching every upstream config except `kick`; requires CUDA for inference).

## Results

### Newton scenes

*A gripper lifts a soft cube (`grasp_soft`) and a cloth (`grasp_cloth`), a box lands on a soft block (`box_on_soft`),
and a cloth falls over two boxes and a ball (`cloth_on_boxes`). Three scenes come from upstream `SolverNeDO` examples
and `grasp_cloth` is added here (none comes from VBD's examples).*

*Both solvers run on identically built models over one grid of substeps per 1/60 s frame × iterations per substep.*

| goal | configuration | result |
|---|---|---|
| `grasp_soft`: time to the target, not engineered | NeDO†, 2 substeps × 5 iterations | 3.27 ms/frame; 4/4 repeats; 1× A100 40GB |
| `grasp_cloth`: time to the target, not engineered | NeDO†, 2 substeps × 5 iterations | 5.53 ms/frame; 4/4 repeats; 1× A100 40GB |
| `cloth_on_boxes`: time to the target, not engineered | NeDO†, 2 substeps × 5 iterations | 5.39 ms/frame; 4/4 repeats; 1× A100 40GB |
| `box_on_soft`: time to the target, not engineered | VBD, 2 substeps × 5 iterations | 1.30 ms/frame; 4/4 repeats; 1× A100 40GB |

Target: the scene check passes in 4 of 4 repeats. The table gives the lowest median ms/frame on the tested grid.

*† NeDO's rigid bodies use upstream's experimental learned rigid optimizer ("may change drastically at any time, and its
performance is not guaranteed").*

**Neither solver is cheaper everywhere: the lowest passing ms/frame is NeDO's in three scenes and VBD's in `box_on_soft`.**

| NeDO† (`grasp_soft`) | VBD (`grasp_soft`) |
|---|---|
| ![NeDO on grasp_soft](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/grasp_soft_nedo.webp) | ![VBD on grasp_soft](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/grasp_soft_vbd.webp) |
| **NeDO† (`grasp_cloth`)** | **VBD (`grasp_cloth`)** |
| ![NeDO on grasp_cloth](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/grasp_cloth_nedo.webp) | ![VBD on grasp_cloth](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/grasp_cloth_vbd.webp) |

*Passing repeat 0 at 5 substeps × 10 iterations for both solvers: `grasp_soft` (top) and `grasp_cloth` (bottom).*

Lowest 4/4 cell per solver, side by side:

| scene | NeDO† | VBD |
|---|---|---|
| `grasp_soft` | 3.27 ms/frame (2 × 5) | 5.47 ms/frame (5 × 6) |
| `grasp_cloth` | 5.53 ms/frame (2 × 5) | none: at most 3 of 4 repeats in any cell |
| `cloth_on_boxes` | 5.39 ms/frame (2 × 5) | 5.58 ms/frame (2 × 5) |
| `box_on_soft` | 11.14 ms/frame (5 × 8) | 1.30 ms/frame (2 × 5) |

*† NeDO's rigid bodies use upstream's experimental learned rigid optimizer in all four scenes.*

- At equal settings VBD's median ms/frame is lower in 18 of 24 cells (1.56–2.29× in `grasp_soft`, `grasp_cloth`, and
  `box_on_soft`).

    Where both pass 4/4 (11 cells), VBD is lower in 5 (`grasp_soft`: 3 cells, 1.78–1.82×; `box_on_soft`: 2 cells,
    2.27–2.29×) and NeDO† is lower in 6 (`cloth_on_boxes`: 1.01–1.08×, with overlapping four-repeat ranges at 5 × 4 and
    5 × 10).

- Lowest 4/4 cells, at different `dt` values on this grid: `box_on_soft` VBD 1.30 ms/frame (2 × 5) and NeDO† 11.14
  ms/frame (5 × 8), ratio 8.57×; `grasp_soft` NeDO† 3.27 ms/frame (2 × 5) and VBD 5.47 ms/frame (5 × 6), ratio 1.67×.
- Both solvers vary between identical repeats: NeDO† on `box_on_soft` at 2 × 10, 5 × 4, and 5 × 6 and on `grasp_cloth`
  at 5 × 4; VBD on `grasp_cloth` from 5 × 6 to 5 × 10.

Full grid: median ms/frame (IQR) and passes out of 4.

| scene | substeps × iterations | NeDO† | NeDO† passes | VBD | VBD passes |
|---|---|---|---|---|---|
| `grasp_soft` | 2 × 5 | 3.27 (0.01) | 4/4 | 1.79 (0.01) | 0/4 |
| `grasp_soft` | 2 × 10 | 6.17 (0.01) | 4/4 | 3.25 (0.01) | 0/4 |
| `grasp_soft` | 5 × 4 | 6.76 (0.02) | 4/4 | 3.78 (0.01) | 0/4 |
| `grasp_soft` | 5 × 6 | 9.71 (0.02) | 4/4 | 5.47 (<0.01) | 4/4 |
| `grasp_soft` | 5 × 8 | 12.66 (0.03) | 4/4 | 7.02 (0.03) | 4/4 |
| `grasp_soft` | 5 × 10 | 15.57 (0.02) | 4/4 | 8.55 (0.02) | 4/4 |
| `grasp_cloth` | 2 × 5 | 5.53 (0.16) | 4/4 | 3.23 (0.01) | 0/4 |
| `grasp_cloth` | 2 × 10 | 8.87 (0.45) | 4/4 | 5.23 (0.07) | 0/4 |
| `grasp_cloth` | 5 × 4 | 12.86 (0.23) | 3/4 | 8.26 (0.15) | 0/4 |
| `grasp_cloth` | 5 × 6 | 15.97 (0.04) | 4/4 | 10.22 (0.21) | 3/4 |
| `grasp_cloth` | 5 × 8 | 19.25 (0.41) | 4/4 | 11.99 (0.05) | 2/4 |
| `grasp_cloth` | 5 × 10 | 22.63 (0.10) | 4/4 | 14.01 (0.02) | 3/4 |
| `cloth_on_boxes` | 2 × 5 | 5.39 (0.04) | 4/4 | 5.58 (0.05) | 4/4 |
| `cloth_on_boxes` | 2 × 10 | 8.59 (0.01) | 4/4 | 9.25 (0.13) | 4/4 |
| `cloth_on_boxes` | 5 × 4 | 11.84 (0.36) | 4/4 | 12.09 (0.14) | 4/4 |
| `cloth_on_boxes` | 5 × 6 | 15.35 (0.37) | 4/4 | 15.99 (0.06) | 4/4 |
| `cloth_on_boxes` | 5 × 8 | 18.49 (0.24) | 4/4 | 19.22 (0.16) | 4/4 |
| `cloth_on_boxes` | 5 × 10 | 21.76 (0.09) | 4/4 | 21.99 (0.09) | 4/4 |
| `box_on_soft` | 2 × 5 | 2.84 (<0.01) | 0/4 | 1.30 (0.01) | 4/4 |
| `box_on_soft` | 2 × 10 | 5.49 (0.01) | 2/4 | 2.44 (0.02) | 4/4 |
| `box_on_soft` | 5 × 4 | 5.83 (0.01) | 2/4 | 2.70 (<0.01) | 4/4 |
| `box_on_soft` | 5 × 6 | 8.49 (0.05) | 2/4 | 3.80 (0.02) | 4/4 |
| `box_on_soft` | 5 × 8 | 11.14 (0.04) | 4/4 | 4.90 (0.01) | 4/4 |
| `box_on_soft` | 5 × 10 | 13.78 (0.07) | 4/4 | 6.01 (0.01) | 4/4 |

*Median and IQR (`P75 - P25`) over 4 repeats (AB BA BA AB) of each repeat's median frame time (frames 2–end, CUDA graph, 1× A100 40GB).
Pass: final-state check (upstream; `grasp_cloth` ours); defaults VBD fp32, NeDO† TF32 + `torch.compile` + experimental rigid.*

Provenance: Newton `1.8.0`, Warp `1.19.0`, PyTorch `2.15`, `newton-neural @ 64911417` (`nedo_deformable.pt` sha256
`11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005`, `nedo_rigid.pt` sha256
`1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be`). Recorded before `reset()`
rebuilt the BVH on every reset; timings exclude `reset()`.

### High-resolution, high-stiffness and multi-layer Newton scenes (4,225–10,201 vertices)

Two solvers advance the same cloth over rigid obstacles, in two layers or between moving grippers.
Each configuration must meet the physical quality thresholds on all four repeats.

| goal | configuration | result |
|---|---|---|
| `cloth_drape_4k_stiff` (4,225 verts): time to the target, not engineered | NeDO, 2 substeps × 5 iterations | 4.76 ms/frame (IQR 0.22); 4/4 repeats; 1× A100 40GB |
| `cloth_drape_10k_stiff` (10,201 verts): time to the target, not engineered | NeDO, 2 substeps × 10 iterations | 13.85 ms/frame (IQR 0.42); 4/4 repeats; 1× A100 40GB |
| `multilayer_cloth_5k` (4,802 verts, 2 layers): time to the target, not engineered | NeDO, 2 substeps × 5 iterations | 6.17 ms/frame (IQR 0.14); 4/4 repeats; 1× A100 40GB |

NeDO reaches the strain threshold with fewer substeps on all three drapes. VBD takes less time per frame at
identical settings on those drapes. Neither solver passes the grasp, and the soft beam was not measured.

| scene | vertices | stiffness | contact | bodies |
|---|---|---|---|---|
| `cloth_drape_4k_stiff` | 4,225 (`64×64`) | 5× stiffer cloth | cloth over sphere & two boxes | static |
| `cloth_drape_10k_stiff` | 10,201 (`100×100`) | 10× stiffer cloth | cloth over sphere & two boxes | static |
| `multilayer_cloth_5k` | 4,802 (`2 × 48×48`) | stiff two-layer cloth | inter-layer & self-contact drape | static |
| `grasp_cloth_4k_stiff` | 4,225 (`64×64`) | 5× stiffer cloth | robotic pinch & lift | 3 dynamic gripper bodies |
| `soft_beam_4k_stiff` | 4,225 (clamped tet) | 10× stiffer Neo-Hookean | cantilever impacting rigid anvil | static anvil |

On the four completed scenes, both solvers run unmodified with their upstream defaults on identically built procedural
Newton models over a 7-cell grid (`2×5` to `10×20`), with CUDA graphs on one A100-SXM4-40GB.
The four repeats run in AB, BA, BA, AB order (`--order abba`), with NeDO as A and VBD as B.
Trajectories are not compared with a reference. All four repeats must satisfy the following conditions.

- Finite trajectory and static/dynamic collider penetration `<= 3.0 mm` across all frames.
- Worst-frame 99th-percentile mesh edge strain `<= 0.15` and `max_edge_ratio <= 2.5`.
- Stability: `max_z > 0.25 m` and `min_z > -0.005 m` on drapes; `max_z > 0.08 m` and `min_z > -0.01 m` on grasp.
- Multi-layer inversion `<= 0.5%` on `multilayer_cloth_5k` (top-layer vertices more than 2.0 mm below the bottom layer).

- `grasp_cloth_4k_stiff`: no cell on the tested `2×5`–`10×20` grid passes 4/4 for either NeDO† or VBD (`0/4` on all 7 cells).
- `soft_beam_4k_stiff`: not measured. With the deformable weight packaged at `newton-neural @ 64911417`, NeDO's own
  first-call check stops the run on frame 0: the TF32 network differs from its IEEE-float32 eager call by `0.0264`, above
  the `0.02` tolerance. VBD was not run on this scene.

*† On `grasp_cloth_4k_stiff`, NeDO's 3 gripper bodies use upstream's experimental learned rigid optimizer
(`rigid_compliant_alm=False`); VBD uses its compliant-ALM rigid model.*

Lowest 4/4 cell per solver, side by side (median steady ms/frame, frames 2–end, CUDA graph, 1× A100 40GB; lowest passing
cell on this 7-cell grid, not engineered):

| scene | vertices | NeDO lowest 4/4 cell | VBD lowest 4/4 cell | VBD / NeDO time ratio (this grid) |
|---|---:|---|---|---:|
| `cloth_drape_4k_stiff` | 4,225 | 4.76 ms/frame (`2 × 5`, strain p99 0.114) | 11.40 ms/frame (`5 × 10`, strain p99 0.127) | 2.40× |
| `cloth_drape_10k_stiff` | 10,201 | 13.85 ms/frame (`2 × 10`, strain p99 0.093) | 30.33 ms/frame (`5 × 20`, strain p99 0.138) | 2.19× |
| `multilayer_cloth_5k` | 4,802 | 6.17 ms/frame (`2 × 5`, strain p99 0.105, inv 0.00%) | 19.15 ms/frame (`5 × 10`, strain p99 0.110, inv 0.00%) | 3.11× |
| `grasp_cloth_4k_stiff` | 4,225 + 3 bodies | none (`0/4` on all 7 cells, NeDO†) | none (`0/4` on all 7 cells) | — |
| `soft_beam_4k_stiff` | 4,225 (clamped) | stopped on frame 0 by TF32 check at `64911417` (`0.0264 > 0.02`) | not run | — |

Full 7-cell grid on the four completed scenes (median steady ms/frame, IQR in parentheses, worst-repeat `edge_strain_p99`,
and passes out of 4 repeats):

| scene | substeps × iters | NeDO ms/f (IQR) | NeDO strain p99 | NeDO pass |
| --- | --- | ---: | ---: | ---: |
| `cloth_drape_4k_stiff` | 2 × 5 | 4.76 (0.22) | 0.114 | 4/4 |
| `cloth_drape_4k_stiff` | 2 × 10 | 6.72 (0.20) | 0.045 | 4/4 |
| `cloth_drape_4k_stiff` | 5 × 5 | 12.48 (0.43) | 0.138 | 4/4 |
| `cloth_drape_4k_stiff` | 5 × 10 | 16.35 (0.29) | 0.049 | 4/4 |
| `cloth_drape_4k_stiff` | 5 × 20 | 27.93 (0.41) | 0.046 | 4/4 |
| `cloth_drape_4k_stiff` | 10 × 10 | 36.34 (1.59) | 0.043 | 4/4 |
| `cloth_drape_4k_stiff` | 10 × 20 | 56.37 (1.17) | 0.044 | 4/4 |
| `cloth_drape_10k_stiff` | 2 × 5 | 9.55 (0.13) | 0.240 | 0/4 |
| `cloth_drape_10k_stiff` | 2 × 10 | 13.85 (0.42) | 0.093 | 4/4 |
| `cloth_drape_10k_stiff` | 5 × 5 | 28.84 (0.87) | 0.331 | 0/4 |
| `cloth_drape_10k_stiff` | 5 × 10 | 36.52 (0.69) | 0.073 | 1/4 |
| `cloth_drape_10k_stiff` | 5 × 20 | 52.42 (0.87) | 0.038 | 4/4 |
| `cloth_drape_10k_stiff` | 10 × 10 | 76.18 (3.00) | 0.048 | 0/4 |
| `cloth_drape_10k_stiff` | 10 × 20 | 111.36 (1.72) | 0.038 | 4/4 |
| `multilayer_cloth_5k` | 2 × 5 | 6.17 (0.14) | 0.105 | 4/4 |
| `multilayer_cloth_5k` | 2 × 10 | 9.06 (0.05) | 0.044 | 4/4 |
| `multilayer_cloth_5k` | 5 × 5 | 15.72 (0.31) | 0.096 | 4/4 |
| `multilayer_cloth_5k` | 5 × 10 | 22.92 (0.23) | 0.042 | 4/4 |
| `multilayer_cloth_5k` | 5 × 20 | 36.78 (0.27) | 0.036 | 4/4 |
| `multilayer_cloth_5k` | 10 × 10 | 45.40 (0.70) | 0.039 | 4/4 |
| `multilayer_cloth_5k` | 10 × 20 | 72.94 (0.36) | 0.037 | 4/4 |
| `grasp_cloth_4k_stiff`† | 2 × 5 | 9.39 (0.19) | 0.300 | 0/4 |
| `grasp_cloth_4k_stiff`† | 2 × 10 | 14.10 (0.51) | 0.270 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 5 | 24.99 (0.46) | 0.425 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 10 | 35.91 (0.39) | 0.329 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 20 | 55.05 (1.69) | 0.327 | 0/4 |
| `grasp_cloth_4k_stiff`† | 10 × 10 | 78.31 (2.91) | 0.456 | 0/4 |
| `grasp_cloth_4k_stiff`† | 10 × 20 | 118.73 (1.85) | 0.482 | 0/4 |

VBD on the same settings:

| scene | substeps × iters | VBD ms/f (IQR) | VBD strain p99 | VBD pass |
| --- | --- | ---: | ---: | ---: |
| `cloth_drape_4k_stiff` | 2 × 5 | 2.98 (0.02) | 0.557 | 0/4 |
| `cloth_drape_4k_stiff` | 2 × 10 | 5.75 (0.12) | 0.364 | 0/4 |
| `cloth_drape_4k_stiff` | 5 × 5 | 8.37 (0.78) | 0.202 | 0/4 |
| `cloth_drape_4k_stiff` | 5 × 10 | 11.40 (0.17) | 0.127 | 4/4 |
| `cloth_drape_4k_stiff` | 5 × 20 | 17.94 (1.24) | 0.090 | 4/4 |
| `cloth_drape_4k_stiff` | 10 × 10 | 21.99 (0.13) | 0.097 | 4/4 |
| `cloth_drape_4k_stiff` | 10 × 20 | 33.18 (0.54) | 0.071 | 4/4 |
| `cloth_drape_10k_stiff` | 2 × 5 | 5.72 (0.05) | 0.905 | 0/4 |
| `cloth_drape_10k_stiff` | 2 × 10 | 8.31 (0.02) | 0.621 | 0/4 |
| `cloth_drape_10k_stiff` | 5 × 5 | 18.21 (0.27) | 0.397 | 0/4 |
| `cloth_drape_10k_stiff` | 5 × 10 | 22.78 (0.33) | 0.231 | 0/4 |
| `cloth_drape_10k_stiff` | 5 × 20 | 30.33 (0.58) | 0.138 | 4/4 |
| `cloth_drape_10k_stiff` | 10 × 10 | 47.85 (0.47) | 0.153 | 0/4 |
| `cloth_drape_10k_stiff` | 10 × 20 | 63.31 (0.49) | 0.103 | 4/4 |
| `multilayer_cloth_5k` | 2 × 5 | 5.59 (0.04) | 0.387 | 0/4 |
| `multilayer_cloth_5k` | 2 × 10 | 7.73 (0.05) | 0.234 | 0/4 |
| `multilayer_cloth_5k` | 5 × 5 | 13.53 (0.03) | 0.170 | 0/4 |
| `multilayer_cloth_5k` | 5 × 10 | 19.15 (0.07) | 0.110 | 4/4 |
| `multilayer_cloth_5k` | 5 × 20 | 29.34 (0.14) | 0.077 | 4/4 |
| `multilayer_cloth_5k` | 10 × 10 | 37.19 (0.32) | 0.065 | 4/4 |
| `multilayer_cloth_5k` | 10 × 20 | 56.39 (0.21) | 0.048 | 4/4 |
| `grasp_cloth_4k_stiff`† | 2 × 5 | 5.29 (0.05) | 0.278 | 0/4 |
| `grasp_cloth_4k_stiff`† | 2 × 10 | 8.52 (0.03) | 0.238 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 5 | 13.30 (0.05) | 0.376 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 10 | 27.03 (2.62) | 0.421 | 0/4 |
| `grasp_cloth_4k_stiff`† | 5 × 20 | 59.76 (2.18) | 0.321 | 0/4 |
| `grasp_cloth_4k_stiff`† | 10 × 10 | 79.53 (2.35) | 0.275 | 0/4 |
| `grasp_cloth_4k_stiff`† | 10 × 20 | 137.94 (6.66) | 0.209 | 0/4 |

- **Per-frame cost and the cell each solver needs:** At equal `(substeps × iterations)`, VBD's steady per-frame time is
  `0.57–0.91×` NeDO's across all 21 drape settings. VBD's worst-frame p99 edge strain at `2 × 5` and `2 × 10` is
  `0.23–0.90` (gate `0.15`), so VBD passes at `5 × 10` or `5 × 20` on this grid, while NeDO passes at `2 × 5` or `2 ×
  10`.

    NeDO's first frame (compile and cache) has a median of `0.28–0.83 s` (up to `13.5 s` on a line's first run), beside
    VBD's `0.06–0.32 s`; steady ms/frame excludes frames 0–1.

- **10K drape stability failures under NeDO:** On `cloth_drape_10k_stiff`, NeDO passes at `2 × 10`, `5 × 20`, and `10 × 20`.
  It fails at `5 × 5` (0 of 4, strain and stability), `5 × 10` (1 of 4, stability), and `10 × 10` (0 of 4, stability): there
  the cloth slides off the sphere. Its highest point is at `0.04–0.24 m`, below the `0.25 m` threshold. VBD's drapes never fail
  this gate.
- **Note on `grasp_cloth_4k_stiff`:** Neither solver passes any cell. Every repeat exceeds the edge-strain gate (p99
  `0.209–0.482`). VBD also fails to lift the cloth above `0.08 m` at `2 × 5` through `5 × 20` and in 3 of 4 repeats at
  `10 × 10` (23 of 28 repeats), and exceeds the 2.5 edge-ratio limit in 15 of 28 repeats.

    NeDO† fails the lift gate at `2 × 5` and `5 × 5` (8 of 28 repeats) and exceeds the 2.5 edge-ratio limit in 11 of 28
    repeats. Penetration stays `0.00 mm` for both.

- **Note on `soft_beam_4k_stiff`:** Under NeDO's CUDA default (`precision="tf32"`), the first-call deployment check on
  the deformable weight packaged at `newton-neural @ 64911417` compares the compiled TF32 network with an eager
  IEEE-float32 call (`tol=0.02`) and stops the run (`0.0264 > 0.02`). TF32 is the authors' default.

    In a CPU emulation of TF32 (not an A100 measurement), every output that differs by more than `0.02` belongs to one
    of the 169 clamped vertices (`fix_left=True`), whose updates the solver discards; the 4,056 free vertices stay at or
    below `0.0057` (round-to-nearest-even) or `0.0141` (truncation), depending on the rounding emulated. VBD was not run
    on this scene.

Provenance: Newton `1.8.0`, Warp `1.19.0`, PyTorch `2.15.0+cu132`, `newton-neural @ 64911417` (`nedo_deformable.pt`
sha256 `11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005`, `nedo_rigid.pt` sha256
`1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be`), 1× A100-SXM4-40GB.

### Standalone NeDO

*Upstream `zhojyu/nedo` `infer.py` as published, with checkpoint `2026-12-05.pt`, on two of its 15 example configs: a
Franka arm folding a T-shirt (`franka`) and a body climbing stairs in two garments (`two-layers`).*

| goal | configuration | result |
|---|---|---|
| `franka`: time to the target, not engineered | upstream `infer.py`, `2026-12-05.pt`, 5 iterations, dt 1/300 s | 14.655 s for 33.80 s simulated (2.31× real time); 1 run; 1× A100 40GB |
| `two-layers`: time to the target, not engineered | upstream `infer.py`, `2026-12-05.pt`, 5 iterations, dt 1/300 s | 14.722 s for 13.47 s simulated (0.91× real time); 1 run; 1× A100 40GB |

Target: the rollout completes.

**Both rollouts complete. `two-layers` shows contact depth at two checks (1.496 mm at step 180, 1.630 mm at step 240)
and none from step 300.**

| `franka` (5.7× speed) | `two-layers` (2.25× speed) |
|---|---|
| ![NeDO on franka](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/franka_nedo.webp) | ![NeDO on two-layers](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nedo/two_layers_nedo.webp) |

*Upstream `infer.py` (`2026-12-05.pt`, 5 iterations, dt 1/300 s): Franka arm folding a T-shirt (`franka`) and two-garment stair climb (`two-layers`).*

| scene | steps (simulated) | wall time | ms/step: all / steps 60–end |
| --- | --- | --- | --- |
| `franka` | 10,140 (33.80 s) | 14.655 s | 1.445 / 1.365 |
| `two-layers` | 4,040 (13.47 s) | 14.722 s | 3.644 / 3.442 |

Contact and stretch:

| scene | max contact depth at checks | max edge length ratio | edges > 4× | dropped collision candidates |
| --- | --- | --- | --- | --- |
| `franka` | 0.000 mm (169 checks) | 2.33 | 0 | 0 |
| `two-layers` | 1.630 mm at step 240; 1.496 mm at 180; 0.000 mm from 300 (68 checks) | 3.56 | 0 | 0 |

*All-step and steps 60–end ms/step use `infer.py`'s `result.json` wall-time end; checks every 60 steps. PyTorch `2.11`,
Warp `1.17`, 1× A100-SXM4-40GB.*

Provenance: `zhojyu/nedo @ 50b39c71`, checkpoint `2026-12-05.pt` (sha256
`2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`), run with `trimesh 4.11.1`, below upstream's
`trimesh>=5.1` floor.

## Installation

Set `NEDO_WS` (defaults to `~/ndm_gym/nedo`). `scripts/install_nedo.sh` clones both pinned Apache-2.0 commits, checks
that both trees are clean, and builds an isolated `uv` environment (`$NEDO_WS/venv_newton`) for `SolverNeDO` without
modifying an existing `ndm_gym` environment:

```bash
export NEDO_WS="${NEDO_WS:-$HOME/ndm_gym/nedo}"
scripts/install_nedo.sh                   # clones zhojyu/nedo and builds isolated $NEDO_WS/venv_newton
tools/download_nedo_examples.sh           # optional: downloads and SHA-256 verifies official scenes into $NEDO_WS/src/nedo-examples
```

- **Newton `SolverNeDO` backend** runs with `$NEDO_WS/venv_newton/bin/python`.
- **Standalone `zhojyu/nedo` backend** requires a CUDA-enabled Python 3.12 environment with upstream's declared
  dependencies (`torch>=2.5`, `numpy>=2.0`, `scipy>=1.14`, `PyYAML>=6.0`, `trimesh>=5.1`, `warp-lang>=1.10`, installable
  via `pip install -e ".[nedo-standalone]"`) and `PYTHONPATH="$NEDO_WS/src/nedo"`.

    By default `NedoStandaloneConfig` selects upstream's documented `checkpoints/2026-12-05.pt`; always record the exact
    checkpoint filename (e.g. `2026-12-05.pt` or `2026-12-08.pt`) beside any reported result.

## Quickstart

**1. Run `SolverNeDO` and `SolverVBD` side by side (no external assets required):**

Both solvers run on identically built Newton models with the same `substeps`, `iterations`, and `CollisionPipeline` —
**each solver with its upstream defaults** beyond the shared scene options (including self-contact on `grasp_cloth` and
`cloth_on_boxes`): `SolverVBD` uses its compliant-ALM rigid formulation in fp32 (with `use_particle_tile_solve=True` on
CUDA and `rigid_contact_history=False` on these scenes); `SolverNeDO` uses `rigid_compliant_alm=False`,
`rigid_contact_history=False`, `use_particle_tile_solve=False`, inertia-adaptive initialization, cubic contact
penalties, and TF32 networks with `torch.compile` on CUDA (FP32 without compile on CPU):

```bash
"$NEDO_WS/venv_newton/bin/python" benchmarks/nedo_interaction/bench_nedo_vbd.py \
    --scenes grasp_soft grasp_cloth box_on_soft cloth_on_boxes \
    --solvers nedo vbd --repeats 4 --order abba --device cuda:0 --cuda-graph \
    --save-npz-dir logs/nedo_npz \
    --out logs/nedo_vbd_bench.json
```

Pass `--device cpu --frames 10` for a CPU verification without a GPU (note `--cuda-graph` requires CUDA and raises on
CPU; `precision` and `compile` apply only to `solver="nedo"`).

**High-resolution scenes (4,225–10,201 vertices)**

Run each scene from the repository root in a separate process. The four measured scenes use the same seven settings.
The quality checks use the trajectory itself. No reference trajectory is required.

```bash
for scene in cloth_drape_4k_stiff cloth_drape_10k_stiff multilayer_cloth_5k grasp_cloth_4k_stiff; do
    "$NEDO_WS/venv_newton/bin/python" -m benchmarks.nedo_interaction.bench_highres_nedo_vbd \
        --scenes "$scene" --solvers nedo vbd --cells 2x5 2x10 5x5 5x10 5x20 10x10 10x20 \
        --repeats 4 --order abba --device cuda:0 --cuda-graph --out "logs/$scene.json" || exit 1
done
```

The optional `--ref-npz-dir` and `--ref-cell` arguments add distances to a separate VBD trajectory.
Those distances do not enter the reported measurements.

**2. Render exported `.npz` rollouts headlessly to `.webp`:**

`tools/render_nedo_rollout.py` renders `.npz` files written by `NedoNewtonEnv.record_episode` (`up_axis="z"`) or
`export_standalone_npz` (`up_axis="y"`, automatically rotated into Z-up for rendering; it does not read upstream
`infer.py`'s `rollout.npz` schema):

```bash
python tools/render_nedo_rollout.py \
    --npz logs/nedo_npz/grasp_soft_nedo.npz \
    --out logs/grasp_soft_nedo.webp
```

**3. Programmatic usage:**

```python
from ndm_gym.sim.nedo import NedoNewtonConfig, NedoNewtonEnv

env = NedoNewtonEnv(NedoNewtonConfig(scene="grasp_soft", solver="nedo", device="cuda:0"))
traj, metrics = env.record_episode(num_frames=240, save_path="logs/grasp_soft_nedo.npz")
```

In `record_episode` trajectories, state arrays and `action` have length `T + 1`: `action[0]` is zeros (pre-step
sentinel) and `action[t + 1]` is the control applied to transition `state[t] -> state[t + 1]`.

## References

- **NeDO:** J. Zhou, C. Zhou, J. Cao, M. Macklin, A. H. Chen. *Neural Deformable Optimizer.* 2026.
  [paper](https://zhoujingyu.com/nedo.pdf) · [project page](https://zhoujingyu.com/nedo/) ·
  [standalone code](https://github.com/zhojyu/nedo) ·
  [Newton `SolverNeDO` draft PR #8](https://github.com/newton-physics/newton-neural/pull/8)
- **Vertex Block Descent (VBD):** A. H. Chen, Z. Liu, Y. Yang, C. Yuksel. *Vertex Block Descent.* ACM TOG 2024.
  [arXiv:2403.06321](https://arxiv.org/abs/2403.06321)
- **Divide and Truncate (DAT):** A. H. Chen, J. Hsu, Y. Ayman, M. Macklin. *Divide and Truncate: A Penetration and
  Inversion Free Framework for Coupled Multi-physics Systems.* 2026.
  [arXiv:2604.15513](https://arxiv.org/abs/2604.15513)
- **Newton:** [newton-physics/newton](https://github.com/newton-physics/newton)
