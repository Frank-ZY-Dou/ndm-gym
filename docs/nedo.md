# Learned implicit-Euler optimization for deformable interaction (NeDO)

An implicit-Euler step minimizes an incremental potential over cloth, volumetric soft bodies, and rigid contacts.
Instead of replacing that optimization loop with a one-shot state predictor, **NeDO** (*Neural Deformable Optimizer*;
widened to *Neural Dynamics Optimizer* in the Newton solver port) keeps the exact physical energy gradient and replaces
only the inner update step with a compact graph neural network, paired with Divide and Truncate (DAT) collision
truncation at each iterate. The authors report zero-shot generalization across unseen garments, materials, and
volumetric meshes, and penetration-free rollouts.

NDM Gym wraps both unmodified Apache-2.0 upstream NeDO backends *(results ongoing)*:

- **Robot and soft-body / cloth coupling (`NedoNewtonEnv`):** wraps
  [`newton_neural.nedo.SolverNeDO`](https://github.com/newton-physics/newton-neural/pull/8) alongside
  [Newton](https://github.com/newton-physics/newton)'s classical Vertex Block Descent solver (`SolverVBD`) on
  identically built procedural models (`grasp_soft`, `grasp_cloth`, `box_on_soft`, `cloth_on_boxes`), supporting
  caller-supplied soft-body offsets on reset and per-frame gripper target inputs (with open-loop reference trajectories
  for benchmarking).
- **Human-garment and Franka cloth folding (`NedoStandaloneRunner`):** wraps standalone
  [`zhojyu/nedo`](https://github.com/zhojyu/nedo) (`Solver`, `JointBody`, and DAT) to run official scene YAMLs
  (`franka`, `two-layers`, etc.) via unmodified `infer.py`, or custom human/robot collider mesh sequences.

## Installation

Set `NEDO_WS` (defaults to `~/ndm_gym/nedo`). `scripts/install_nedo.sh` clones both pinned Apache-2.0 commits, checks
that both trees are clean, and builds an isolated `uv` environment (`$NEDO_WS/venv_newton`) for `SolverNeDO` without
modifying an existing `ndm_gym` environment:

```bash
export NEDO_WS="${NEDO_WS:-$HOME/ndm_gym/nedo}"
scripts/install_nedo.sh                   # clones zhojyu/nedo and builds isolated $NEDO_WS/venv_newton
tools/download_nedo_examples.sh           # optional: downloads official human-garment and Franka scenes into $NEDO_WS/src/nedo-examples
```

- **Newton `SolverNeDO` backend** runs with `$NEDO_WS/venv_newton/bin/python`.
- **Standalone `zhojyu/nedo` backend** runs with your main `ndm_gym` Python (e.g. `$HOME/ndm_gym/venv/bin/python`, or
  any Python 3.12 environment providing `torch>=2.5`, `warp-lang>=1.10`, `numpy>=2.0`, `scipy>=1.14`, `PyYAML>=6.0`,
  `trimesh>=5.1`) with `PYTHONPATH="$NEDO_WS/src/nedo"`.

## Quickstart

**1. Run `SolverNeDO` and `SolverVBD` side by side (no external assets required):**

```bash
"$NEDO_WS/venv_newton/bin/python" benchmarks/nedo_interaction/bench_nedo_vbd.py \
    --scenes grasp_soft grasp_cloth box_on_soft cloth_on_boxes \
    --solvers nedo vbd --alternate-order --device cuda:0 --cuda-graph \
    --save-npz-dir logs/nedo_npz \
    --out logs/nedo_vbd_bench.json
```

Pass `--device cpu --frames 10` for a CPU verification without a GPU.

**2. Render exported `.npz` rollouts headlessly to `.webp`:**

`tools/render_nedo_rollout.py` renders `.npz` files written by `NedoNewtonEnv.record_episode` or
`export_standalone_npz` (it does not read upstream `infer.py`'s `rollout.npz` schema):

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

## References

- **NeDO:** J. Zhou, C. Zhou, J. Cao, M. Macklin, A. H. Chen. *Neural Deformable Optimizer.* 2026.
  [paper](https://zhoujingyu.com/nedo.pdf) · [project page](https://zhoujingyu.com/nedo/) ·
  [standalone code](https://github.com/zhojyu/nedo) ·
  [Newton `SolverNeDO` PR #8](https://github.com/newton-physics/newton-neural/pull/8)
- **Vertex Block Descent (VBD):** A. H. Chen, Z. Liu, Y. Yang, C. Yuksel. *Vertex Block Descent.* ACM TOG 2024.
  [arXiv:2403.06321](https://arxiv.org/abs/2403.06321)
- **Divide and Truncate (DAT):** A. H. Chen, J. Hsu, Y. Ayman, M. Macklin. *Divide and Truncate: A Penetration and
  Inversion Free Framework for Coupled Multi-physics Systems.* 2026.
  [arXiv:2604.15513](https://arxiv.org/abs/2604.15513)
- **Newton:** [newton-physics/newton](https://github.com/newton-physics/newton)
