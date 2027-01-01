# Installation

Install the library with pip, or include the simulator and data with the setup script.

| | `pip install` | `scripts/setup.sh` |
|---|---|---|
| world models (an MLP and a Transformer-based network structure, i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)), policies, algorithms, kinematics, in Python | yes | yes |
| offline world-model fits on collected datasets (`ndm_gym.wmbench.fit`) | yes, with the data and a CUDA GPU | yes |
| training, evaluation, data collection (`ndm-train`, `ndm-eval`, `ndm_gym.wmbench.collect`) | no | yes |
| Isaac Lab 3, Newton and MuJoCo-Warp at the tested versions | no | yes |
| the G1 description and the LAFAN1 motions in `data/` | no (`tools/download_data.sh`) | yes |

## The library

We test the library on Linux with Python 3.12 and 3.13. You can install directly from GitHub without Git or a local checkout.

```bash
python -m pip install https://github.com/Frank-ZY-Dou/ndm-gym/archive/refs/heads/main.zip
```

Try it from any directory.

```python
import ndm_gym

model = ndm_gym.make_world_model("supertrack")
```

This builds an untrained G1 model on the CPU. Pass `"supermimic"` to predict state increments instead.
[Take a differentiable step](quickstart.md#world-models-in-python) without downloading motion data.

The library installs PyTorch (2.9 or newer), NumPy and MuJoCo for MJCF kinematics. On Linux, pip uses PyTorch's CUDA build from
PyPI. For a CPU-only install, install PyTorch from its CPU index first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install https://github.com/Frank-ZY-Dou/ndm-gym/archive/refs/heads/main.zip
```

From a clone, `pip install -e .` enables editable installation with the repository's `data/`:

```bash
git clone --recursive https://github.com/Frank-ZY-Dou/ndm-gym.git && cd ndm-gym
pip install -e ".[test]"
bash tools/download_data.sh --no-usd    # the G1 description (BSD-3-Clause) and the LAFAN1 motions (CC BY-NC-ND 4.0)
```

`--no-usd` skips USD conversion, which needs Isaac Lab and is used only by the simulator. G1 kinematics, the Transformer
and the motion library read `data/g1_description/g1_29dof.xml`. Without a clone, supply a path to
`ArticulationKinematics` instead of using `data/` (see
[Quickstart](quickstart.md#the-transformer)).

Optional dependencies:

| extra | installs | for |
|---|---|---|
| `ndm_gym[hand]` | MuJoCo-Warp, Warp and MuJoCo at the tested versions, h5py | the hand-object task's simulator (`train_hand`); the cube reorientation's (`train_wuji_reorientation`); the manipulation and bimanual tasks' simulator and their demonstration files (`train_robomimic`) |
| `ndm_gym[render]` | Pillow, matplotlib | the rendering and plotting scripts in `tools/` (they also call ffmpeg) |
| `ndm_gym[sim]` | MuJoCo-Warp, Warp, Newton and MuJoCo at the versions of Isaac Lab's lock | the simulator's packages that pip can install; Isaac Lab 3 itself comes from `scripts/setup.sh` |
| `ndm_gym[contacts]` | SciPy | the MuJoCo world models' contact inputs (`fit_mjcf --contacts`) |
| `ndm_gym[test]` | pytest, Pillow, PyYAML, SciPy, h5py | `tests/` |
| `ndm_gym[docs]` | MkDocs Material, mkdocstrings | this site: `mkdocs serve` |
| `ndm_gym[dev]` | test, docs, ruff, pre-commit | development |

Fused GPU kernels (`ndm_gym.kernels`, the world models' inference copies) need a CUDA GPU and Triton, included in
PyTorch's CUDA builds for Linux.

RoboKit's examples run in RoboKit's own environment, with torch and this library importable
(`pip install -e . --no-deps` there; see [RoboKit's planner on a world model](tasks/robokit.md#setup)). mbrl-lib's
controller runs in an environment of its own too, which `benchmarks/mbrl_lib/scripts/setup_env.sh` builds from its
pinned versions ([mbrl-lib's planner on a world model](tasks/mbrl.md#setup)).

Without the simulator, the modules and commands that need it raise `ndm_gym.sim.SimulatorNotInstalled`:

```console
$ ndm-train --algo supertrack
ndm_gym.sim.SimulatorNotInstalled: ndm-train needs Isaac Lab 3 with Newton and MuJoCo-Warp: run scripts/setup.sh, which
installs them (a pip install of this repository gives the library without the simulator). Not installed: isaaclab,
isaaclab_newton, newton, warp, mujoco_warp
```

## Everything

Linux with an NVIDIA GPU (driver for CUDA 12.6 or newer):

```bash
git clone --recursive https://github.com/Frank-ZY-Dou/ndm-gym.git && cd ndm-gym
bash scripts/setup.sh                 # Isaac Lab 3 and locked dependencies into ~/ndm_gym/venv, motions and G1 into data/
source ~/ndm_gym/venv/bin/activate    # ndm-train and ndm-eval on PATH
```

`scripts/setup.sh` (set `WS` to install elsewhere than `~/ndm_gym`):

1. installs uv, clones Isaac Lab 3 at the pinned commit and installs it with its locked dependencies into `$WS/venv`;
2. replaces torch, torchvision and warp by the CUDA 12 builds of the same versions (the lock pins CUDA 13 builds, which
   need driver 580 or newer);
3. downloads the LAFAN1 motions and the G1 description into `data/`, checks them against `tools/download_data.sha256`
   and converts the G1 to MJCF and USD (`tools/download_data.sh`);
4. installs `ndm_gym` editable, with the test extras.

The script stops at the first failure and can be rerun. See [Tasks](tasks.md) for other data downloads.

## Checks

```bash
make lint         # ruff, as in CI
make test-fast    # the tests without those marked slow; they read data/, the simulator's tests need a GPU and Isaac Lab
make docs         # this site, into site/ (pip install -r docs/requirements.txt)
```

```bash
python -m pytest tests          # CPU; the equivalence tests compare against third_party/supermimic
```
