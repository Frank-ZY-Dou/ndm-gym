# Real-time locomotion (PMM)

Contributed by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).

[PMM](https://github.com/physicalizing/PMM)'s released interactive-locomotion model steered by a joystick on the CPU, from PMM's
own code (the submodule `third_party/pmm`): its generator plans from the stick every 0.1 s, its tracking policy executes the
plan on the Geno ragdoll in MuJoCo or in its learned world model.

**The character follows the paper's three routes without a fall, in physics and in the learned world model alike.**

## Results

| | in physics | in the world model |
|---|---:|---:|
| **the paper's three benchmark routes, 9 min** | | |
| Deliv., %&nbsp;↑ | 85.0 | 85.1 |
| Cover., %&nbsp;↑ | 96.8 | 96.7 |
| Path, cm&nbsp;↓ | 19.5 | 19.3 |
| falls&nbsp;↓ | 0 | 0 |

PMM's ONNX export in ONNX Runtime 1.32.0 with MuJoCo 3.15.0, both on the CPU. G's noise seeds 0-2, one character per route and seed.

- **PMM's eight joystick scripts,** each with seeds 0-2 in physics and in the world model: no fall in 48 runs.
- **PMM's browser demo,** its 10 s golden run of four characters: the root within 2.4e-5 m of the browser's, falls identical.

No run fell. [Commands, keyboard control, every cell and the parity with PMM's browser demo](../../benchmarks/pmm_locomotion/README.md).

For the same released model, PMM's authors report Deliv. 85.9 %, Cover. 94.3 % and Path 19.2 cm with 64 characters per cell on MuJoCo Warp, starting from walking; the runs here use one character per cell starting from standing, so the two sets of numbers are kept separate.

## The clip

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/pmm/realtime_hud.webp" alt="PMM's Geno character steered by held keys with its learned world model in place of a simulator: the skinned Geno on the left and its ragdoll on the right playing the same predicted motion, the held keys at the top left, the modules with their rates and times per call at the top, the ground force of each foot on the right, from inverse dynamics" width="100%"/></p>
<p align="center"><i>PMM's model with its learned world model W in place of the simulator (G, π and W on the CPU, no MuJoCo step), steered by held keys (<code>keys_route.json</code>), G's noise seed 0: run, sprint, a 90° turn, a zigzag of cuts, a sprint reversal, two 135° turns, a stop; 20 s in real time, no fall. The skinned Geno and the ragdoll play the same motion, the body states W predicted; the times are medians per call on 4 CPU threads; the forces are inverse dynamics of the motion W predicts (a non-negative contact fit on Geno's MuJoCo model), as W predicts no forces.</i></p>
<p align="center"><sub>A render of PMM's networks, trained on LAFAN1-resolved (LAFAN1, © 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0, re-solved onto the Geno character), for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

The video shows the whole key route. The second row of the [home page](../index.md)'s teaser shows three windows of it.

## How it runs

[PMM](https://github.com/physicalizing/PMM)'s released interactive-locomotion model (MIT, the PMM authors), steered by a
joystick on the CPU. Every 0.1 s its motion generator G plans the next motion from the stick. Its tracking policy π
executes the plan on the Geno ragdoll in MuJoCo, or its learned world model W predicts the body in MuJoCo's place.

The code is PMM's own, in the submodule `third_party/pmm`; `benchmarks/pmm_locomotion` drives one character from a
script, key presses or a route, without the library.

## Commands

```bash
pip install -e '.[pmm]'                      # onnxruntime (the tables: 1.32.0) and MuJoCo 3.15.0
bash benchmarks/pmm_locomotion/download.sh    # third_party/pmm (not in --recursive) at the pinned commit, SHA-256 checked
python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz        # or --mode wm, kinematic
# the keyboard, in MuJoCo's viewer: arrows steer, Page Up / Page Down change the gait
python -m benchmarks.pmm_locomotion.interactive --mode physics
python -m benchmarks.pmm_locomotion.evaluate --out pmm/evaluation.json                         # the table's numbers
MUJOCO_GL=egl python -m benchmarks.pmm_locomotion.render plain --rollout pmm/tour.npz --out tour.webp --fps 30
python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --out pmm/route_hud.npz
MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out pmm/route_hud.mp4 --jobs 4   # the video above
```

The teaser tiles' render commands are in the benchmark's [Commands](../../benchmarks/pmm_locomotion/README.md#commands).

The commands, the metrics, every cell, the parity check and the speed: [`benchmarks/pmm_locomotion`](../../benchmarks/pmm_locomotion/README.md). Paper: PMM: Physicalizing the Motion Manifold through Supervised Tracking ([project page](https://physicalizing.github.io/), [arXiv:2612.26671](https://arxiv.org/abs/2612.26671)).
