# Real-time locomotion (PMM)

Contributed by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).

[PMM](https://github.com/physicalizing/PMM)'s released interactive-locomotion model (MIT, the PMM authors), steered by a joystick on the CPU. Every 0.1 s its motion generator G plans the next motion from the stick. Its tracking policy π executes the plan on the Geno ragdoll in MuJoCo, or its learned world model W predicts the body in MuJoCo's place. The code is PMM's own, in the submodule `third_party/pmm`; `benchmarks/pmm_locomotion` drives one character from a script, key presses or a route, without the library.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/pmm/realtime_hud.webp" alt="PMM's Geno character steered by held keys with its learned world model in place of a simulator: the skinned Geno on the left and its ragdoll on the right playing the same predicted motion, the held keys at the top left, the modules with their rates and times per call at the top, the ground force of each foot on the right, from inverse dynamics" width="100%"/></p>
<p align="center"><i>PMM's model with its learned world model W in place of the simulator (G, π and W on the CPU, no MuJoCo step), steered by held keys (<code>keys_route.json</code>), G's noise seed 0: run, sprint, a 90° turn, a zigzag of cuts, a sprint reversal, two 135° turns, a stop; 20 s in real time, no fall. The skinned Geno and the ragdoll play the same motion, the body states W predicted; the times are medians per call on 4 CPU threads; the forces are inverse dynamics of the motion W predicts (a non-negative contact fit on Geno's MuJoCo model), as W predicts no forces.</i></p>
<p align="center"><sub>A render of PMM's networks, trained on LAFAN1-resolved (LAFAN1, © 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0, re-solved onto the Geno character), for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

| goal | configuration | result |
| --- | --- | --- |
| follow the paper's three benchmark routes in physics | PMM's ONNX export on MuJoCo 3.15.0 (CPU), G's noise seeds 0-2, one character per route and seed | no fall in 9 min; Deliv. 85.0 %, Cover. 96.8 %, Path 19.5 cm |
| the same with the learned world model in place of MuJoCo | as above | no fall in 9 min; Deliv. 85.1 %, Cover. 96.7 %, Path 19.3 cm |
| PMM's eight joystick scripts | physics and world model, seeds 0-2 | no fall in 48 runs |
| reproduce PMM's browser demo | its 10 s golden run of four characters | root within 2.4e-5 m of the browser's, falls identical |

No run fell. For the same released model, PMM's authors report Deliv. 85.9 %, Cover. 94.3 % and Path 19.2 cm with 64 characters per cell on MuJoCo Warp, starting from walking; the runs here use one character per cell starting from standing, so the two sets of numbers are kept separate.

```bash
pip install -e '.[pmm]'                      # onnxruntime (the tables: 1.32.0) and MuJoCo 3.15.0
bash benchmarks/pmm_locomotion/download.sh    # third_party/pmm at the pinned commit, SHA-256 checked
python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz        # or --mode wm, kinematic
python -m benchmarks.pmm_locomotion.interactive --mode physics                                 # the keyboard, in MuJoCo's viewer
python -m benchmarks.pmm_locomotion.evaluate --out pmm/evaluation.json                         # the table's numbers
MUJOCO_GL=egl python -m benchmarks.pmm_locomotion.render plain --rollout pmm/tour.npz --out tour.webp --fps 30
python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --out pmm/route_hud.npz
MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out pmm/route_hud.mp4 --jobs 4   # the video above
MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out docs/media/pmm/teaser_tile.webp --size 1032 776 --overlay keys,flow --corner tr --key_size 50 --no_mark --no_plan --window 6.6:12.6 --distance 3.4 --look_height 0.85 --smooth 0.25 --jobs 4   # the README teaser's tile
```

The commands, the metrics, every cell, the parity check and the speed: [`benchmarks/pmm_locomotion`](../../benchmarks/pmm_locomotion/README.md). Paper: PMM: Physicalizing the Motion Manifold through Supervised Tracking ([project page](https://physicalizing.github.io/), [arXiv:2612.26671](https://arxiv.org/abs/2612.26671)).
