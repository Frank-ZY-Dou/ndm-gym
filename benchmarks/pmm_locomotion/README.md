# PMM real-time locomotion

Contributed by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).

PMM's released interactive-locomotion model ([physicalizing/PMM](https://github.com/physicalizing/PMM), MIT) steered by a joystick on the CPU, from PMM's own code. Its motion generator G plans the next motion from the stick every 0.1 s, its tracking policy π executes the plan on the Geno ragdoll in MuJoCo, and its learned world model W can take MuJoCo's place. This folder loads PMM's offline loop from the submodule `third_party/pmm` and drives one character from a script, key presses or a route; it does not use the library.

| goal | configuration | result |
| --- | --- | --- |
| follow the paper's three benchmark routes in physics | PMM's ONNX export on MuJoCo 3.15.0 (CPU), G's noise seeds 0-2, one character per route and seed | no fall in 9 min; Deliv. 85.0 %, Cover. 96.8 %, Path 19.5 cm |
| the same with the learned world model in place of MuJoCo | as above | no fall in 9 min; Deliv. 85.1 %, Cover. 96.7 %, Path 19.3 cm |
| PMM's eight joystick scripts | physics and world model, seeds 0-2 | no fall in 48 runs (7.4 min per mode) |
| reproduce PMM's browser demo | its 10 s golden run of four characters, the model compiled from PMM's MJCF | root within 2.4e-5 m of the browser's, falls identical |

No run fell. For the same released model, PMM's authors report Deliv. 85.9 %, Cover. 94.3 % and Path 19.2 cm with 64 characters per cell on MuJoCo Warp, starting from walking; the runs here use one character per cell starting from standing, so the two sets of numbers are kept separate.

## Setup

```bash
pip install -e '.[pmm]'                      # onnxruntime (the tables: 1.32.0) and MuJoCo 3.15.0 (the CPU loop needs no GPU and no torch)
bash benchmarks/pmm_locomotion/download.sh    # third_party/pmm at the pinned commit, SHA-256 checked
```

PMM's repository holds the ONNX export of its web demo (`demo/loco/data/pmm/`: G, ours and the baseline; π; W; the standing start; 53 MB) and its offline loop (`inference/pmm_infer`: numpy, onnxruntime, MuJoCo). The submodule is marked `update = none`, so `git clone --recursive` leaves its ~90 MB out; the script checks it out at commit `ca151a7` and checks the 12 files the benchmark reads against the SHA-256 sums it holds. PMM's Hugging Face repository holds the PyTorch checkpoints of its GPU training and evaluation, which this loop does not read.

## Commands

```bash
# a joystick script (tour, walk, run, sprint, turns, stop, idle, sharp), scripted events, or a route
python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz
python -m benchmarks.pmm_locomotion.run --input events.json --mode wm --out pmm/events.npz
python -m benchmarks.pmm_locomotion.run --route third_party/pmm/eval/routes/bench_s2000.npz --mode physics --out pmm/bench.npz
python -m benchmarks.pmm_locomotion.run --script sharp --mode kinematic --model baseline --out pmm/baseline.npz

# steer it from the keyboard in MuJoCo's viewer (needs a display)
python -m benchmarks.pmm_locomotion.interactive --mode physics --plan --record pmm/keys.json

# the results below, and the parity with PMM's browser demo
python -m benchmarks.pmm_locomotion.evaluate --out pmm/evaluation.json
python -m benchmarks.pmm_locomotion.parity

# a render in this repository's look (MUJOCO_GL=osmesa without a GPU); --plan adds G's plan as a ghost
MUJOCO_GL=egl python -m benchmarks.pmm_locomotion.render plain --rollout pmm/tour.npz --out tour.webp --fps 30

# a 1080p video with a heads-up display: held keys drive the fully neural character (G, π and W, no simulator; --mode physics:
# π in MuJoCo); skinned Geno beside the ragdoll, the keys, the modules' rates and ms per call, and the ground forces on screen
# (needs the render extra, scipy and ffmpeg)
python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --out pmm/route_hud.npz
MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out pmm/route_hud.mp4 --jobs 4
# the README teaser's three tiles (start, cuts, stop): windows of this one run, the held keys, no mark, 692 x 388 px at twice the size
for t in start:0.2:6.2 cuts:6.2:12.2 stop:13.4:19.4; do
  MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out docs/media/pmm/teaser_${t%%:*}.webp --size 1384 776 --overlay keys --corner tr --key_size 50 --no_mark --no_plan --window ${t#*:} --distance 2.9 --look_height 0.66 --smooth 0.25 --quality 60 --jobs 4
done
python -m pytest -q tests/test_pmm_locomotion.py tests/test_pmm_hud.py
```

- `--mode`: `physics` (π executes G's plan in MuJoCo at 240 Hz), `wm` (π with W, no simulator) or `kinematic` (G alone). `--model`: `ours` (G trained in the loop with π and W) or `baseline` (G trained alone on motion capture, kinematic only).
- Events: a JSON list in PMM's format, e.g. `[{"t": 0, "stick": [0, 1], "gait": "walk"}, {"t": 3, "stick": [1, 0], "gait": "run"}, {"t": 8, "end": true}]`; stick x is right, y forward; gait walk, run or sprint; `facing` in degrees of yaw.
- Routes: `--anchor demo` (the default) conditions G on the route relative to its own pivot row at every block, as PMM's whole-system evaluation does; `--anchor world` relative to the character's actual position.
- The rollout has the keys of PMM's offline output at 60 Hz (qpos, G's plan, the 24 bodies' world poses, falls, the input), so PMM's viewer (`third_party/pmm/demo/viewer`) opens it too.
- Keys: arrows move (each held until another arrow), Home stops, Page Up and Page Down step the gait through walk, run and sprint. MuJoCo's viewer keeps its letters and digits for its own options. The presses become the scripts' events, so `--record` writes a script that `run.py --input` replays, and the tests drive the loop with synthetic presses.
- The HUD video's keys are a timeline of held keys (`keys_route.json`: `{"t": 0.6, "keys": ["s", "shift"]}`, ...) read as PMM's web demo reads its keyboard: W, A, S, D move relative to the camera (W away from it), Shift runs, Space sprints. `hud.py` turns each change into a script event, runs the rollout as `run.py` does, and runs it again with probes that time every call of G, π and W (once per 60 Hz control step); both runs' motion is checked identical. W predicts the next body state and no forces, so the ground forces are inverse dynamics of the motion it predicts, on the same MuJoCo model (kinematics only, never stepped): per frame, the momentum change minus gravity is fitted with non-negative forces at the collision points within 3 cm of the floor in a μ = 1 friction pyramid, with a small ridge that shares the load over both feet (`hud.contact_fit`; on the route, a mean total normal force of 1.005 body weights). `--mode physics` records the physics character instead: the probes time every `mj_step` and read MuJoCo's contact forces per foot (`mj_contactForce`). `render.py hud` binds the web demo's Geno mesh to the 24 bodies as a MuJoCo `<skin>` (`skin.py`; within 1 mm of the release's own skinning) on a visual-only copy of the bodies 1.4 m to the ragdoll's left, and checks every frame for overlay pixels on a body.

## Results

Every cell runs one character from PMM's standing start, with G's noise seed 0, 1 or 2, on one onnxruntime thread per process (8 processes; 66 cells in 3.1 min on an AMD Ryzen Threadripper PRO 7975WX). The tables used onnxruntime 1.32.0 and MuJoCo 3.15.0; a rerun gives the same numbers. The `pmm` extra pins MuJoCo but asks only for onnxruntime 1.20 or later, as 1.32.0 has no wheel for Intel Macs or macOS 13. With onnxruntime 1.23.2 (all else the same) no cell falls either and 17 of the 18 route cells agree within 6e-4 in the tables' units, but bench_s2001 in physics, seed 1, gives Deliv. 82.0 %, Cover. 99.7 %, Path 21.6 cm and Dist. 0.71 ℓ (physics row: Deliv. 84.9 %, the rest unchanged).

**Routes.** PMM's three benchmark routes (`eval/routes/bench_s2000-2002`, one minute each, recorded from its joystick controller), scored with PMM's own metrics (`eval/metrics/task.py`) up to the first fall. Fall: falls per minute. Deliv.: the commanded progress delivered. Cover.: the share of the commanded positions passed within one stature. Path: the path error over 0.33 s windows. Dist.: the mean distance to the commanded position, in statures ℓ (1.65 m). Latency: the lag that best aligns the character's velocity with the command. A row is the plain mean of its nine cells, as PMM's `eval/summarize.py` averages its cells.

| mode | Fall ↓ /min | Deliv. ↑ % | Cover. ↑ % | Path ↓ cm | Dist. ↓ ℓ | Latency s |
|---|---|---|---|---|---|---|
| physics (MuJoCo CPU) | 0.000 | 85.0 | 96.8 | 19.5 | 0.77 | 0.381 |
| world model | 0.000 | 85.1 | 96.7 | 19.3 | 0.79 | 0.378 |
| PMM's row: physics (MuJoCo Warp), 64 characters per cell from walking starts | 0.016 | 85.9 | 94.3 | 19.2 | 0.77 | 0.378 |

PMM's row is the one its README gives for this model (training seed 0): 64 characters per cell, starting from walking frames of its training library, PyTorch on MuJoCo Warp. The rows here run the ONNX export on MuJoCo's CPU solver with one character per cell from standing.

| route, seed | physics: Deliv. % | Cover. % | Path cm | Dist. ℓ | Latency s | world model: Deliv. % | Cover. % | Path cm | Dist. ℓ | Latency s |
|---|---|---|---|---|---|---|---|---|---|---|
| bench_s2000, 0 | 86.4 | 90.6 | 17.5 | 1.11 | 0.400 | 86.6 | 89.6 | 17.3 | 1.10 | 0.367 |
| bench_s2000, 1 | 87.4 | 90.9 | 17.2 | 0.94 | 0.367 | 87.7 | 90.7 | 16.9 | 1.01 | 0.367 |
| bench_s2000, 2 | 86.3 | 94.1 | 17.8 | 0.88 | 0.400 | 86.7 | 91.2 | 17.3 | 1.04 | 0.367 |
| bench_s2001, 0 | 82.3 | 99.5 | 21.3 | 0.72 | 0.400 | 82.3 | 99.3 | 21.3 | 0.80 | 0.400 |
| bench_s2001, 1 | 82.4 | 100.0 | 21.4 | 0.70 | 0.400 | 82.9 | 100.0 | 20.9 | 0.61 | 0.400 |
| bench_s2001, 2 | 82.5 | 96.7 | 21.1 | 0.76 | 0.400 | 82.8 | 99.5 | 20.8 | 0.70 | 0.400 |
| bench_s2002, 0 | 86.1 | 99.8 | 19.6 | 0.57 | 0.333 | 85.9 | 100.0 | 19.6 | 0.55 | 0.367 |
| bench_s2002, 1 | 85.9 | 100.0 | 19.6 | 0.60 | 0.367 | 85.8 | 100.0 | 19.7 | 0.67 | 0.367 |
| bench_s2002, 2 | 85.5 | 99.4 | 19.8 | 0.66 | 0.367 | 85.5 | 99.7 | 19.7 | 0.65 | 0.367 |

No character fell, so every cell is scored over its whole minute.

**Joystick scripts.** PMM's built-in scripts: tour (walk, turn, run, stop; 21 s), walk (15 s), run (15 s), sprint (16 s), turns (16 s), stop (repeated starts and stops; 15 s), idle (10 s) and sharp (abrupt turns, a backpedal and a diagonal at walk, run and sprint; 40 s). Falls over seeds 0-2:

| mode | tour | walk | run | sprint | turns | stop | idle | sharp | falls |
|---|---|---|---|---|---|---|---|---|---|
| physics | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| world model | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Parity with PMM's browser demo.** PMM's golden run (`inference/test/golden_web.npz`) is its web demo's own JavaScript (onnxruntime-web, MuJoCo WASM 3.17.0) on a 10 s scripted input with four characters: the baseline, ours kinematic, ours with W and ours in physics. `parity.py` runs it with PMM's own comparison and tolerances on the MuJoCo model compiled from PMM's MJCF (`assets/geno_scene.xml`, with the simulation options of its export; PMM's binary model, written by MuJoCo 3.17.0, does not load in 3.15.0). The largest root difference over the run is 7.2e-6 m for the kinematic characters (tolerance 1e-4 m) and 2.4e-5 m for the physics and world-model characters (tolerance 2e-2 m); both runs have no fall.

**Speed.** PMM's 40 s sharp script as one process with 4 onnxruntime threads, the rollout's recording included, on an AMD Ryzen Threadripper PRO 7975WX: 2.97x real time in physics, 2.73x with the world model, 3.57x kinematic, 3.90x for the baseline. G runs every 0.1 s; π and MuJoCo (4 substeps) or W every 60 Hz step.

## Files

| | |
|---|---|
| `pmm.py` | loads PMM's loop from `third_party/pmm`, compiles the MuJoCo model, the inputs (scripts, key presses, routes), the rollout and PMM's route metrics |
| `run.py`, `interactive.py` | a rollout to npz; the keyboard in MuJoCo's viewer |
| `evaluate.py`, `parity.py` | the results above |
| `render.py`, `download.sh` | the renders (`plain`: a rollout; `hud`: the HUD video and the teaser's tile); the checkout and its SHA-256 check |
| `../../tests/test_pmm_locomotion.py` | 2 s of the golden run, key presses against scripts, 4 s of physics without a fall, the route rows scored before a fall against PMM's `cell_rows` (CPU, seconds) |
| `hud.py`, `skin.py`, `keys_route.json` | the HUD video: held keys, the probed recording, Geno's MuJoCo skin, the key timeline (20 s: run, sprint, a 90° turn, a zigzag of cuts, a sprint reversal, two 135° turns, a stop) |
| `../../tests/test_pmm_hud.py` | the keys as the web demo reads them, the skin against the release's skinning, 2 s of the recording with W and in physics against the rollout (CPU, seconds) |

PMM's code, networks and MJCF are MIT (2026, the PMM authors) and stay in the submodule. Its networks were trained on [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved), LAFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0) re-solved onto the Geno character of [GenoViewPython](https://github.com/orangeduck/GenoViewPython); no motion data is redistributed here. Paper and project page: [physicalizing.github.io](https://physicalizing.github.io/).
