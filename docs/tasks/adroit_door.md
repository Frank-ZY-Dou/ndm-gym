# Adroit Door tracking

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

The 28-actuator Adroit hand opens a door by tracking one demonstration: clip 23 of [DAPG](https://github.com/aravindr93/hand_dapg)'s door
task, replayed in MuJoCo, with the scene and hand of [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics). The door
and its latch are passive and move through contact alone. At each step, the policy adds a bounded correction to the demonstration's own
control.

Physics runs in MuJoCo on eight CPU cores, learning on the GPU. Two settings: the demonstration's start, and the door
and latch started up to 0.3 rad open (`--door-latch-offset 0.3`).

**With the door and latch started up to 0.3 rad open, a learned correction raises the share of starts that end with the door open from 65 %
to 99 %.**

| goal | configuration | result |
|---|---|---|
| most accurate, door and latch up to 0.3 rad open | `--method supertrack`, `--method supermimic`, level | 99.3 ± 0.8 and 99.5 ± 0.9 % open |
| time to the target, not engineered | the same two | 35.5 ± 13.6 and 13.1 ± 7.9 min |
| most accurate, the demonstration's start | `--method supertrack` | return 9.018 ± 0.013 |

`python -m ndm_gym.train_door_full`, seeds 0-2, A100 40GB. The options and what each row means appear below the results.

## Results

| | demonstration's controls | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **door and latch up to 0.3 rad open** | | | |
| door open at the end, %&nbsp;↑ | 65.2 | 99.3 ± 0.8 | 99.5 ± 0.9 |
| return&nbsp;↑ | 6.102 | **8.165 ± 0.054** | 7.927 ± 0.066 |
| hand error, rad&nbsp;↓ | | 0.0730 | 0.0783 |
| door error, rad&nbsp;↓ | | 0.1403 | 0.1320 |
| minutes to 99 % open, not engineered&nbsp;↓ | | 35.5 ± 13.6 | **13.1 ± 7.9** |
| **the demonstration's start** | | | |
| starts that open, of 256 a seed&nbsp;↑ | 256 | 256 | 256 |
| return&nbsp;↑ | 9.035 | **9.018 ± 0.013** | 8.934 ± 0.044 |

Seeds 0-2. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

- **Options, door and latch open:** `--door-latch-offset 0.3`, which starts the door and the latch each up to 0.3 rad open. SuperTrack also
  uses `--residual-scale 0.2`.
- **Options of the time row:** `--door-latch-offset 0.3`. SuperTrack also uses `--lr 8e-4`, which ends at 91.1 ± 6.4 % open. SuperMimic ends
  at 99.5 ± 0.9 %.

Opening: the door open at the end of the clip; 256 starts, one nominal and 255 with the hand perturbed (and, with the
offset, the door and latch raised by up to 0.3 rad each); 20,000 iterations.

With the door and latch started open the two opening rates are within their seeds' spread; SuperTrack's configuration
has the higher return and the lower hand error (0.0730 and 0.0783 rad for SuperTrack and SuperMimic). Door error is
lower for SuperMimic (SuperTrack 0.1403 rad, SuperMimic 0.1320 rad).

**In short:** from the demonstration's start its controls already open every start, and training leaves the tracking
a little below them (return 9.018 and 8.934, with 9.035 for replay); with the door and latch started open, a learned correction
raises opening from 65 % to 99 % (SuperTrack 99.3 %, return 8.165; SuperMimic 99.5 %, return 7.927; 99 % open after
35.5 min with SuperTrack's `--lr 8e-4` and 13.1 min with SuperMimic, not engineered).

## Clip

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/adroit_door/policy.webp" alt="A trained SuperTrack policy opens the Adroit door, tracking the demonstration" width="640"/></p>
<p align="center"><i>SuperTrack from the demonstration's start, seed 0, at the clip's speed.</i></p>
<p align="center"><sub>The demonstration from DAPG; the scene and hand from Gymnasium-Robotics 1.3.1 (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## The runs

- **Why a correction on the demonstration's control:** the policy starts from controls that already open the door, so
  learning only has to fix what perturbed starts break.

    With the door started open, SuperTrack's correction scaled by 0.2 instead of 0.1 opened 99.8 % of the starts in its
    screen instead of 87.3 %; the same change lowered SuperMimic's from 99.0 % to 82.2 % ([the
    screen](../../benchmarks/adroit_door/results_a100.md#the-settings-screen)).

- **Why the time is not engineered:** the contributed trainer collects with MuJoCo on the CPU (about 0.1 s an iteration)
  and learns in eager fp32 (0.24-0.33 s); the times are that implementation's.
- **Why the world model simulates faster:** one batched network step stands in for five physics steps with contacts; in
  bf16 it is mostly matrix products (64 % / 66 % of the step for SuperTrack's / SuperMimic's model), the rest compiled
  elementwise kernels.

    At 16,384 worlds on one A100 40GB SXM4, SuperTrack's acceleration model steps 27.62 M world-steps per second, 69.7x
    MuJoCo Warp's 0.396 M and 1,629x the contributed native collector on eight CPU cores (16,962); SuperMimic's
    increment model 27.14 M (64.3x against 0.422 M; 1,600x).

    The two are level: at 4,096 worlds SuperMimic's steps 21.55 M and SuperTrack's 20.85 M, and MuJoCo Warp was timed
    beside each on that model's own states. The bf16 copies stay within 2.5 % of fp32 in open-loop error (the door at 16
    steps: 0.0058 / 0.0055 rad) ([details](../../benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)).

    MuJoCo Warp runs without no-slip and without multi-contact or native CCD, which it refuses with this model's
    margins; the CPU collector and the world models' training data keep no-slip.

All seeds and the screen of each algorithm's settings: [results](../../benchmarks/adroit_door/results_a100.md). The contributed study on an
L40S: [full results](../../benchmarks/adroit_door/full_results_v1.md). The training budget and commands:
[benchmark](../../benchmarks/adroit_door/README.md). Preparation and evaluation follow.

## Prepare the physical reference

Use an isolated legacy replay environment with `numpy`, `mujoco==3.1.6` and `gymnasium-robotics==1.3.1`. Do not override
the main package's dependencies to run this exporter. Obtain the demonstration from [DAPG at the pinned
commit](https://github.com/aravindr93/hand_dapg/tree/9a1de23df6574e1b94e1da742e3326eb1f61c013). Only deserialize a
trusted pickle: a digest establishes identity, not safety.

Demonstrations, model assets and checkpoints remain outside the repository.

From the repository root, using the legacy environment's Python:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/replay_adroit_door.py \
  --trusted-demo /path/to/hand_dapg/dapg/demonstrations/door-v0_demos.pickle \
  --sha256 d6ec9a090261f901e5c9bf10082799e30c8d34c3f28aef4026e492a1aefc96c3 \
  --clip 23 --output /path/outside/repository/door23.npz \
  --model-output /path/outside/repository/door23-legacy.xml
```

The archive contains T actions and T+1 states: action i generates state i+1. Actions use the original controller's
clipped [-1, 1] mapping. The exporter advances physics at every substep, rejects nonfinite states and external applied
forces, and records native joint order, scene identity and contact diagnostics.

The XML includes the initialized scene and original actuator parameters.

Next, use the supported **MuJoCo 3.15.0** training environment to regenerate the
physical reference. Meshes and textures remain in the original Gymnasium
Robotics asset directories:

```sh
python tools/prepare_adroit_door.py \
  --legacy-model /path/outside/repository/door23-legacy.xml \
  --legacy-reference /path/outside/repository/door23.npz \
  --output /path/outside/repository/door23-supported
```

Use the resulting `door.xml` and `reference.npz` for all training and evaluation. When moving between hosts, pass
`--mesh-dir` and `--texture-dir` pointing to the same original assets on the new host. Preparation removes retired XML
capacity fields and a noncolliding mocap tracker visual while retaining its explicit inertia.

It preserves the controller, contact settings and 20 no-slip iterations, then physically replays the controls. It does
not adjust trajectory states to improve matching.

The supported engine's arrays define the study targets. The 3.1.6 and 3.15.0 engines are not numerically equivalent:
their door-angle RMSE on this replay is 0.002535 rad. The [preparation
check](../../benchmarks/adroit_door/preparation_equivalence_v1.json) reproduces the positions, velocities and actions
bit for bit and the XML byte for byte on the same asset paths.

Archive hashes can differ because metadata includes timing and file paths.

## Train SuperTrack and SuperMimic

Install the repository as described under [Installation](../installation.md). The measured full-study
runtime uses Python 3.12.3, PyTorch 2.11.0+cu126 and MuJoCo 3.15.0. Build the
optional native collection loop with a C++ compiler against that same MuJoCo
installation, keeping its output outside the checkout:

```sh
python tools/build_door_native.py --output /path/outside/repository/door_batch.so
python -m ndm_gym.train_door_full --method supertrack --seed 0 \
  --model /path/outside/repository/door23-supported/door.xml \
  --reference /path/outside/repository/door23-supported/reference.npz \
  --native-library /path/outside/repository/door_batch.so \
  --output /path/outside/repository/supertrack-seed0
```

Repeat for seeds 1 and 2 and for `--method supermimic`, using independent output directories. Each seed trains for
20,000 iterations in 2,048 worlds with four model updates per iteration. After 300 model-only iterations the policy uses
batches of 4,096, a horizon of 16 and five future goal frames.

Both train the policy through imagined rollouts of the learned model; SuperMimic also fits a lambda-return critic. Both
methods use native joint states, a finite clip, streaming normalization, phase initialization, replay on the GPU, fused
Adam and cosine learning-rate decay.

Collection uses native CPU physics with bounded persistent workers and a compiled batch loop. The same contact solver
and control mapping are retained. The [collector measurements](../../benchmarks/adroit_door/collector_speed_v1.json)
compare this path with Python stepping on identical physical states and settings, including a bit-exact serial oracle,
contacts and resets.

End-to-end seed time includes learning and must be reported separately from collection speed.

Checkpoints include model and optimizer states, normalizers, every world's full
physical state, replay and CPU/CUDA random states. `--resume` takes a trusted
checkpoint and a new output directory with matching source and configuration.

## Evaluate the final policy and control

```sh
python -m ndm_gym.eval_door_full \
  --checkpoint /path/outside/repository/supertrack-seed0/latest.pt \
  --model /path/outside/repository/door23-supported/door.xml \
  --reference /path/outside/repository/door23-supported/reference.npz \
  --native-library /path/outside/repository/door_batch.so \
  --output /path/outside/repository/supertrack-seed0-evaluation
```

Evaluation checks the optimizer counts at iteration 20,000. It reports full-clip root translation error in metres,
hand, door and latch errors in radians, tracking return and opening on the same 256 starts for every method and seed.

Run `tools/eval_door_control.py` with the same `--model`, `--reference` and
`--native-library`, plus a new `--output` directory, for the untrained
zero-residual control rounded to float32 exactly as deployed by the policy.
The [control comparison](../../benchmarks/adroit_door/control_precision_comparison_v1.json) also includes float64 replay.

## The door and latch started open

`--door-latch-offset D` starts every training episode after the first with the door and the latch raised by U(0, D) rad
each, and `eval_door_full` and `tools/eval_door_control.py` take the same option for their 255 perturbed starts (the
nominal one stays closed). With D = 0.3 the demonstration's controls alone open 167 of 256 starts.

The training settings are options too (`--lr`, `--residual-scale`, `--action-noise`, `--wm-only-iters`; SuperTrack's
`--correction-reg` and `--correction-imag-noise`; SuperMimic's `--gamma`), recorded in the run and rebuilt by the
evaluation:

```sh
python -m ndm_gym.train_door_full --method supertrack --residual-scale 0.2 --door-latch-offset 0.3 --seed 0 \
  --snapshot-every 500 --model ... --reference ... --native-library ... --output /path/outside/repository/st-offset-seed0
python -m ndm_gym.eval_door_full --checkpoint /path/outside/repository/st-offset-seed0/latest.pt --door-latch-offset 0.3 \
  --model ... --reference ... --native-library ... --output /path/outside/repository/st-offset-seed0-evaluation
```

Results on A100 40GB, both settings, every seed and the settings screen: [results](../../benchmarks/adroit_door/results_a100.md).

## Render saved physical trajectories

```sh
python tools/render_adroit_door.py \
  /path/outside/repository/door23-supported/reference.npz \
  /path/outside/repository/door23-supported/door.xml \
  /path/outside/repository/policy-preview.webp \
  --rollouts /path/outside/repository/supertrack-seed0-evaluation/physical-rollouts.npz \
  --episode 0 --start-frame 0 --end-frame 226 --stride 2 \
  --label "SuperTrack accurate / seed 0 / 20k"
```

Use an appropriate MuJoCo rendering backend. The renderer keeps the native Adroit scene and adds the NDM Gym mark,
configuration label and provenance sidecar. The exclusive endpoint above omits the terminal state. Rendering assigns
saved states for display; it is not another physics evaluation.

Without `--rollouts`, the output is explicitly labelled as a reference, not a policy.

The [preview](../../benchmarks/adroit_door/full_results_v1.md#policy-preview) uses seed 0 and episode 0.
The method is selected by normalized error over all seeds and starts. The repository NOTICE credits DAPG and
Gymnasium-Robotics.

## Interfaces

`DoorReference.load` reads the non-pickle archive without importing a simulator. `DoorTask` provides observation, goal,
reward, termination and opening heads on `(qpos, qvel)`. Its four Gaussian tracking terms separately score root
translation, hand angles, door and latch, with a normalized action-rate penalty.

`setpoint` maps normalized hand controls to physical native actuator units. `DoorPhysics` is the single-world
correctness adapter; it preserves the terminal state until explicit reset and rejects applied assistance forces.

`DOOR_ALGOS` registers the native Door algorithms. See [reference replay](../../benchmarks/adroit_door/results.md)
and [training commands](../../benchmarks/adroit_door/README.md).
