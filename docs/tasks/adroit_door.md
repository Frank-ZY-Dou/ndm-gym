# Adroit Door demonstration tracking

The hand tracks a DAPG demonstration with 28 actuators. Both policies add a bounded correction to the recorded
controls. The door and latch move through contact alone. Opening and tracking error are measured separately.
Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

| goal | configuration | result |
|---|---|---|
| most accurate, door and latch offset by up to 0.3 rad | `train_door_full --door-latch-offset 0.3` with `--method supertrack --residual-scale 0.2` and `--method supermimic` | 99.3 ± 0.8 % and 99.5 ± 0.9 % open, return 8.165 ± 0.054 and 7.927 ± 0.066 (seeds 0–2, A100 40GB) |
| time to the target, not engineered | same offset with `--method supertrack --lr 8e-4` and `--method supermimic` | 99 % open after 35.5 ± 13.6 and 13.1 ± 7.9 min, ending at 91.1 ± 6.4 % and 99.5 ± 0.9 % open (seeds 0–2, A100 40GB) |
| most accurate, demonstration start | `train_door_full --method supertrack` and `--method supermimic` | 256/256 open per seed for both, return 9.018 ± 0.013 and 8.934 ± 0.044 (seeds 0–2, A100 40GB) |

Replay alone opens every demonstration start and 65.2 % of the offset starts. A learned correction brings the latter to about 99 %.

[Every A100 seed](../../benchmarks/adroit_door/results_a100.md) · [Benchmark](../../benchmarks/adroit_door/README.md)

## Prepare the physical reference

Use an isolated legacy replay environment with `numpy`, `mujoco==3.1.6` and
`gymnasium-robotics==1.3.1`. Do not override the main package's dependencies to
run this exporter. Obtain the demonstration from
[DAPG at the pinned commit](https://github.com/aravindr93/hand_dapg/tree/9a1de23df6574e1b94e1da742e3326eb1f61c013).
Only deserialize a trusted pickle: a digest establishes identity, not safety.
Demonstrations, model assets and checkpoints remain outside the repository.

From the repository root, using the legacy environment's Python:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/replay_adroit_door.py \
  --trusted-demo /path/to/hand_dapg/dapg/demonstrations/door-v0_demos.pickle \
  --sha256 d6ec9a090261f901e5c9bf10082799e30c8d34c3f28aef4026e492a1aefc96c3 \
  --clip 23 --output /path/outside/repository/door23.npz \
  --model-output /path/outside/repository/door23-legacy.xml
```

The archive contains T actions and T+1 states: action i generates state i+1.
Actions use the original controller's clipped [-1, 1] mapping. The exporter
advances physics at every substep, rejects nonfinite states and external applied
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

Use the resulting `door.xml` and `reference.npz` for all training and evaluation.
When moving between hosts, pass `--mesh-dir` and `--texture-dir` pointing to the
same original assets on the new host. Preparation removes retired XML capacity
fields and a noncolliding mocap tracker visual while retaining its explicit
inertia. It preserves the controller, contact settings and 20 no-slip iterations,
then physically replays the controls. It does not adjust trajectory states to
improve matching.

The supported engine's arrays define the study targets. The 3.1.6 and 3.15.0
engines are not numerically equivalent: their door-angle RMSE on this replay is
0.002535 rad. The [preparation check](../../benchmarks/adroit_door/preparation_equivalence_v1.json)
reproduces the positions, velocities and actions bit for bit and the XML byte for byte on the same asset paths.
Archive hashes can differ because metadata includes timing and file paths.

## Train SuperTrack and SuperMimic

Install the repository as described in its README. The measured full-study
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

Repeat for seeds 1 and 2 and for `--method supermimic`, using independent output
directories. Each seed trains for 20,000 iterations in 2,048 worlds with four model updates per iteration.
After 300 model-only iterations the policy uses batches of 4,096, a horizon of 16 and five future goal frames.
Both train the policy through imagined rollouts of the learned model; SuperMimic also fits a lambda-return critic.
Both methods use native joint states, a finite clip, streaming
normalization, phase initialization, replay on the GPU, fused Adam and cosine learning-rate decay.

Collection uses native CPU physics with bounded persistent workers and a compiled
batch loop. The same contact solver and control mapping are retained. The
[collector measurements](../../benchmarks/adroit_door/collector_speed_v1.json)
compare this path with Python stepping on identical physical states and settings,
including a bit-exact serial oracle, contacts and resets. End-to-end seed time
includes learning and must be reported separately from collection speed.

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
nominal one stays closed). With D = 0.3 the demonstration's controls alone open 167 of 256 starts. The training settings
are options too (`--lr`, `--residual-scale`, `--action-noise`, `--wm-only-iters`; SuperTrack's `--correction-reg` and
`--correction-imag-noise`; SuperMimic's `--gamma`), recorded in the run and rebuilt by the evaluation:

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

Use an appropriate MuJoCo rendering backend. The renderer keeps the native
Adroit scene and adds the NDM Gym mark, configuration label and provenance
sidecar. The exclusive endpoint above omits the terminal state. Rendering assigns
saved states for display; it is not another physics evaluation. Without
`--rollouts`, the output is explicitly labelled as a reference, not a policy.

The [preview](../../benchmarks/adroit_door/full_results_v1.md#policy-preview) uses seed 0 and episode 0.
The method is selected by normalized error over all seeds and starts. The repository NOTICE credits DAPG and
Gymnasium-Robotics.

## Interfaces

`DoorReference.load` reads the non-pickle archive without importing a simulator.
`DoorTask` provides observation, goal, reward, termination and opening heads on
`(qpos, qvel)`. Its four Gaussian tracking terms separately score root translation,
hand angles, door and latch, with a normalized action-rate penalty. `setpoint`
maps normalized hand controls to physical native actuator units. `DoorPhysics`
is the single-world correctness adapter; it preserves the terminal state until
explicit reset and rejects applied assistance forces.

`DOOR_ALGOS` registers the native Door algorithms. See [reference replay](../../benchmarks/adroit_door/results.md)
and [training commands](../../benchmarks/adroit_door/README.md).
