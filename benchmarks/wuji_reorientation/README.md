# Wuji Hand 2 cube reorientation with HandSuperMimic

Contributed by [Hangxing Zhang](https://github.com/SherlockZhang666) ([#24](https://github.com/Frank-ZY-Dou/ndm-gym/pull/24)).

| Goal | Configuration | Result |
|---|---|---|
| Rotate a cube to successive orientations without losing the grasp | HandSuperMimic with a Wuji world model, 32 imagined steps, one RTX 6000D per run, training seeds 42, 43 and 44 | 2,981/3,000 targets in NDM Gym, 581/600 uninterrupted five-goal sequences and 589/600 targets in the official evaluator |

All three policies exceeded 80/100 in both official sequences at the fixed last checkpoint.
These are contributed runs on an RTX 6000D, not repeated on an A100. SuperTrack has not been measured in this configuration.
See [scores by training seed](#three-training-seeds) and the [five-goal replay](../../docs/tasks/wuji_reorientation.md#five-goals-in-one-grasp).

The [Wuji adapter](../../ndm_gym/algos/wuji_reorientation_algos.py) uses the existing
[HandSuperMimic policy and value updates](../../ndm_gym/algos/hand_algos.py#L205).
It supplies a goal orientation, replay states, critic features and one differentiable step of
the hand and cube. The actor sees the goal through its three observation frames.
Training starts from random weights and requires no motion clips, PPO transitions or pretrained models.

The [Wuji world model](../../ndm_gym/worldmodels/wuji_reorientation.py) is specific to this task.
It uses NDM Gym's MLP, running statistics and rotation operations. Its palm-frame representation,
contact supervision and training configuration draw on
[CumulusAlpha's Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic/tree/64284e1c6171bcc4c636adf3fb877184fb3229fe).
See [attribution](../../THIRD_PARTY_NOTICES.md#wuji-hand-2-cube-reorientation).

## Export the scene once

From the repository root, use Git, Pixi and `sha256sum` to prepare the official Wuji
environment. The hand model and meshes are part of the pinned Git checkout. Verify the
right-hand MJCF before exporting. This task does not need the release's PPO weights.

```bash
set -eu
repo=$PWD
src="$repo/data/wuji_reorientation/wuji-mjlab"
refpy="$src/.pixi/envs/default/bin/python"
scene="$repo/data/wuji_reorientation/scene"
out="$repo/logs/wuji_reorientation/hand"

git clone --depth 1 --branch v2026.9.27 https://github.com/wuji-technology/wuji-mjlab.git "$src"
test "$(git -C "$src" rev-parse HEAD)" = 26b99c6338641e8edc17caf87922e6e1767121fa
echo "4f2a7564dd525fcd59990e8798dc974bea06bb69dac2e5b72e2c849be02fcc50  $src/src/wuji_mjlab/assets/robots/wuji_hand2/mjcf/right_mjlab.xml" | sha256sum -c -
pixi install --locked --manifest-path "$src/pixi.toml"
CUDA_VISIBLE_DEVICES="" "$refpy" -m benchmarks.wuji_reorientation.reference.export_scene --out "$scene"
```

The [exporter](reference/export_scene.py) writes the scene XML, assets and `scene.json` to
a new directory. Reuse this directory for all training seeds. Keep the locked Wuji
interpreter for official evaluation with MuJoCo 3.11.0.

## Training

Use a separate NDM Gym environment with Python 3.12+ and one allocated CUDA GPU.
The [training command](../../ndm_gym/train_wuji_reorientation.py) verifies the scene
revision and the SHA-256 of every exported file. The `hand` extra supplies MuJoCo Warp
3.15.0 and Warp 1.17.0. Choose a fresh output directory for each run.

```bash
python -m pip install -e '.[hand]'
python -m ndm_gym.train_wuji_reorientation --scene "$scene" --out "$out/train"
```

For an end-to-end check with the same network sizes and a shorter schedule, run the following commands. This schedule checks weight updates and serialization only.

```bash
python -m ndm_gym.train_wuji_reorientation --scene "$scene" --out "$out/smoke" \
  --num-envs 64 --iterations 4 --wm-only-iters 2 --save-interval 2 --no-compile
CUDA_VISIBLE_DEVICES="" "$refpy" -m ndm_gym.evaluate_wuji_reorientation \
  --run "$out/smoke" --out "$out/smoke-eval" --seeds 43100 --trials 2
```

### What the learner optimizes

| Component | Implementation |
|---|---|
| [Collector](../../ndm_gym/sim/wuji_reorientation.py) | Two 10 ms physics steps per action. During the first 20 control steps, the hand uses home targets. The actor receives three frames (207 values) and emits 20 raw actions. The real controller adds Gaussian noise with standard deviation 0.1 before clipping and filtering. |
| [Replay](../../ndm_gym/buffer.py) | 1,000 vector steps. Windows include the physical terminal successor and mask subsequent resets. Up to a quarter of model windows end within 16 steps of a drop. |
| [World model](../../ndm_gym/worldmodels/wuji_reorientation.py) | Eight open-loop steps with normalized physical errors and 32 binary contact labels. The model reads 58 palm-frame state values, 20 applied targets and 115 context values. The separate drop classifier trains on real transitions. |
| [Policy and critic](../../ndm_gym/algos/wuji_reorientation_learner.py) | The policy differentiates through 32 imagined steps under fixed model and critic weights. Predicted survival discounts rewards and the final value. The privileged critic fits detached lambda returns with discount 0.99 and lambda 0.95. |
| [Task](../../ndm_gym/tasks/wuji_reorientation.py) | The differentiable reward combines alignment, a soft hold counter, grip, distance from the starting grasp, self-contact, hand pose, servo effort and action smoothness. |

The implementation uses nominal scene friction and gains with zero disturbances. It samples a random axis and a rotation angle between 90 and 180 degrees. During collection, five steps in tolerance trigger a new goal while preserving the grasp, filter and history. A drop or timeout resets the physical world. Each imagined rollout keeps its starting goal. Use the official evaluator below for the development target.

The default training seed is 42. To reproduce the other runs, pass `--seed 43` or `--seed 44` and use separate output directories. The default `--horizon 32` corresponds to 0.64 s of imagination at 50 Hz. Changing this option leaves the eight-step world model training window and the control rate fixed.

After 64 initial vector steps the collector alternates two and three steps per iteration across 1,024 environments. The first 500 iterations update dynamics and failure prediction only. The actor's input statistics update during that time. Each iteration fits ten model batches of 2,048 windows. Once policy training starts, each iteration adds one actor update and five epochs of four critic minibatches. Online counts include warmup and exclude evaluation. There are 1,345,536 transitions after 500 iterations and 20,545,536 after 8,000.

Runs contain `config.json`, `metrics.jsonl`, checkpoints every 500 iterations, a final checkpoint and `ndm_run.json` with the final SHA-256. The native format is `ndm-wuji-reorientation-v1`. Checkpoints include all four modules and optimizer states. They support evaluation and inspection. Exact training resume would also need replay and simulator state. The evaluator accepts native `hand-supermimic` checkpoints and the original experiment labels `hand-supermimic-h32` and `hand-supermimic-h3` when they agree with the saved horizon.

## Evaluate in NDM Gym

Use the training environment and a single CUDA GPU. The `ndm` backend loads the actor directly into
NDM Gym, checks the training scene hash, and creates a fresh MuJoCo Warp collector for each seed.
It uses the actor's deterministic output. No optimizer, action noise, ONNX export or external
trainer is involved. The default scene path matches the training command.

```bash
python -m ndm_gym.evaluate_wuji_reorientation --backend ndm --scene "$scene" \
  --run "$out/train" --out "$out/ndm" --seeds 43100 43200 --num-envs 100 --trials 5
```

This scores exactly five successive targets in each of 100 worlds for both seeds. A success changes
the target and retains the grasp. A drop or timeout resets the hand. The evaluator excludes any extra
targets completed while other worlds are still working on their first five. Report the 1,000 target
outcomes together with the number of worlds that finish all five without a reset.

`summary.json` separates the training budget (`sim_steps`) from evaluated steps (`scored_steps`) and
all simulator work including surplus steps (`simulated_steps`). Each seed has `result.json` with world,
target, outcome, duration and orientation errors. Its `world_0.npz` records the first world's post-step
joint and cube poses, applied controls, active goal in wxyz order, angle error in degrees and event
codes (0 ongoing, 1 success, 2 drop, 3 timeout). Terminal poses precede any physical reset.

Count uninterrupted sequences by grouping targets within each seed and world. A later success
after a reset counts toward the target rate, but that world cannot qualify as an uninterrupted run.

```bash
python - "$out/ndm" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
summary = json.loads((folder / "summary.json").read_text())
complete = 0
for seq in summary["sequences"]:
    rows = json.loads((folder / str(seq["seed"]) / "result.json").read_text())["trials"]
    failed = {r["world"] for r in rows if r["status"] != "success"}
    complete += summary["num_envs"] - len(failed)
print(f'{summary["success_rate"]:.1%} of targets')
print(complete, "of", summary["num_envs"] * len(summary["sequences"]), "uninterrupted sequences")
PY
```

The Warp score is a diagnostic of the training environment. Report the official MuJoCo score
separately. The samplers and simulation backends differ even with identical seed numbers.

## Official Wuji evaluation

Use the official continuous evaluator with seeds 43100 and 43200, 100 trials each. The development check requires at least 80 successes in **each** sequence at the final checkpoint. Record the first and second consecutive qualifying checkpoints as learning-curve diagnostics. Keep the full training run and report the final checkpoint regardless of the curve.

The evaluator confirms success after five consecutive steps below 0.2 radians. Although the hold helper accepts a delay of 20, [the native loop](https://github.com/wuji-technology/wuji-mjlab/blob/26b99c6338641e8edc17caf87922e6e1767121fa/src/wuji_mjlab/tasks/reorient/tooling/eval_core.py#L365-L505) exits the trial on the success event. It immediately samples another goal with the same grasp, action history and filter. Drops and 14-second timeouts reset the simulator. Later trials depend on earlier actions so equal seeds do not imply paired grasps.

Use the reference interpreter on CPU. The exporter validates the checkpoint checksum, joint order, task and control frequency and strictly loads the frozen actor into NDM Gym's HandPolicy. It converts the actor to TorchScript and ONNX for the official evaluator.

```bash
CUDA_VISIBLE_DEVICES="" "$refpy" -m ndm_gym.evaluate_wuji_reorientation --backend official --run "$out/train" --out "$out/final"
```

`summary.json` contains the training interaction count and per-seed successes, drops and timeouts. Each output also includes `policy.pt`, `native/policy.onnx`, `native/config.json` and all trials in `native/<seed>/result.json`. To reproduce the full curve, use the individual checkpoints.

```bash
for i in $(seq 500 500 8000); do
  model="$out/train/model_$i.pt"
  sha=$(sha256sum "$model" | cut -d ' ' -f1)
  CUDA_VISIBLE_DEVICES="" "$refpy" -m ndm_gym.evaluate_wuji_reorientation --checkpoint "$model" --sha256 "$sha" \
    --seeds 43100 43200 --trials 100 --out "$out/$i"
done
```

## Three training seeds

Each run used one RTX 6000D, 1,024 parallel worlds, zero expert transitions and no offline
pretraining. Only the training seed changed. We evaluated the last checkpoint at 8,000
iterations, after 20,545,536 online transitions including warmup and excluding evaluation.
The tables report evaluation counts. Training events in `metrics.jsonl` include exploration.

**NDM Gym, MuJoCo Warp**

| Training seed | Targets | Drops / timeouts | All five without a reset |
|---:|---:|---:|---:|
| 42 | 1,000/1,000 | 0 / 0 | 200/200 |
| 43 | 993/1,000 | 6 / 1 | 193/200 |
| 44 | 988/1,000 | 11 / 1 | 188/200 |
| Pooled | 2,981/3,000 | 17 / 2 | 581/600 |

**Official Wuji evaluation, CPU MuJoCo**

| Training seed | Targets | Drops / timeouts | Transitions to confirmation |
|---:|---:|---:|---:|
| 42 | 200/200 | 0 / 0 | 7,745,536 |
| 43 | 197/200 | 3 / 0 | 9,025,536 |
| 44 | 192/200 | 6 / 2 | 9,025,536 |
| Pooled | 589/600 | 9 / 2 | — |

Both evaluations used seeds 43100 and 43200. The primary criterion was at least
80/100 in each official sequence at the final checkpoint. For the secondary learning curve,
confirmation is the second consecutive check meeting that threshold on both sequences,
at 500-iteration intervals. Seed 42 first passed at iteration 2,500 and confirmed at 3,000.
Seeds 43 and 44 first passed at 3,000 and confirmed at 3,500.

For seed 42, only the official checks at iterations 4,000 and 8,000 were specified before training.
We scored its other 14 saved checkpoints retrospectively. The [scores and checkpoint SHA-256
digests](hand_supermimic_results.csv) flag those rows. Blank NDM Gym cells mean the checkpoint
was scored only with the official evaluator. The runs used the same HandSuperMimic updates and Wuji components with the original
`hand-supermimic-h32` checkpoint label. These results measure learning from scratch.

## Repeat evaluation

We evaluated the same final checkpoints again with the integrated entry points, the same scene,
one RTX 6000D for Warp, CPU MuJoCo for official evaluation and evaluation seeds 43100 and 43200.
The checkpoint SHA-256 values match the iteration 8,000 rows in the [table](hand_supermimic_results.csv).
Every official trial record matched the original evaluation, including all 589 successes.

| Training seed | Warp targets | Drops / timeouts | Five without a reset |
|---|---:|---:|---:|
| 42 | 997/1,000 | 3 / 0 | 197/200 |
| 43 | 998/1,000 | 2 / 0 | 198/200 |
| 44 | 987/1,000 | 12 / 1 | 187/200 |
| Total | 2,982/3,000 | 17 / 1 | 582/600 |

The official evaluation again reached 200/200, 197/200 and 192/200 targets, 589/600 in total.

The Warp runs reproduced the initial goal errors in all 600 worlds. In the six recorded worlds
the first 20 actions applied the same home targets, while the first post-step joint and cube
poses already differed by up to 6 × 10⁻⁸ per coordinate. Later goals depend on the grasp and the
step of each success. A fixed seed and deterministic actor do not guarantee identical Warp
trajectories. The leaderboard and clip use the original evaluation. The repeat uses the same
three policies and contributes no additional training seeds.

## Use a trained model in NDM Gym

Only the standard NDM Gym installation is needed for the following CPU example. A WM step consumes the **applied** 20 joint targets after filtering. Use `algo.setpoint(raw, previous, episode_step, home, lower, upper)` for nominal native controls. The policy consumes a separate 207-value observation. Its output is the raw action.

```python
from pathlib import Path
import json
from ndm_gym.algos.wuji_reorientation_algos import WujiHandSuperMimic as algo, load_checkpoint
from ndm_gym.tasks.wuji_reorientation_reference import check_file

run = Path("logs/wuji_reorientation/hand/train")
record = json.loads((run / "ndm_run.json").read_text())
path = run / record["checkpoint"]
check_file(path, record["sha256"])
state = load_checkpoint(path)
actor = algo.actor_from_checkpoint(state)
wm = algo.world_model_from_checkpoint(state)
```

For batched tensors, `next_x, logits = wm(x, u, context)` returns a 58-value palm-frame state and 32 contact logits. `wm.step(x, u, context)` returns only the state and supports differentiation through the controls. The state is ordered as 20 joint positions, 20 joint velocities, cube position, row-major rotation matrix, linear velocity and angular velocity. The 115 context values are 66 friction coefficients, 20 position gain ratios, 20 velocity gain ratios and nine disturbance values. The model predicts 52 physical increments including a three-component rotation vector. It reconstructs the next orientation on SO(3).
