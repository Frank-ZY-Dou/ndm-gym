# Wuji Hand 2 in-hand cube reorientation

Contributed by [Hangxing Zhang](https://github.com/SherlockZhang666) ([#24](https://github.com/Frank-ZY-Dou/ndm-gym/pull/24)).

| Goal | Configuration | Result |
|---|---|---|
| Rotate the cube to five successive targets without losing the grasp | HandSuperMimic, 32 imagined steps, training seeds 42–44, one RTX 6000D per run | 581/600 uninterrupted sequences in MuJoCo Warp |

All three policies reached at least 96 of 100 targets in each of the two official Wuji evaluation sequences.
These are contributed runs on an RTX 6000D, not repeated on an A100. SuperTrack has not been measured in this configuration.

## Task

A fixed right hand turns a cube to a target orientation. The controller runs at 50 Hz. Success requires
an orientation error below 0.2 radians for five consecutive steps. A new goal follows immediately
with the grasp, observation history and action filter intact. The simulator resets after a drop
of more than 15 cm or a 14-second timeout.

The [Wuji adapter](../../ndm_gym/algos/wuji_reorientation_algos.py) uses NDM Gym's existing
[HandSuperMimic](../../ndm_gym/algos/hand_algos.py) policy and value updates. A three-frame,
207-value observation drives 20 joints. The [task-specific world model](../../ndm_gym/worldmodels/wuji_reorientation.py)
learns palm-frame motion and 32 contact labels from eight-step windows. A separate network estimates
drop probability. The actor differentiates through 32 steps of imagined motion (0.64 s).

## Results

Training started from random weights in 1,024 parallel worlds with no expert transitions or offline
pretraining. The last checkpoint at iteration 8,000 includes 20,545,536 online transitions per seed,
including warmup and excluding evaluation. Both evaluations used seeds 43100 and 43200.

**NDM Gym, MuJoCo Warp**

| Training seed | Targets | Drops / timeouts | Five without a reset |
|---|---:|---:|---:|
| 42 | 1,000/1,000 | 0 / 0 | 200/200 |
| 43 | 993/1,000 | 6 / 1 | 193/200 |
| 44 | 988/1,000 | 11 / 1 | 188/200 |
| Total | 2,981/3,000 | 17 / 2 | 581/600 |

**Official Wuji evaluation, CPU MuJoCo**

| Training seed | Targets | Drops / timeouts |
|---|---:|---:|
| 42 | 200/200 | 0 / 0 |
| 43 | 197/200 | 3 / 0 |
| 44 | 192/200 | 6 / 2 |
| Total | 589/600 | 9 / 2 |

- **NDM Gym** scores the first five goals in each of 100 MuJoCo Warp worlds per evaluation seed.
  A later success after a reset counts toward the target score. Only worlds with five successes qualify
  for the uninterrupted sequence score.
- **Official Wuji** runs one continuous sequence of 100 goals per evaluation seed in CPU MuJoCo.
  The final checkpoint must reach at least 80 in each sequence. The goal samplers and physics differ
  across backends.

The [benchmark results](../../benchmarks/wuji_reorientation/README.md#three-training-seeds) give
the interaction count to two consecutive qualifying checks. The [checkpoint table](../../benchmarks/wuji_reorientation/hand_supermimic_results.csv)
marks the 14 intermediate scores collected retrospectively for seed 42.

The [repeat evaluation](../../benchmarks/wuji_reorientation/README.md#repeat-evaluation)
of the same weights reproduced all 600 official trial records. The Warp repeat completed
582/600 uninterrupted sequences. The tables and the clip show the original evaluation.

## Five goals in one grasp

![Synchronized side and overhead views of the Wuji right hand reaching five consecutive cube orientations. The insets compare the target with the current pose.](../media/wuji_reorientation/reorientation.webp)

HandSuperMimic, horizon 32, one RTX 6000D, iteration 8,000. Training seed 42 had the lowest mean
final orientation error across the 1,000 Warp targets (6.77° for seed 42, 7.62° for seed 43 and 8.46° for seed 44).
The clip shows world 0 of the first evaluation seed, 43100. The side view on the left shows
the fingers supporting the cube and the fixed wrist. The overhead view shows how the cube
turns in the palm. Both cameras and the orientation insets use the same recorded control step.
The angle turns green inside the tolerance. The counter advances only after the five-step hold.
Playback is real time with a 0.6 s pause on the final frame.

The hand, cube and textures come from [Wuji Technology](../../THIRD_PARTY_NOTICES.md#wuji-hand-2-cube-reorientation).

## Reproduce

[Export the pinned scene](../../benchmarks/wuji_reorientation/README.md#export-the-scene-once)
once with Wuji's locked environment. From the repository root, use Python 3.12 or later for NDM Gym.
Use a fresh output directory and one allocated CUDA GPU for each training run.

```bash
python -m pip install -e '.[hand,render]'
out=logs/wuji_reorientation/hand
refpy=data/wuji_reorientation/wuji-mjlab/.pixi/envs/default/bin/python
python -m ndm_gym.train_wuji_reorientation --seed 42 --out "$out/train"
python -m ndm_gym.evaluate_wuji_reorientation --backend ndm --run "$out/train" \
  --out "$out/ndm" --seeds 43100 43200 --num-envs 100 --trials 5
CUDA_VISIBLE_DEVICES="" "$refpy" -m ndm_gym.evaluate_wuji_reorientation \
  --backend official --run "$out/train" --out "$out/official"
MUJOCO_GL=egl python tools/render_wuji_reorientation.py \
  --rollout "$out/ndm/43100/world_0.npz" --out "$out/reorientation.webp"
```

Use `MUJOCO_GL=osmesa` for CPU rendering on systems with OSMesa. The side view uses the dark stage
from [hand-object tracking](../../tools/render_hand.py). The renderer saves both views in one
animated WebP and rejects a reset or an unfinished trial. The [benchmark guide](../../benchmarks/wuji_reorientation/README.md)
also covers a short training check, the learning curve and the world model API.
