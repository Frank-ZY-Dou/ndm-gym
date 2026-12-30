# Human-object interaction

The G1 tracks HDMI's 13 human-object interaction tasks; the world model also predicts the contact forces. An episode
succeeds when it reaches the end of its clip without a termination.

**Success is level; SuperTrack has the lower keypoint error on all 13 tasks.**

| goal | configuration | result |
|---|---|---|
| most accurate | `hoi-supertrack` | keypoint error 26.8-87.0 mm |

`--config` takes the name, and `--task` takes the task. [Two tasks take more options](../../benchmarks/hdmi_hoi/results.md#configurations).
Seeds 6-8, H100 80GB.

## Results

| | SuperTrack | SuperMimic |
|---|---:|---:|
| keypoint error over the 13 tasks, mm&nbsp;↓ | 26.8 to 87.0 | 67.5 to 152.1 |
| success on the twelve tasks that can succeed&nbsp;↑ | 0.9984 | 0.9977 |
| traverse_door, episodes that reach the limit&nbsp;↑ | 0.9920 | 0.9795 |

Every task with its seeds and intervals: [results](../../benchmarks/hdmi_hoi/results.md).

**In short:** success is level, 0.9984 and 0.9977 on the twelve tasks that can succeed (SuperTrack / SuperMimic), every
interval containing zero. SuperTrack's configuration has the lower keypoint error on all 13 tasks (26.8-87.0 against
67.5-152.1 mm), and the difference's interval excludes zero on 9 of them.

SuperMimic's reaches the target success rate of 0.995 in fewer iterations on roll_ball-hand and
topple_wood_board_and_cross, SuperTrack's on eight of the other ten.

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/grid.webp" alt="One policy per task on twelve of HDMI's human-object interaction tasks" width="100%"/></p>
<p align="center"><i>One policy per task on twelve of HDMI's thirteen tasks, trained in the world model and run in the simulator (evaluation seed 1). Each episode runs to the end of its clip; 8 s of it are shown.</i></p>
<p align="center"><sub>Renders of policies tracking HDMI's reference motions, with the robot and object models of HDMI's release (its repository has no license), for non-commercial illustration only; not covered by this repository's MIT license (<a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">see NOTICE</a>).</sub></p>

<details markdown="1">
<summary>Each clip by itself</summary>

| | | |
|---|---|---|
| ![move_suitcase](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/move_suitcase.webp)<br>`move_suitcase` | ![carry_box_over_shoulder](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/carry_box_over_shoulder.webp)<br>`carry_box_over_shoulder` | ![carry_and_place_bread_box](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/carry_and_place_bread_box.webp)<br>`carry_and_place_bread_box` |
| ![move_foam](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/move_foam.webp)<br>`move_foam` | ![move_stool-climb](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/move_stool-climb.webp)<br>`move_stool-climb` | ![push_box](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/push_box.webp)<br>`push_box` |
| ![push_door-hand](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/push_door-hand.webp)<br>`push_door-hand` | ![open_door-feet](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/open_door-feet.webp)<br>`open_door-feet` | ![open_foldchair-sit](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/open_foldchair-sit.webp)<br>`open_foldchair-sit` |
| ![roll_ball-hand](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/roll_ball-hand.webp)<br>`roll_ball-hand` | ![topple_wood_board_and_cross](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/topple_wood_board_and_cross.webp)<br>`topple_wood_board_and_cross` | ![truman](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/hoi/policies/truman.webp)<br>`truman` |

</details>

## The runs

- **Runs:** both algorithms on every task with training seeds 6, 7 and 8, each run on one H100 80GB. A run trains at most
  9,000 iterations and stops at the first checkpoint whose success reaches 0.995 at evaluation seed 0; traverse_door trains
  all 9,000.
- **Evaluation:** each run's best checkpoint by those evaluations, evaluated again with seed 1 as HDMI evaluates a policy:
  2,048 environments, each episode from the clip's first frame, deterministic actions. The keypoint error is the 16 keypoints'
  mean world-frame position error over the episode.
- **traverse_door:** its clip (1,463 frames) outlasts its 1,000-step episodes, so it cannot succeed. It is read as the share
  of episodes that reach the limit: 0.9920 and 0.9795 (SuperTrack / SuperMimic), +0.0125 [-0.0114, +0.0364].
- **Configurations:** `hoi-supertrack` and `hoi-supermimic` (`--config`), each algorithm's own options, with additions
  on two tasks each: SuperTrack's on roll_ball-hand and traverse_door, SuperMimic's on traverse_door and
  topple_wood_board_and_cross ([every option, every seed](../../benchmarks/hdmi_hoi/results.md)).

    They ran on H100 80GB cards, SuperMimic's with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ([memory on A100
    40GB](../../benchmarks/hdmi_hoi/results.md#configurations)).

- **Selection:** in the last round of changes before these runs, one rule for both algorithms, SuperTrack had one
  candidate and SuperMimic six; none joined.

    The same rule added an exploration offset to SuperTrack's traverse_door configuration and not to SuperMimic's: in a
    quarter of the training environments the policy reads its robot displaced away from the object and steps towards it,
    so the world model's data also hold states off the reference.

    In an earlier round without it (seeds 3-5, A100 40GB SXM4), 0.8250 of SuperTrack's traverse_door episodes reached
    the limit, against SuperMimic's 0.9857 ([details](../../benchmarks/hdmi_hoi/results.md#selection)).

## Commands

The tasks (`--task`): `carry_and_place_bread_box`, `carry_box_over_shoulder`, `move_foam`, `move_stool-climb`,
`move_suitcase`, `open_door-feet`, `open_foldchair-sit`, `push_box`, `push_door-hand`, `roll_ball-hand`,
`topple_wood_board_and_cross`, `traverse_door`, `truman`.

The first policy update (iteration 500) compiles first, with no log row meanwhile: 2.4-7.9 min on the A100 runs; with one compile
thread, 13-17 min.

```bash
bash tools/download_hdmi.sh && python tools/convert_hdmi.py    # HDMI's clips and objects into data/hdmi/ (not redistributed)
MUJOCO_GL=egl python tools/render_hoi.py suitcase.mp4 --task move_suitcase    # a reference clip in HDMI's look; --states: a recorded rollout

# one task (13 in ndm_gym/tasks/hdmi_tasks.py) with each algorithm's configuration (two tasks each take more options:
# benchmarks/hdmi_hoi/results.md#configurations); HDMI's PPO teacher as the model-free baseline
python -m ndm_gym.train_hoi --config hoi-supertrack --task move_suitcase --log_dir logs/hoi_st
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m ndm_gym.train_hoi --config hoi-supermimic --task move_suitcase --log_dir logs/hoi_sm
python -m ndm_gym.train_ppo_hoi --task move_suitcase --max_hours 3 --log_dir logs/hoi_ppo
# every checkpoint as it is written (the reported runs stopped at the first checkpoint with success 0.995, at most 9,000 iterations); --ckpt for one
python -m ndm_gym.evaluate_hoi --run_dir logs/hoi_st --watch

# the NDM as a simulator: transitions, an offline fit with its open-loop errors, throughput against physics
python -m ndm_gym.wmbench.collect_hoi --task move_suitcase --seed 0 --out hoi_s0.pt
python -m ndm_gym.wmbench.collect_hoi --task move_suitcase --seed 1 --out hoi_s1.pt
python -m ndm_gym.wmbench.fit_hoi --task move_suitcase --kind accel --backbone rigidformer --train hoi_s0.pt --test held=hoi_s1.pt --out fit.csv
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode physics --num_envs 4096 --out speed.csv
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode ndm --backbone mlp --kind accel --compile reduce-overhead \
    --inference_copy bf16 --fused --num_envs 4096 --out speed.csv      # the MLP's bf16 copy
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode ndm --backbone rigidformer --kind accel --compile reduce-overhead \
    --inference_copy amp --rf_attention token --fused --rf_kernels blocks --num_envs 4096 --out speed.csv   # the Transformer (below), fused blocks
```

## The world model as the simulator

An NDM steps HDMI's scenes in place of the physics engine: the robot, the object and the contact forces, one 20 ms
control step at a time. It is an MLP or a Transformer-based network structure (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196)).

**The MLP's [bf16 copy](../world_models.md#inference-copies) is the fastest, the Transformer the most accurate over many steps.**

| times faster than the simulator&nbsp;↑ | SuperTrack | SuperMimic |
|---|---:|---:|
| **MLP** | | |
| move_suitcase | 29.5 | 30.0 |
| open_door-feet | 24.4 | 24.3 |
| truman | 29.1 | 29.6 |
| median of the three | 29.1 | 29.6 |
| **Transformer** | | |
| move_suitcase | 6.4 | 6.4 |
| open_door-feet | 5.0 | 5.0 |
| truman | 6.3 | 6.3 |
| median of the three | 6.3 | 6.3 |

One A100 40GB SXM4, 4,096 environments, not engineered. The simulator has the contact setting of training
([details and commands](../../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)).

RWM's world model, timed with its authors' code, random weights and the sizes of these tasks, steps the three scenes
16.6, 13.3 and 16.6 times faster than the simulator, 8.0, 7.6 and 7.8 times with the pose moved too
([details](../speed.md#rwm-on-two-g1s-hdmis-scenes-and-the-transfer-cube)).

SuperTrack's networks on one H100 80GB, the simulator with one contact point for a pair of convex shapes:

| million env-steps/s&nbsp;↑ | physics | MLP | Transformer |
|---|---:|---:|---:|
| move_suitcase | 0.35 | 16.28 | 2.30 |
| open_door-feet | 0.44 | 16.47 | 2.31 |
| truman | 0.36 | 16.21 | 2.30 |
| **times faster than physics&nbsp;↑** | | | |
| move_suitcase | | 45.9 | 6.5 |
| open_door-feet | | 37.1 | 5.2 |
| truman | | 45.3 | 6.4 |

4096 environments, not engineered ([details](../../benchmarks/ndm_speed/results.md#ndm-against-physics-on-three-tasks)).

| goal | configuration | result |
|---|---|---|
| throughput, not engineered | the MLP world model as a bf16 copy, accelerations (SuperTrack) or increments (SuperMimic) | 29.1x and 29.6x the simulator, the median of three tasks (4,096 environments, one A100 40GB) |
| most accurate | the Transformer, either parameterization (one fit each, level within fit noise) | open-loop errors lower than the MLP's on all 13 tasks: keypoints after 8 steps, the object after 32 (median ratios 0.90 and 0.76 with accelerations, 0.86 and 0.81 with increments) |

**In short:** the MLP's bf16 copy for throughput; the Transformer for open-loop accuracy, at 6.3x the simulator as one
Triton kernel (the median on the A100).

## Setup

HDMI's 13 tasks retain its observations, rewards, terminations and randomization (`ndm_gym/tasks/hdmi.py`,
`ndm_gym/tasks/hdmi_tasks.py`), scenes and G1 variant on Isaac Lab 3 and MuJoCo-Warp
(`ndm_gym/sim/rigid/hdmi_sim.py`). The world models also predict the contact forces. HDMI's PPO teacher is the
model-free baseline (`ndm_gym.train_ppo_hoi`).

The task as implemented, item by item: [design](../hoi_design.md), [HDMI task specification](../hdmi_task_spec.md). Simulation throughput:
[`results.md`](../../benchmarks/ndm_speed/results.md).
