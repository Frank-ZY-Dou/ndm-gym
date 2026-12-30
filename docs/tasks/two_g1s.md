# Two G1s, one two-person clip

Two G1s in one scene, with robot-robot contacts, track the two sides of an InterHuman boxing clip (CC BY-NC-SA 4.0, not
redistributed). One policy controls both.

**Each algorithm leads on the measure it optimizes: SuperTrack on the pose error, SuperMimic on the return.**

| goal | configuration | result |
|---|---|---|
| lowest pose error (root-relative) | `two-g1-supertrack` | 14.1 ± 0.2 mm |
| highest return | `two-g1-supermimic` | 0.9055 ± 0.0011 |
| fastest, one GPU | `two-g1-supertrack`, `two-g1-supermimic` | 3.48 ± 0.49 and 2.70 ± 0.27 min |
| fastest, three GPUs | `two-g1-supertrack-3gpu`, `two-g1-supermimic-3gpu` | 1.63 ± 0.15 and 1.48 ± 0.16 min, level |

- `--config` takes the name; add `--motion_dir`. MLP world models.
- **Accuracy:** 9,396 iterations, seeds 0-2 ([GPUs and budgets](#how-the-configurations-were-reached)).
- **Fastest:** the time to return 0.88 on A100 40GB SXM4 GPUs, seeds 0-3 on one GPU, 0-2 on three GPUs.

## Results

Root-relative MPJPE measures each body relative to its robot's root position. Global MPJPE is in the world frame ([all
measures](../leaderboard.md#what-the-errors-mean)). The world model is an MLP or a Transformer-based network structure
(i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196); the suffix -RF).

| | SuperTrack | SuperMimic |
|---|---:|---:|
| pair success, every evaluation | 5 / 5 | 5 / 5 |
| **MLP world model** | | |
| root-relative MPJPE, mm&nbsp;↓ | **14.1 ± 0.2** | 16.0 ± 0.7 |
| global MPJPE, mm&nbsp;↓ | 46.2 ± 7.5 | 45.3 ± 3.3 |
| normalized return&nbsp;↑ | 0.8925 ± 0.0011 | **0.9055 ± 0.0011** |
| **Transformer** | | |
| root-relative MPJPE, mm&nbsp;↓ | **14.7 ± 0.2** | 17.0 ± 0.7 |
| global MPJPE, mm&nbsp;↓ | 47.2 ± 5.2 | 45.8 ± 2.5 |
| normalized return&nbsp;↑ | 0.8938 ± 0.0016 | **0.9038 ± 0.0010** |

Seeds 0-2. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

The time to the target, and the error at that point (MLP world model):

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **one GPU, seeds 0-3** | | |
| minutes to return 0.88&nbsp;↓ | 3.48 ± 0.49 | **2.70 ± 0.27** |
| root-relative MPJPE there, mm&nbsp;↓ | **16.8 ± 0.9** | 20.5 ± 0.4 |
| global MPJPE there, mm&nbsp;↓ | **80.0 ± 9.5** | 96.3 ± 1.5 |
| **three GPUs, seeds 0-2** | | |
| minutes to return 0.88&nbsp;↓ | 1.63 ± 0.15 | 1.48 ± 0.16 |
| root-relative MPJPE there, mm&nbsp;↓ | **16.1 ± 0.3** | 20.6 ± 0.5 |
| global MPJPE there, mm&nbsp;↓ | 79.9 ± 6.4 | 76.4 ± 12.7 |

With the MLP, SuperTrack minus SuperMimic (Welch 95% intervals): return -0.0129 [-0.0154, -0.0105], global MPJPE +0.8
[-15.0, +16.7] mm, root-relative MPJPE -2.0 [-3.4, -0.5] mm. To return 0.88 on one GPU: +0.78 [0.05, 1.51] min, root-relative
MPJPE there -3.7 [-5.0, -2.4] mm; on three GPUs: +0.15 [-0.20, 0.51] min, -4.5 [-5.6, -3.5] mm.

## Clip

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/boxing/selections_1566.webp" alt="two G1s, InterHuman clip 1566" width="800"/></p>
<p align="center"><i>SuperTrack, MLP world model, on InterHuman clip 1566: seed 0's best checkpoint (iteration 7,000); blue ghosts: the references.<br>MPJPE in this recorded evaluation: 37.6 mm in the world frame, 14.2 mm root-relative.</i><br><sub>Render of InterHuman clip 1566 (CC BY-NC-SA 4.0), retargeted to the G1; shared under that license, not the MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## In short

**In short:** SuperTrack minimizes the pose errors directly and SuperMimic maximizes the return directly; each leads on
the measure it optimizes (root-relative MPJPE 14.1 against 16.0 mm, return 0.9055 against 0.8925), and the global MPJPE
is level (46.2 against 45.3 mm).

Both reach return 0.88 in about the same iterations, SuperTrack with the lower root-relative MPJPE there (16.8 against
20.5 mm on one GPU, 16.1 against 20.6 mm on three). On one GPU SuperMimic gets there sooner (2.70 against 3.48 min): its
policy update, the longest step, takes 38 against 51 ms.

On three GPUs the times are level (1.63 and 1.48 min): each device's work takes about 52 ms for both
([details](../../benchmarks/g1_boxing/results.md#time-to-return-088)).

## How the configurations were reached

- **Selection:** with the MLP, two rounds with equal run counts, from LAFAN1's tuning-round selections (SuperMimic's
  with action noise 0.3; its later 3 h configuration on LAFAN1, with 0.1, was not run on the clip).

    The small Transformer (SuperTrack-RF, SuperMimic-RF) in six further rounds of two runs per algorithm, from the first
    round's selections, SuperTrack-RF's with LAFAN1's SuperTrack-RF balance weight of 2 in place of the clip's 4; then
    three training seeds.

- **The Transformer pair's budget:** both train 0.5 h, in which SuperTrack-RF runs 4,373 iterations and SuperMimic-RF
  5,718: SuperMimic-RF's configuration has two world-model batches per iteration, SuperTrack-RF's five. Two batches were
  tried for SuperMimic-RF only, three for both ([each round's runs](../../benchmarks/g1_boxing/results.md#training-seeds-0-2)).
- **Table:** mean ± standard deviation over training seeds 0-2 of each run's best checkpoint, evaluated five times.

    The accuracy rows were measured with the policy batches of 4,096 and 2,048 and before the two configurations took
    the goal encoded once (`--goal_table --pi_encode_once`) and their fused and compiled kernels, which compute the same
    values up to float rounding.

    With the halved batches (2,048 and 1,024) the return at 9,396 iterations is within the seeds' spread: 0.8929 and
    0.9053.

- **Speed:** SuperTrack's world-model loss runs as fused kernels (`--st_wm_fused`); SuperMimic's critic and normalizers
  are compiled and its critic step fused (`--critic_compile --compile_norms --critic_fused`). The kernels compute the
  same values up to float rounding in a shorter iteration.

    Each policy batch is also halved: a shorter policy update, more iterations to 0.88 ([why each is
    faster](../../benchmarks/g1_boxing/results.md#time-to-return-088)).

- **GPUs and budgets:** with the MLP both train 9,396 iterations: SuperTrack's seed 0 on an A100 80GB (0.5 h), its seeds
  1 and 2 on an A100 40GB SXM4, SuperMimic's seeds 0-2 on an A100 40GB SXM4 (for 0.3 h, 6,264 iterations: return
  0.9042).

    The Transformer's seed 0 on an A100 80GB for 0.5 h, seeds 1 and 2 on an A100 40GB SXM4 to seed 0's iteration counts
    ([details](../../benchmarks/g1_boxing/results.md)).

## Commands

```bash
ndm-train --config two-g1-supertrack --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/pair_st
ndm-train --config two-g1-supermimic --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/pair_sm
# three GPUs: actor, world-model learner and policy learner one GPU each
CUDA_VISIBLE_DEVICES=0,1,2 ndm-train --config two-g1-supertrack-3gpu --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/pair_st_3gpu
CUDA_VISIBLE_DEVICES=0,1,2 ndm-train --config two-g1-supermimic-3gpu --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/pair_sm_3gpu
```

```bash
CLIP="--motions interhuman --paired --motion_dir data/interhuman/interhuman_1566.npz"   # tools/convert_interhuman.py, below
# $RECIPE and $SYSTEMS as on the Training speed page
ndm-train --algo supertrack --st_fail_w 5 --st_balance_w 4 --st_com $RECIPE --goal_table --pi_encode_once $SYSTEMS $CLIP --st_wm_fused \
          --iterations 9396 --ckpt_every 1000 --log_dir logs/box_st                                       # --config two-g1-supertrack
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.3 $RECIPE --pi_batch 1024 --pi_lr_mult 2 \
          --contact_reward 0.25 --ref_contact_fix --sm_residual --wm_structured --goal_table --pi_encode_once $SYSTEMS $CLIP \
          --critic_compile --compile_norms --critic_fused --iterations 9396 --ckpt_every 1000 --log_dir logs/box_sm   # --config two-g1-supermimic
# three GPUs: the same with --layout AWL (CUDA_VISIBLE_DEVICES of three GPUs), --config two-g1-supertrack-3gpu or two-g1-supermimic-3gpu
# SuperTrack-RF and SuperMimic-RF: the named configurations (their options: ndm_gym/configs.py)
ndm-train --config two-g1-supertrack-rf --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/box_st_rf
ndm-train --config two-g1-supermimic-rf --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/box_sm_rf
```

The data, the evaluation, a render and the scene's throughput:

```bash
# InterHuman's clip retargeted to two G1s (see the tool's docstring; HoloMotion's HoloRetarget and a licensed SMPL model)
python tools/convert_interhuman.py --pkl <InterHuman>/motions/1566.pkl --smpl_model <SMPL_NEUTRAL.pkl> \
    --robot_mjcf data/g1_description/g1_29dof.xml --out data/interhuman/interhuman_1566.npz

ndm-train --algo supertrack --st_fail_w 5 --st_balance_w 4 --motions interhuman --paired \
    --motion_dir data/interhuman/interhuman_1566.npz --max_hours 3 --log_dir logs/box_st
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.3 --motions interhuman --paired \
    --motion_dir data/interhuman/interhuman_1566.npz --max_hours 3 --log_dir logs/box_sm
ndm-eval --run_dir logs/box_st --ckpt <ckpt> --motions interhuman --paired --motion_dir data/interhuman/interhuman_1566.npz --record box.npz
MUJOCO_GL=egl python tools/render.py box.npz box.mp4 --pair --seconds 11

# throughput of the two-robot scene: physics, and a Transformer checkpoint's world model with its inference path
python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz --mode physics --num_envs 4096 --out speed.csv
python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz --mode ndm --wm_ckpt <ckpt> \
    --inference_copy amp --fused --rf_kernels whole --num_envs 4096 --out speed.csv
```

| configuration | GPUs | world model |
|---|---|---|
| `two-g1-supertrack`, `two-g1-supermimic` | 1 | MLP; the policy's goal encoded once per update (`--goal_table --pi_encode_once`); SuperTrack's world-model loss as fused kernels (`--st_wm_fused`), SuperMimic's critic and normalizers compiled and its critic step fused (`--critic_compile --compile_norms --critic_fused`); each policy batch halved (2,048 and 1,024) |
| `two-g1-supertrack-3gpu`, `two-g1-supermimic-3gpu` | 3 | the same, with `--layout AWL` |
| `two-g1-supertrack-rf`, `two-g1-supermimic-rf` | 1 | the small Transformer; 0.5 h each, 4,373 and 5,718 iterations (five and two world-model batches per iteration) |

The two-robot scene also takes the failure resets (`--fail_reset`, `--bin_fix`, over the pair bins), the probe sweeps
(`--eprobe_*`) and the layouts `AL` and `AWL`, each off by default ([BlinkMimic's options](../blinkmimic.md),
[the layouts](../algorithms/xmimic.md)).

## Speed of the simulation

The world models of the configurations above step the scene in place of the simulator:

| million robot-steps/s&nbsp;↑ | SuperTrack | SuperMimic |
|---|---:|---:|
| MLP | 22.95 | 22.12 |
| Transformer | 5.09 | 5.08 |
| **times faster than the simulator&nbsp;↑** | | |
| MLP | 74.5 | 71.8 |
| Transformer | 16.5 | 16.5 |

One A100 40GB SXM4, 4,096 pairs, not engineered. The simulator, Isaac Lab with MuJoCo Warp, makes 0.308 million robot-steps per second
([details and commands](../../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)).

RWM's world model, timed with its authors' code, random weights and the sizes of this task, steps the pairs 21.3 times
faster than the simulator, 11.7 times with the pose moved too
([details](../speed.md#rwm-on-two-g1s-hdmis-scenes-and-the-transfer-cube)).

## Setup

One policy controls two G1s tracking a retargeted two-person InterHuman clip in one scene, with robot-robot contacts.
SuperTrack and SuperMimic train it through imagined rollouts of the learned world model.

InterHuman (CC BY-NC-SA 4.0) is not redistributed: `tools/convert_interhuman.py` retargets a clip with HoloMotion's
HoloRetarget, in an environment of its own (its docstring has the command).

Records: [`results.md`](../../benchmarks/g1_boxing/results.md).
