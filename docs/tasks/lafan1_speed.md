# LAFAN1: training speed

Minutes to return 0.82 on LAFAN1: each algorithm's fastest configuration, MLP world model, BlinkMimic's recipe and
systems options, one run at a time on A100 40GB SXM4 GPUs, seeds 0-2 on one GPU and 3-5 on four
([per seed and phase](../../benchmarks/g1_lafan1_tracking/results.md#training-speed)).

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **one GPU** (`lafan1-*-fast`) | | |
| minutes to return 0.82&nbsp;↓ | 4.13 ± 0.18 | **3.52 ± 0.30** |
| root-relative MPJPE there, mm&nbsp;↓ | **22.4 ± 0.7** | 27.0 ± 1.0 |
| **four GPUs** (`lafan1-*-fast-4gpu`) | | |
| minutes to return 0.82&nbsp;↓ | 1.47 ± 0.05 | 1.42 ± 0.09 |
| root-relative MPJPE there, mm&nbsp;↓ | **21.9 ± 0.5** | 26.9 ± 0.4 |

Three seeds. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

- **Error at that point:** SuperTrack's root-relative MPJPE is lower on one and on four GPUs (22.4 against 27.0 mm, 21.9 against
  26.9 mm).
- **Time:** on one GPU, SuperMimic reaches return 0.82 sooner on average (the difference is 0.61 [-0.01, 1.24] min, Welch 95 %).
  On four GPUs, the times are level within the seeds' spread.

- **Clock:** from iteration 50, after compilation and graph capture, to the first checkpoint whose four evaluations on
  all 40 clips average 0.82.
- **Evaluation:** every checkpoint, one per 100 iterations, after training.
- **Another training simulator:** Steel in MuJoCo Warp's place, [beside Steel](lafan1_steel.md).

## One GPU and four GPUs

- **One GPU:** an iteration runs collection, the world-model updates and the policy update one after another, so it
  takes their sum: 124.4 ms (SuperTrack) and 116.3 ms (SuperMimic).
- **Adopting an option that keeps the computation:** every run with it is faster per iteration than every run without,
  by more than the two arms' standard deviations together, over iterations 200-1000 and over 1000-1500.
- **Options on one GPU:** both configurations run with the lean options (`$LEAN` below). SuperTrack's took them by that
  rule in the one-GPU block of the table, which timed it with and without them beside SuperMimic's: 2.9 and 18.0 ms
  faster, against 0.2 and 6.2 ms; its time to 0.82 was level (4.13 ± 0.18 against 3.96 ± 0.03 min).

    In an earlier session (seeds 0-2) its iteration took 124.5 instead of 127.4 ms with them and its time to 0.82 was
    4.04 ± 0.30 against 4.30 ± 0.01 min; SuperMimic's time went from 4.22 ± 0.42 to 3.43 ± 0.18 min, that arm also
    adding the goals encoded once ([both blocks](../../benchmarks/g1_lafan1_tracking/results.md#training-speed)).

- **Four GPUs:** the three run at once on separate GPUs, each on the others' results of the previous iteration, so an
  iteration takes about as long as the slowest, the policy update: 51.0 and 51.6 ms. The forward kinematics run as two
  fused kernels there (`--fk_fused`), which meets the rule for both algorithms (0.4-0.9 ms off every iteration).

    On one GPU it meets it over iterations 200-1000 and not over 1000-1500, where the probe sweeps spread the seeds'
    times, so the one-GPU configurations do without it.

## Commands

```bash
RECIPE="--pi_ema 0.995 --lr 4e-4 --wm_batches 5 --wm_mirror 0.5 --pi_opt muon --wm_opt muon --wm_only_iters 0 --pi_batch 2048 \
        --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400 --wm_hidden 1024 1024 1024"   # BlinkMimic's recipe
RESETS="--fail_reset 0.3 --bin_fix --eprobe_share 0.15 --eprobe_graph --eprobe_async 20 --eprobe_start 1000 --eprobe_every 125 \
        --eprobe_decay 0.7"   # its failure-focused and evaluation-guided resets
SYSTEMS="--fused_adam --elementwise_3x3 --combo_kernels --compile_eager --no_sync --update_graphs --graph_early --collect_graph \
         --reset_masked --ckpt_light"   # --fused_adam and --elementwise_3x3 change results, --combo_kernels and --compile_eager by rounding
LEAN="--eprobe_lean --imag_hoist --wm_presample --muon_batched --gc_freeze"   # leaner probe sweeps and the learner's options
TIMED="--iterations 6000 --ckpt_every 100"   # a checkpoint every 100 iterations
ndm-train --algo supertrack --st_fail_w 1 --st_balance_w 2 $RECIPE --st_quad_w 0.5 --wm_lr 2e-3 --goal_table --pi_encode_once \
          $RESETS $SYSTEMS $TIMED $LEAN --log_dir logs/st_fast                # --config lafan1-supertrack-fast
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.15 $RECIPE --pi_ema 0.99 \
          --pi_batch 1024 --pi_lr_mult 2 --pi_updates 1 --wm_lr 1.5e-3 --goal_table --contact_reward 0.15 --ref_contact_fix \
          --sm_residual --wm_structured $RESETS $SYSTEMS $TIMED --pi_encode_once $LEAN --log_dir logs/sm_fast   # --config lafan1-supermimic-fast
ndm-eval --run_dir logs/st_fast --group 18 --repeats 4 --graph   # after training, every checkpoint; the same for logs/sm_fast
# four GPUs, layout AWL and the fused kinematics (four GPUs visible): --config lafan1-supertrack-fast-4gpu, --config lafan1-supermimic-fast-4gpu
```

## Across GPUs

**Across GPUs.** The iteration's steps (collection, world-model updates, policy update, probe sweeps) run side by side on
several GPUs (`--layout AL | AWL`, `--eprobe_gpu`; [XMimic](../algorithms/xmimic.md)'s layouts): 87 ms per iteration
instead of 161. With BlinkMimic's recipe, seeds 0-2, A100 40GB SXM4
([results](../../benchmarks/g1_lafan1_tracking/results.md#multi-gpu-layouts-and-the-learners-restructuring-timed)):

| GPUs | minutes to return 0.82 |
|---|---|
| one | 4.48 ± 0.37 |
| two | 2.89 ± 0.38 |
| three | 2.41-2.69 |
| four | 2.30-2.57; 2.30 ± 0.22 with a probe sweep every 250 iterations |

The layouts take 1.3-2.3 times the GPU-minutes. On one GPU, what carries over from XMimic's restructured learner is the
goal encoder run once per policy update, 6.6 % off an iteration.

### XMimic's own code

XMimic's own code (JAX, unmodified, its evaluator; minutes from iteration 50) on the same GPUs, not ranked with this
library's times ([why it is fast](../algorithms/xmimic.md)):

- return 0.82 after 1.81 ± 0.13 min on four GPUs and 3.53 ± 0.15 min on one;
- its own target (no failed clip, three checkpoints in a row) after 2.44 ± 0.25 min on four, and 4.62 and 4.01 min on one
  (seeds 0 and 2; seed 1 not within its 6.2 min budget).

## Training through an exact simulator

**Training through an exact simulator.** [NablaMimic](https://github.com/sailab-ai/NablaMimic) (∇Mimic) backpropagates
through a differentiable simulator, without a world model. Its authors' code, run unmodified and scored by its own
evaluation (seeds 0-2; minutes from update 50), first reaches return 0.82 after:

- 14.48 ± 4.31 min with its published configuration, on an A100 80GB SXM4;
- 18.48 ± 1.72 min with a reduced-memory configuration, on an A100 40GB SXM4, which the published one does not fit.

Its authors report 8 min on an RTX PRO 6000. On the A100 40GB SXM4 it needs about as many updates as this library's
recipe (`--algo blinkmimic`; 1,500-1,750 against 1,400-1,600), but an update through the exact simulator takes 0.72 s,
one through the world model 0.16 s ([why](../algorithms/nablamimic.md#4-its-evaluation-beside-this-librarys)).

These numbers stand beside the table and are not ranked with it: the evaluators, their simulators and the checkpoint
intervals differ ([details](../../benchmarks/g1_lafan1_tracking/results.md#nablamimics-own-code-timed), [running
it](../algorithms/nablamimic.md)).

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO), the same authors' library that replaces NablaMimic, runs the same
way: its authors' code unmodified, its default LAFAN1 recipe, its own evaluation.

On an A100 80GB SXM4 (seeds 0-2; the first checkpoint at the return or above, one every 250 updates) it reaches return
0.82 after 4.56 ± 1.05 min from update 50 (500-750 updates at 0.433 s), 0.866 after 8.04 ± 1.06 min on its clock
(1,000-1,250 updates), and returns 0.921 ± 0.004 after the hour, no clip ending in a fall.

Read as its authors read theirs (interpolated between evaluations, on its clock), 0.866 comes after 7.37 ± 0.14 min
here; they report 4.4 min (three seeds) on an RTX PRO 6000 at about 0.25 s per update.

Its speed options, each alone with the same seeds and hour, reach no return level sooner than the default beyond the
seeds' spread; `learner.window.remat=true` takes 9.2 instead of 20.5 GB, its times within the seeds' spread. These
numbers stand beside the table in the same way
([details](../../benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed), [running it](../algorithms/nablapo.md)).

## What changed the time

Single changes, one run each (seed 0), each against the configuration it was tried on: compare times within a row
only. ✅ shorter · ❌ longer · ➖ level. The RTX 3090 rows are development runs.

| | | change | GPU | minutes to return 0.82 |
|---|---|---|---|---|
| ✅ | SuperTrack | lower failure-penalty weight, 5 → 3 → 2 → 1 | RTX 3090 | -7% (5 → 3), 9.71 → 8.53 (3 → 2), 8.54 → 7.94 (2 → 1, with the quadratic term; 8.53 → 9.05 without it) |
| ➖ | SuperTrack | quadratic error term (`--st_quad_w 0.5`) | RTX 3090 | 8.53 → 8.54 |
| ✅ | SuperTrack | policy batch 4096 instead of 2048, in the first round (2048 again later, below) | A100 40GB | 10.44 → 8.14, to return 0.83 (the base an earlier development run) |
| ✅ | SuperTrack | balance weight 2 instead of 4 | A100 40GB SXM4 | 6.88 → 6.07 |
| ✅ | SuperTrack | world-model learning rate 1.6e-3 instead of the policy's 4e-4 | RTX 3090 | 7.94 → 7.43 |
| ✅ | SuperTrack | policy batch 2048 instead of 4096 | RTX 3090 | 7.94 → 7.59 |
| ❌ | SuperTrack | 2 or 3 policy updates per iteration | RTX 3090 | 9.71 → 11.95 and 14.14 |
| ❌ | SuperTrack | 3 world-model batches instead of 5; evaluation-guided reset sweeps every 250 iterations instead of 125 | RTX 3090 | 7.94 → 9.19; 7.94 → 8.88 |
| ❌ | SuperTrack | policy average 0.99 instead of 0.995 | A100 40GB SXM4 | 6.07 → 6.48 |
| ❌ | SuperTrack | imagination kicks of 0.15, its configuration having none | RTX 3090 | 8.53 → 10.87 |
| ✅ | SuperTrack | world-model learning rate 2.4e-3 instead of 1.6e-3 | A100 40GB PCIe | 4.97 → 4.24 |
| ✅ | SuperTrack | `--goal_table --pi_encode_once` with policy batch 2048 | A100 40GB PCIe | 4.24 → 4.05 |
| ✅ | SuperTrack | world-model learning rate 2e-3 instead of 2.4e-3 | A100 40GB PCIe | 4.05 → 3.69 |
| ❌ | SuperTrack | world-model learning rate 3e-3; policy learning rate 5e-4 | A100 40GB PCIe | 4.24 → 4.94; 4.24 → 5.05 |
| ❌ | SuperTrack | world-model learning rate 2.5e-3; 1.5e-3; policy batch 1024 | A100 40GB PCIe | 4.05 → 4.80; 3.69 → above 4.61 (both) |
| ✅ | SuperMimic | policy learning-rate multiplier 2 instead of 4 | A100 40GB SXM4 | 5.14 → 4.72 |
| ✅ | SuperMimic | imagination kicks of 0.15 instead of 0.3 | A100 40GB SXM4 | 4.72 → 4.31 |
| ❌ | SuperMimic | imagination kicks of 0.5 instead of 0.3; of 0.1 or 0.2 instead of 0.15 | A100 40GB SXM4; RTX 3090; A100 80GB | 4.72 → 5.14; 5.81 → 6.36; 4.18 → 4.93 |
| ➖ | SuperMimic | simulator action noise 0.5 instead of 0.3 | A100 40GB SXM4 | 4.72 → 4.74 |
| ❌ | SuperMimic | simulator action noise 0.2, 0.25 or 0.35 instead of 0.3 | A100 40GB SXM4; RTX 3090; RTX 3090 | 4.72 → 5.18; 5.81 → 6.32; 5.22 → 5.76 |
| ✅ | SuperMimic | policy average 0.99 instead of 0.995 | RTX 3090 | 7.13 → 6.18 |
| ✅ | SuperMimic | in the same round, not kept (the policy average was shorter): imagination kicks of 0.05 instead of 0.15; reward kernels ×0.6 instead of ×0.7 | RTX 3090 | 7.13 → 6.68; 7.13 → 6.64 |
| ❌ | SuperMimic | policy average 0.98 instead of 0.99; reward kernels ×0.6 instead of ×0.7 on the later configuration | RTX 3090 | 6.18 → 6.69; 5.22 → 6.35 |
| ➖ | SuperMimic | reward kernels ×0.8 instead of ×0.7 | A100 80GB | 4.18 → 4.18 |
| ✅ | SuperMimic | 2 policy updates of half the batch | RTX 3090 | 6.18 → 5.81 |
| ❌ | SuperMimic | 2 or 3 policy updates of the full batch | RTX 3090 | 6.18 → 8.21 and 9.28 |
| ✅ | SuperMimic | foot-contact reward 0.15 instead of 0.25 | RTX 3090 | 5.81 → 5.22 |
| ✅ | SuperMimic | world-model learning rate 1.6e-3 instead of 4e-4 | A100 80GB | 4.18 → 3.73 |
| ✅ | SuperMimic | `--goal_table` | A100 40GB PCIe | 4.34 → 3.80 |
| ✅ | SuperMimic | 1 policy update instead of 2 (half the policy samples) | A100 40GB PCIe | 3.80 → 3.69 |
| ➖ | SuperMimic | world-model learning rate 1.5e-3, policy learning rate 5e-4; world-model learning rate 2.5e-3 with 2 policy updates | A100 40GB PCIe | 3.69 → 3.62, 3.63; 3.80 → 3.81 |
| ❌ | SuperMimic | no world-model mirroring | A100 40GB PCIe | 3.69 → 4.25 |
| ❌ | SuperMimic | policy learning-rate multiplier 3; policy learning rate 5e-4; world-model learning rate 1e-3; policy batch 512 | A100 40GB PCIe | 3.62 → 4.03; 4.39; 4.51; above 4.69 |

Of the options both algorithms take, the rounds varied the simulator's action noise for SuperMimic only (four values;
SuperTrack's runs all kept 0.1), imagination kicks in five values for SuperMimic and one for SuperTrack, and the policy
average in two values and one.
