# Algorithms

`--algo` selects the algorithm (`ndm_gym.algos.ALGOS`). Algorithms share the simulator, observations, networks, replay
buffer and schedule.

| `--algo` | policy update | world model | critic |
|---|---|---|---|
| [`supertrack`](algorithms/supertrack.md) | supervised L1 tracking losses through the world model over the imagined horizon | SuperTrack's acceleration model | none |
| [`supermimic`](algorithms/supermimic.md) | the imagined reward backpropagated through the world model (first-order gradients) | SuperMimic's increment model | beyond the horizon |
| [`blinkmimic`](blinkmimic.md) | SuperMimic with BlinkMimic's recipe: a preset of the options below | BlinkMimic's semi-implicit model (`--wm_structured`) | beyond the horizon |

Each algorithm can use either world model, an MLP or a Transformer-based network structure (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196); the suffix -RF):

| | MLP world model (default) | Transformer world model |
|---|---|---|
| **SuperTrack** | `--algo supertrack` | **SuperTrack-RF**: `--algo supertrack --wm_backbone rigidformer` |
| **SuperMimic** | `--algo supermimic` | **SuperMimic-RF**: `--algo supermimic --wm_backbone rigidformer` |
| parameters at the default size | 8.75 M (SuperTrack), 8.82 M (SuperMimic) | 0.88 M |
| parameters in the LAFAN1 results | 2.28 M (SuperTrack), 2.31 M (SuperMimic) | 0.54 M (SuperTrack), 0.67 M (SuperMimic) |

**How the methods relate.** All three backpropagate through the world model's imagined rollouts; the objectives differ:

- **SuperTrack:** supervised L1 tracking; no reward, no critic.
- **SuperMimic:** the imagined reward, with a critic beyond the horizon.
- **BlinkMimic** (`--algo blinkmimic`): SuperMimic's objective with InstantTrack's and its own training changes
  ([details](blinkmimic.md)).

See [how the methods relate](blinkmimic.md#2-how-the-methods-relate) for the objectives and semi-implicit world models.
[NablaMimic](algorithms/nablamimic.md), which trains through a differentiable simulator without a world model, is not an
`--algo`: its authors' code is run and timed on the LAFAN1 task. So is [NablaPO](algorithms/nablapo.md), the same authors'
first-order policy optimization library that replaces it.

We also [benchmark RWM on LAFAN1](tasks/lafan1.md#rwm-beside-supertrack-and-supermimic) with the authors' code.
RWM uses the model to generate training samples. The policy update takes no gradient through the model.
The public training command does not yet accept `--algo rwm`.

## The training loop

`ndm_gym/train.py` (`ndm-train`) uses SuperMimic's Algorithm A.1 for all algorithms:

1. Collect transitions with the current policy in `--num_envs` simulator environments.
2. Fit k-step replay windows (`--wm_window`, `--wm_batches` per iteration).
3. Update the policy on imagined rollouts from replay states (`--horizon` steps, `--pi_batch` rollouts).

The first `--wm_only_iters` iterations fit only the world model. `--max_hours` stops with a checkpoint; `--resume`
continues from a run's `last.pt`.

## Options

`ndm-train --help` lists all options; without the simulator, `python -m ndm_gym.wmbench.fit --help` lists
`add_train_args`. Definitions are in `ndm_gym/train.py` (`add_train_args`, `add_speed_args`) and
`ndm_gym/algos/blinkmimic.py` (`add_blinkmimic_args`). Each help text names the algorithms that use it.

Defaults preserve the original behavior, checked bit for bit by upstream equivalence and SuperTrack golden tests. Each
algorithm's own options are on its page: [SuperTrack](algorithms/supertrack.md#options),
[SuperMimic](algorithms/supermimic.md#options).

| | options |
|---|---|
| imagination, both | `--horizon`, `--imag_start_perturb`, `--imag_fail_starts`, `--bptt_clip_k`, `--bptt_decay`, `--pi_rollout_clip`, `--wm_bptt_fp32` |
| world model | `--wm_backbone`, `--wm_hidden`, `--wm_act`, `--wm_no_ln`, `--wm_lr`, `--wm_window`, `--wm_batches`, `--wm_batch`, `--wm_sample`, `--wm_fail_windows`, `--wm_input_noise`, `--wm_smooth_w`, `--rf_*` |
| optimization | `--lr`, `--pi_lr_mult`, `--lr_decay_iters`, `--lr_decay_hours`, `--pi_opt`, `--wm_opt`, `--pi_ema`, `--pi_updates` |
| resets | `--fail_reset`, `--bin_fix`, `--eprobe_*` (evaluation-guided resets; `--eprobe_restarts`: the worker started again after a native fault) |
| motions | `--motions`, `--motion_dir`, `--clips`, `--paired` |
| speed (same results up to rounding, except `--fused_adam`, `--elementwise_3x3` and `--critic_cudagraphs`; `ndm-train --help`) | `--fused_adam`, `--elementwise_3x3`, `--combo_kernels`, `--compile_eager`, `--wm_cudagraphs`, `--pi_cudagraphs`, `--critic_cudagraphs`, `--goal_table`, `--pi_encode_once`, `--fk_fused`, `--compile_norms`, `--rf_fused_train`, `--rf_fit_keep_ops`, `--rf_bptt_keep_blocks`, `--rf_bptt_keep_qkvg`, `--rf_bwd_fuse_norm`, `--rf_readout_fold_heads`; SuperTrack's `--st_wm_fused` and SuperMimic's `--critic_compile`, `--critic_fused` on their pages |
| systems (BlinkMimic) | `--no_sync`, `--update_graphs`, `--graph_early`, `--collect_graph`, `--reset_masked`, `--ckpt_light` (with `--last_every_min`) |
| machinery (XMimic; [details](algorithms/xmimic.md)) | `--layout`, `--eprobe_gpu`, `--njmax`, `--gc_freeze`, `--imag_hoist`, `--pi_deferred_grads`, `--wm_deferred_grads`, `--deferred_bf16`, `--muon_batched`, `--wm_presample` |

See [BlinkMimic's options](blinkmimic.md#3-blinkmimics-changes-as-options) for the preset and overrides. Selected task
configurations: [recommended settings](settings.md) and [how they were measured](leaderboard.md#how-the-numbers-were-made).

## The interface

Subclass `ndm_gym.algos.common.Algo`, which owns the world model, policy and optimizers, fits replay windows and samples
imagination starts. Define:

| | |
|---|---|
| `world_model_cls(a)` | the world model for the training arguments `a` (also a checkpoint's `args`) |
| `setpoint(a, f)` | the normalized joint setpoint sent to the simulator for policy output `a` at reference frame `f` |
| `wm_loss(S_hat, w)` | the world-model loss of predicted windows against replay windows |
| `policy_update(buffer)` | one policy (and critic) update from replay states |
| `state_dict()`, `load_state_dict(ck)` | its checkpoint state |

Register the subclass in `ALGOS` (`ndm_gym/algos/__init__.py`). HOI and muscle classes follow the same pattern
(`ndm_gym/algos/hoi_algos.py`, `ndm_gym/algos/muscle_algos.py`).
