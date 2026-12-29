# BlinkMimic

`--algo blinkmimic` applies BlinkMimic's released recipe (`PRESET[main]`): training changes (Muon, the policy average, the learning-rate
ramp, failure-focused and evaluation-guided resets) and the systems options below. Each is also an option of its own. On the same A100 40GB:

- BlinkMimic's own code reaches return 0.834 at iteration 1,500 (seed 0, its evaluator), at 175 ms per iteration
  between its evaluation-guided reset sweeps.
- `--algo blinkmimic` first reached 0.82 at iterations 1,500 / 1,500 / 1,400 and 0.83 at 1,600 / 1,600 / 1,700
  (seeds 0 / 1 / 2) in a first check, and 0.82 at 1,400 / 1,500 / 1,600 in the timed runs
  ([results](../benchmarks/g1_lafan1_tracking/results.md#multi-gpu-layouts-and-the-learners-restructuring-timed)), at 161 ms per
  iteration.

The systems options (`--no_sync --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light`) cut the
host's work per iteration: no host-device synchronization in the update loop, the updates and the collection step
replayed as CUDA graphs, light periodic checkpoints written by a background thread. They change the wall-clock and the
random stream:

- On a CPU in eager mode, with fused Adam on both sides, their updates equal the default ones bit for bit on the same
  random numbers (`tests/test_systems.py`, `test_muscle_systems.py`).
- On a GPU, the collection graphs play the same episodes within the simulator's run-to-run differences (also
  `test_paired_systems.py`).

Time per iteration on one A100 40GB, before and with them, MLP world models (LAFAN1 and the two G1s: LAFAN1's
selections; muscles: the starting configurations, before the character's tuning):

| training loop | before (ms) | systems options (ms) |
|---|---|---|
| LAFAN1, SuperTrack | 304 | 272 |
| LAFAN1, SuperMimic | 327 | 296 |
| muscles, SuperTrack | 457 | 344 |
| muscles, SuperMimic | 621 | 395 |
| two G1s, SuperTrack | 418 | 306 |

Before: LAFAN1 and the two G1s already used CUDA graphs for updates (`--wm_cudagraphs --pi_cudagraphs`, SuperMimic also
`--critic_cudagraphs`); muscle training had no such options.

## 1. What it is

[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (F. Chen, 2026; MIT) trains SuperMimic's objective with the
training changes of [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao, 2026; MIT) and its
own. Both derive from supermimic_vibed, as NDM Gym does. `--algo blinkmimic` applies its released recipe (`PRESET[main]`
of `scripts/presets.sh` @ `d264658`) through `ndm_gym/algos/blinkmimic.py`'s `PRESET`.

Each change is a separate option, off by default; algorithm-independent options also apply to SuperTrack.

```bash
ndm-train --algo blinkmimic --log_dir logs/blm                                    # the recipe: 3500 iterations
ndm-train --algo blinkmimic --iterations 1000000 --max_hours 3 --log_dir logs/blm   # options given here take precedence
ndm-train --algo supertrack --pi_ema 0.995 --pi_opt muon --wm_mirror 0.5 ...        # single options with any algorithm
```

`args.json` records `algo: supermimic` and `preset: blinkmimic`. `evaluate.py` deploys the policy average (`--pi_ema`),
stored in checkpoints as `pi`.

## 2. How the methods relate

- **SuperTrack** (Fussell et al. 2021): supervised. The policy minimizes L1 tracking losses through the world model; no
  reward, no critic.
- **SuperMimic** (Liao et al. 2026): the policy maximizes the imagined reward through the world model, with a critic
  beyond the horizon; first-order gradients.
- **BlinkMimic**: SuperMimic's objective with InstantTrack's and its own training changes (section 3).

SuperTrack's model (Fussell et al. 2021, §3.4; `ndm_gym/worldmodels/accel.py`) predicts accelerations (velocity
increments per dt) and integrates positions by semi-implicit Euler.

BlinkMimic's model (`--wm_structured`, `ndm_gym/worldmodels/semi_implicit.py`) predicts velocity increments and
integrates positions from the old and new velocities, dt ((1 − c) v + c v′) with c = (n + 1) / (2n) = 0.625 for the
simulator's n = 4 substeps, plus a learned position correction. SuperTrack uses the same c with `--st_substeps 4`.

With zero corrections, a step of BlinkMimic's model equals a step of SuperTrack's
(`tests/test_blinkmimic.py::test_semi_implicit_integration_is_supertracks`). SuperMimic's model
(`ndm_gym/worldmodels/increment.py`) predicts the position increments directly and does not integrate velocities.

## 3. BlinkMimic's changes as options

Options from BlinkMimic's "What BlinkMimic changes" and InstantTrack's change tables. Present: already supported.
New: added for BlinkMimic; defaults remain bit for bit unchanged
(`tests/test_algo_equivalence.py`, `tests/test_supertrack_golden.py`).

| change | BlinkMimic / InstantTrack | here | status |
|---|---|---|---|
| policy EMA; checkpoints and evaluation use the average | `--pi_ema 0.995` | `--pi_ema 0.995` | new, any algorithm |
| a share of the resets one bin before recent failure points | `--fail_reset 0.3` | `--fail_reset 0.3` | new, any algorithm |
| contact reward in imagination (evaluation's reward unchanged) | `--contact_reward 0.25` | `--contact_reward 0.25` | new, SuperMimic |
| world model 3 × 1024 | `--wm_hidden 1024,1024,1024` | `--wm_hidden 1024 1024 1024` | present |
| learning rate 4e-4, 5 world-model batches per iteration | `--lr 4e-4 --wm_batches 5` | the same | present |
| fused Adam | `--fused_adam` | `--fused_adam` | present |
| 3 × 3 rotation products fused | `--fused_rot` | `--elementwise_3x3` | present |
| more of the step compiled | `--compile_more` | `--compile_eager` | present (the collection's reward, the normalizer features, the critic input) |
| update steps as CUDA graphs | `--cuda_graph` | `--update_graphs` | new, SuperTrack and SuperMimic (the whole updates, optimizer steps and policy average included; below) |
| no host synchronization in the update loop | `--no_sync` | `--no_sync` | new, any algorithm |
| Muon on the hidden weight matrices of policy and world model | `--pi_opt muon --wm_opt muon` | the same | new, any algorithm (world model: MLP; LAFAN1 and muscle training also a Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)), with Muon on its blocks' attention and SwiGLU matrices) |
| action built on the next reference pose | `--pi_ref_skip` (InstantTrack: `--ref_residual 1.0`) | `--sm_residual` | present |
| no world-model-only warm-up | `--wm_only_iters 0` | the same | present |
| semi-implicit world model | `--wm_structured` | `--wm_structured` | new, SuperMimic (MLP) |
| left-right mirror of half of each world-model batch | `--wm_mirror 0.5` | `--wm_mirror 0.5` | new, any algorithm |
| a step's episodes of one bin averaged in the reset statistics | `--bin_fix` | `--bin_fix` | new, any algorithm |
| reference contact from each clip's own floor | `--ref_contact_fix` | `--ref_contact_fix` | new, with the contact reward |
| policy batch 2048; policy learning rate 4×, ramped to 1× over 300 iterations once the training return reaches 0.75 (by iteration 1400) | `--pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400` | the same | `--pi_batch` present, the rest new (any algorithm) |
| 3500 iterations, a checkpoint every 100 | `--iterations 3500 --ckpt_every 100` | the same | present |
| evaluation-guided resets | `--eprobe_share 0.15 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7` | the same | new, any algorithm (`ndm_gym/algos/eprobe.py`; a probe process, below) |
| the probe sweep as a CUDA graph, run alongside training | `--eprobe_graph --eprobe_async 20` | the same | new (the sweep in the probe process, the failures applied at BlinkMimic's iteration, below) |
| collection and resets as CUDA graphs; background checkpoints | `--graph_early --collect_graph --reset_masked --ckpt_light --ckpt_minutes 0` | `--graph_early --collect_graph --reset_masked --ckpt_light` | new, LAFAN1, two robots and muscles (below); `--ckpt_minutes 0` needs no counterpart |
| InstantTrack only: smaller policy (1024-512-256), goal encoding batched per rollout | `--enc_hidden --dec_hidden`, `--batch_goal_enc` | – | not in BlinkMimic's recipe |

Evaluation-guided resets use a probe process:

- **BlinkMimic.** From iteration 1000, every 125 iterations, it sweeps the deterministic average policy over all clips
  in a second evaluation-mode simulator in the training process. Each world covers 300 frames, starts a random lead
  (200-450 frames, one per sweep) earlier on the reference and runs to the tile's end.

    First failures (termination or a non-finite action) add to per-bin counts that decay by 0.7 per sweep. Each bin
    weighs its own count and the next 10 bins in its clip; 15% of resets follow these weights.

    With `--eprobe_graph --eprobe_async 20` the sweep is one captured step replayed on a side CUDA stream, 20 steps per
    training iteration, and its failures apply once its last step has run.

- **NDM Gym.** Isaac Lab 3 permits one `SimulationContext` per process (a second raises), and all worlds in a scene step
  together.

    Probe worlds cannot take 20 steps per iteration independently of training worlds, so the probe runs in a worker
    process on the same GPU (`python -m ndm_gym.algos.eprobe --worker`, started by the trainer): a `TrackingSim` in
    evaluation mode as `ndm_gym.evaluate` builds it, one world per tile (1489 for LAFAN1's 40 clips).

    At a sweep's start the trainer draws the lead from torch's default generator, as BlinkMimic does, and sends a copy
    of the average. With `--eprobe_graph`, the worker replays one captured step, as `evaluate --graph` does.

    The trainer applies failures at BlinkMimic's iteration: `ceil(steps / 20)` iterations after the start (steps = lead
    + tile; the first sweep three fewer, its graph warm-up). It waits for the worker if needed, as BlinkMimic waits for
    its side stream. `tests/test_eprobe.py` checks the counts, window and focus's share against BlinkMimic's code.

    `--eprobe_restarts N` (this library's, off by default): a worker that dies of a native fault (a segmentation fault,
    say) is started again and its sweep sent again, at most `N` times in the run, instead of ending the run. Each
    restart is printed.

- **Differences.** Processes share the GPU by time slicing rather than concurrent streams, changing only wall-clock
  cost. Checkpoints keep counts, focus and its share, but omit in-flight sweeps, as in BlinkMimic. The worker exits when
  its trainer is gone.
- **Cost, measured** (`--algo blinkmimic`, seed 0, one A100 40GB, development run): 161 ms per iteration without sweeps
  (iterations 500-1000), 229 ms with them (1000-1500, four sweeps); a sweep of the 1489 probe worlds takes 12.8-14.5 s
  (604-690 steps of one CUDA graph, about 21 ms each) and adds about 8 s of training wall-clock.

    The sweeps at 1000-1375 found 16, 8, 9 and 7 failures; the focus then covered 108-142 of the 8842 bins (1.2-1.6%)
    and drew 19-21% of the resets (its share 15% plus the base distribution's mass there). Each applied at BlinkMimic's
    iteration (1032, 1156, 1285, 1409).

    With both processes clients of one CUDA MPS server, the sweeps cost as much (about +60 ms per iteration in
    1000-1500, with and without, on a loaded GPU).

Systems options in train.py's shared loop preserve computations up to rounding and random streams:

- `--no_sync`: removes host synchronization. Non-finite policy gradients skip the optimizer step on the device
  (logged in `nonfinite`). Normalizers test their count limit on the device. Starts use twice as many candidates, keeping
  valid ones by stable sort (the default's selection when enough are valid).
- `--update_graphs` (`--cuda_graph`): the world-model update and the policy update, with the optimizer steps (capturable
  fused Adam, Muon with tensor learning rates) and the policy average's step, as CUDA graphs, captured once the replay
  buffer is full (`--graph_early`: at once, the buffer's head and fill level on the device).

    The survival products are a loop of products, since cumprod's backward tests for zeros on the host.

- `--collect_graph --reset_masked`: the collection step (observation, policy, simulator step, reward, replay write,
  normalizers) and the episode ends (bin statistics, resets by Isaac Lab's mask writes) as one CUDA graph; each replay's
  physics step first runs Isaac Lab's solver reset and forward kinematics of the environments reset by the one before,
  as an eager step does.
- `--ckpt_light`: periodic checkpoints hold the policy average only, written by a background thread; the full checkpoint
  and `last.pt` at the end. With `--last_every_min M`, `last.pt` also every M minutes of training, at the next periodic
  checkpoint, so that `--resume` can continue a run stopped before its end.

`--ckpt_minutes 0` needs no counterpart: train.py checkpoints by time only at `--ckpt_hours`.

LAFAN1 final configurations with the original CUDA-graph options and the systems options, in ms per iteration on an
A100 40GB (iterations 250-450, `--wm_only_iters 100`, including policy updates):

| | SuperTrack, MLP | SuperMimic, MLP |
|---|---|---|
| `--wm_cudagraphs --pi_cudagraphs` (`--critic_cudagraphs`) | 304.3 | 326.5 |
| `--no_sync --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light` | 271.7 | 296.1 |

## 4. Validation

- `tests/test_systems.py`: graphable updates match default parameters bit for bit when both use the product loop
  (equivalent to cumprod up to rounding).

    Checks device-side skipping of non-finite policy steps, separate optimizer learning rates under `--update_graphs`
    (`--wm_lr`, `--pi_lr_mult`; also `tests/test_muscle_systems.py`), freeze tests, replay head, weighted bin statistics
    and gated Muon.

    Masked simulator steps, eager and graphed, play the indexed steps' episodes (reset states bit for bit, states and
    rewards within the simulator's run-to-run differences); a run with all systems options captures and replays its
    graphs.

- `tests/test_eprobe.py`: probe tiles and sweep frames; failure counts, decay and window against BlinkMimic's code;
  focus share (share 0 preserves the reset distribution bit for bit); deterministic probe policy; option checks;
  iteration at which each sweep's failures apply.
- `tests/test_blinkmimic.py`: flag-for-flag match to `PRESET[main]`, command-line overrides, rejected combinations,
  Muon's hidden-matrix selection, policy average and checkpoints, and bitwise preservation of default updates. Checks
  mirror involution, symmetric G1 pose and action scales, and mirrored forward kinematics.

    Semi-implicit targets integrate to the next state; the step equals SuperTrack's with 4 substeps. Also checks contact
    terms, reset statistics, learning-rate schedule and training with the full recipe.

- `tests/test_wm_muon_rf.py`: `--wm_opt muon` assigns the Transformer's stored block matrices to Muon (q/k/v and
  attention gate in one matrix; SwiGLU value and gate in one matrix), all other parameters to Adam, with and without
  merged tokens. One update trains both; the MLP split and `--wm_opt adam` stay unchanged.

    On GPU, `--update_graphs` with `--rf_fused_train` matches the eager update bit for bit.

- `tests/test_muscle_wm_muon_rf.py`: train_muscles accepts the same option with either token set and applies the same
  block split (muscle encoder, embeddings and read-out on Adam). One update trains both parts. Updates without host
  synchronization match defaults bit for bit and skip non-finite steps.

    Checkpoints restore optimizer state, including device learning rates with `--update_graphs`. A short GPU run with
    the fused Transformer and systems options captures and replays updates.

On an A100 40GB with warm compile caches, `--algo blinkmimic` takes 20 s for the first 50 iterations, including compilation
and graph capture. Training uses 12.5 GiB of GPU memory, the probe worker 2.2 GiB. Resuming from `last.pt` continues the run.

Time to target on one A100 40GB, every checkpoint (one per 100 iterations) evaluated four times on all 40 clips
(`evaluate --group 18 --repeats 4 --graph`), minutes of training wall-clock as BlinkMimic counts them:

| | seeds | first return ≥ 0.82 | first return ≥ 0.83 | ≥ 0.82 and 0 failed, 3 checkpoints in a row |
|---|---|---|---|---|
| `--algo blinkmimic` | 0 / 1 / 2 | it 1500 / 1500 / 1400; 4.81 / 4.82 / 4.54 min | it 1600 / 1600 / 1700; 5.23 / 5.25 / 5.68 min | it 1700 / 2300 / 1900; 5.64 / 7.96 / 6.44 min |
| without the evaluation-guided resets (`--eprobe_share 0`) | 0 / 1 / 2 | it 1600 / 1600 / 1500 | it 1700 / 1700 / 1800 | it 2300 / 2200 / – |

BlinkMimic's own code on an A100 40GB (seed 0, its evaluator with 4 replicas) reaches 0.834 at iteration 1500, at 175 ms
per iteration between sweeps, after about 10 min of start-up with cold compile caches; on an RTX 4090, its README
reports 1300 / 1500 / 1200 iterations and 2.89 / 3.28 / 2.64 min to 0.82 at 133 ms per iteration.

SuperTrack's and SuperMimic's fastest configurations with these options: [training speed](tasks/lafan1_speed.md).

## 5. The other training loops

Muscle training (`ndm_gym.train_muscles`) and the two-robot scene (`ndm_gym.train --paired`) support the options below,
off by default. Each trainer rejects unsupported options; HOI training (`ndm_gym.train_hoi`) takes none of them.

| option | muscles | two robots |
|---|---|---|
| `--no_sync --update_graphs --graph_early` | yes | yes (as LAFAN1) |
| `--collect_graph --reset_masked` | yes (`train_muscles.collection_step` in `MuscleSim.capture`) | yes (`PairedTrackingSim.step_core`, `step_tail_masked`, `reset_masked`) |
| `--ckpt_light`, `--last_every_min`, `--fused_adam`, `--elementwise_3x3`, `--combo_kernels` | yes | yes |
| `--pi_ema`, `--pi_opt muon`, `--wm_opt muon` | yes (`--wm_opt muon`: the MLP and the Transformer) | yes |
| `--pi_lr_mult` with `--lr_decay_len` | ramped at `--lr_decay_by` (the log has no normalized training return) | as LAFAN1 (`--lr_decay_ret` too) |
| `--fail_reset`, `--bin_fix` | no: MuscleSim draws its resets inside its reset graph | yes, over the pair bins (a pair bin's failures either robot's; `PairedTrackingSim.sample_frames`) |
| `--wm_mirror` | no: no mirror map of the 284 muscles | allowed |
| `--eprobe_*` | no | yes: a probe env per tile of a pair's first side, both robots at the same time of their clips; the focus over the pair bins (`algos/eprobe.py`) |
| `--wm_structured`, `--contact_reward` | no (LAFAN1 SuperMimic's model and foot-contact term) | allowed |

Milliseconds per iteration, synchronized profiles after the world-model-only iterations (collection / model update /
policy update), A100 40GB unless noted; the muscle rows are the starting configurations, before the character's tuning (on
SuperMimic's round-2 selection, `--wm_lr 4e-4`, the options cut the time by about 45%,
[results](../benchmarks/musclevae/results.md#the-systems-options)):

| loop | as before | systems options |
|---|---|---|
| muscles, SuperTrack-MLP | 457 (108 / 189 / 160) | 344 (102 / 125 / 117) |
| muscles, SuperMimic-MLP | 621 (109 / 261 / 251) | 395 (103 / 130 / 162) |
| two robots, SuperTrack-MLP (before: `--wm_cudagraphs --pi_cudagraphs`) | 418 (161 / 117 / 140) | 306 (71 / 115 / 120) |
| the same, A100 80GB | 328 (94 / 112 / 122) | 289 (65 / 110 / 114) |
| two robots, SuperMimic-MLP (before: `--wm_cudagraphs --pi_cudagraphs --critic_cudagraphs`) | 222 (80 / 43 / 100) | 163 (54 / 26 / 83) |

On the muscles the collection graph saves 6 of the collection's 108 ms (the simulator's kernels dominate), and
SuperMimic-MLP's model update, not captured before, varies between profiles (654 ms per iteration in a second one).

Unprofiled, the muscle runs train at 3.04 (SuperTrack-MLP) and 2.62 (SuperMimic-MLP) iterations per second with the
systems options, 2.51 and 1.87 without.

`tests/test_muscle_systems.py` and `tests/test_paired_systems.py` check bitwise equivalence of updates without host
synchronization (muscle SuperTrack and SuperMimic) and device-side skipping of non-finite updates. Collection graphs
match eager or indexed episode ends, frame counters and flags; two-robot reset states match bit for bit.

States stay within the simulator's run-to-run differences across processes. Each trainer captures and replays all
systems graphs in a short run. The options' effect on MuscleVAE results was checked with three seeds
([results](../benchmarks/musclevae/results.md#the-systems-options)).
