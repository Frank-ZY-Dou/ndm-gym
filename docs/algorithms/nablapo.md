# NablaPO

## 1. What it is

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO; W. Lu, G. Zhu, W. Lai, Z. Xia, Y. Chen, *∇PO: Ultra-Efficient Policy
Optimization Through Environment Gradients*, [arXiv:2611.39503](https://arxiv.org/abs/2611.39503); Apache-2.0; read at
`e5ff5c1`, version 0.1.1) is a first-order policy optimization library in JAX: it backpropagates the return through an exact
differentiable simulator, [NablaEngine](https://github.com/sailab-ai/NablaEngine) (the same authors, Apache-2.0; CUDA) or a
patched MuJoCo Warp. It is the library that replaces [NablaMimic](nablamimic.md), the same authors' earlier repository for
LAFAN1 tracking: one learner behind a task interface, with motion tracking, joystick velocity control, multi-terrain
locomotion, humanoid-object interaction and DeepMind Control / Brax tasks as task families, and a switch that replaces the
simulator's derivatives with a world model's (`[wm] mode`).

It is not an `--algo` of this library. This page describes its authors' code, which
[`benchmarks/g1_lafan1_tracking/nablapo/`](../../benchmarks/g1_lafan1_tracking/nablapo/) runs unmodified on the task this
library's algorithms train on.

**What its authors report** for LAFAN1 (its README and `docs/results/lafan1_v2/README.md` at `e5ff5c1`, read 2026-12-03; its
own evaluation, [section 4](#4-its-evaluation-beside-this-librarys); minutes on its clock, each crossing interpolated
linearly between the two evaluations around it):

- its README, three seeds on one RTX PRO 6000: return 0.721 after 1.2 minutes, 0.866 after 4.4 minutes, 0.890 after 8.3
  minutes, 0.938 after 81.4 minutes;
- the paper configuration the default recipe builds on (`configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml`), three seeds
  on one H100 80GB at 0.26 to 0.27 s per update: 0.866 after 6.0 ± 0.5 minutes (updates 1,449, 1,276 and 1,223), 0.90 after
  25.1 ± 1.9 minutes, 0.928 ± 0.002 at 24,000 updates, no clip with a fall at the end. Its reference seeds ran at 0.25 s per
  update on an RTX PRO 6000.

**Measured here** ([results](../../benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed)): its default recipe,
seeds 0-2, one hour each on one A100 80GB SXM4, its own evaluation, each time the first checkpoint at the return or above
(one every 250 updates): return 0.82 after 4.56 ± 1.05 minutes from update 50 (500-750 updates at 0.433 s), 0.866 after
8.04 ± 1.06 minutes and 0.90 after 23.40 ± 2.10 minutes on its clock, and 0.921 ± 0.004 after the hour, no clip with a
fall. Interpolated as its authors read theirs: 3.99 ± 0.37, 7.37 ± 0.14 and 22.90 ± 1.77 minutes on its clock.

## 2. How it trains

Paths are NablaPO's at `e5ff5c1`; the values are those of its default LAFAN1 recipe, `configs/lafan1_tracking.toml`, as the
run's `config.resolved.toml` records them. One update (`src/nablapo/core/`):

1. **Windows.** 2,048 windows of 64 control steps (1.28 s) run the policy through the simulator with action noise N(0, 0.1²).
   Each update's windows start where the previous update's ended (continuation starts: no data collector and no replay of
   states, the one change of the recipe from the paper configuration besides the reward's reference velocity). An environment
   whose episode ends inside a window restarts and keeps counting; resets draw library frames in bins of 1 s (uniform, by return and by
   past weights, 0.5 / 0.4 / 0.1), and from update 300 on 15 % of the reset probability goes to the bins before the falls of
   deterministic probe rollouts of the evaluated policy, redone every 150 updates (`sampler.probe_share`).
2. **Objective.** The window's discounted reward (γ = 0.99) plus the critic's value at the window's end and at time-outs; a
   fall gets no value. The reward is the tracking reward of [NablaMimic's page](nablamimic.md#2-how-it-trains) with the
   reference bodies' linear velocity taken at the body origin, plus a smooth penalty that starts before the termination
   thresholds (`learner.window.term_penalty`).
3. **Gradient.** Reverse mode through the 64 steps with respect to every step's action. At every step of the backward pass
   each environment's action cotangent is clipped to 3 times the batch median of its norm (`windows.py`,
   `learner.window.cot_clip`).
4. **Policy.** Each sample gets the target a + η dJ/da, with η set so that the targets move the setpoints by 0.03 rad RMS
   (annealed to 0.3 of that); the actor takes 8 regression steps of 16,384 samples toward them at learning rate 6e-4
   (`targets.py`). The actor's hidden matrices are stepped by Muon, the rest by Adam (0.9, 0.95). Its Polyak average (decay
   0.999) is what the evaluation scores.
5. **Critic.** TD(λ = 0.95) targets on the same windows, fit on the state each transition starts from: 5 epochs of 4
   minibatches (`critic.py`).

The rest of the recipe: residual actions around the next reference frame, with the applied action in the observation; an
encoder-decoder actor (2048, 1024, 512, 256; latent 32) with the reference's relative anchor orientation into the decoder and
a critic (256, 128), both with muP initialization, SiLU and LayerNorm, their matrix products in bfloat16 with float32
accumulation; learning rate 2e-4 with 100 warm-up updates, held to update 1,000, then a cosine decay to a tenth that ends at update
16,000; the policy's learning rates are three times that for the first 500 updates, back to it over the next 300, and capped
at 0.02 of their base from update 16,000 on; domain randomization in training (friction 0.3 to 1.2, encoder bias,
centre of mass, observation and reset noise); 24,000 updates, a light checkpoint (the actor) every 250.

Beside NablaMimic's published configuration the windows are half as many (2,048 against 4,096), there is no collector and no
replay, and the networks, the optimizer and the schedule differ; the three techniques its paper names (per-sample clipping,
action targets fit in several steps, NablaEngine) are the same.

## 3. Running it from this repository

Results named NablaPO come from its authors' code and entry points, unmodified.
[`benchmarks/g1_lafan1_tracking/nablapo/`](../../benchmarks/g1_lafan1_tracking/nablapo/) holds what this repository adds; no
file of NablaPO or NablaEngine is copied or changed, and the reader clones them as below.

| | |
|---|---|
| `run.sh` | one run: checks the checkout, takes the GPU, starts its `python -m nablapo.cli.train CONFIG --out ... --set ...`, then its `python -m nablapo.cli.eval` per protocol |
| `npo_table.py` | reads its `config.json`, `run.jsonl`, `log.jsonl` and `eval_<protocol>.json` into the columns of the results |

`run.sh` starts only if the checkout is at the pinned commit with no tracked file modified and nothing added under `src`,
`scripts`, `patches` or `configs`; the installed NablaEngine is the version its `scripts/setup_env.sh` pins; its patched
MuJoCo Warp tree, MuJoCo Menagerie's G1 and the 40 LAFAN1 files match its own checksum lists; the GPU is free and, for a
timed run, no other process is on a GPU the run can see. It holds the GPU lock of `scripts/run_train.sh` (the directory
`$LOCKS`), pins the CPUs it is given, and records the checks and the exact command beside the run. The configuration is a
file under NablaPO's `configs/`; options reach NablaPO as its own overrides (`section.key=value`), which it records in the
run's `config.json`. `npo_table.py` marks a run whose commit is not the pin, that was resumed, that was not started by
`run.sh` or whose log is cut; `tests/test_nablapo_table.py` tests it on run directories in the format of NablaPO's files, a
layout checked against files its unmodified trainer and evaluator wrote. Neither its trainer nor its evaluator runs without a
GPU.

```bash
# once, in a new directory, as its README says (Python 3.12, a CUDA 12 nvcc for NablaEngine's one-time build): the checkout,
# its environment, the data; <checkout> below is this NablaPO directory
git clone https://github.com/sailab-ai/NablaPO && cd NablaPO && git checkout e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f
bash scripts/setup_env.sh && source .venv/bin/activate && pip install huggingface_hub && bash scripts/download_lafan1.sh

# from this repository's root: its default LAFAN1 recipe, seed 0, stopped by its own run.hours, with its two evaluations
R=benchmarks/g1_lafan1_tracking/nablapo
NABLAPO=<checkout> GPU=0 CPUS=0-7 $R/run.sh npo_s0 lafan1_tracking.toml 0 run.hours=1
python $R/npo_table.py <checkout>/runs/npo_s0
python $R/npo_table.py --target 0.866 --protocol lafan1_nominal_v1 <checkout>/runs/npo_s0
```

`EVAL=""` trains without evaluating; its `python -m nablapo.cli.eval <run> --protocol <name>` then evaluates the run's
checkpoints at any later time, on any GPU, and merges the results into the run's `eval_<name>.json`.

`record.py` records the evaluation rollout of one checkpoint in the layout of `python -m ndm_gym.evaluate --record`, the
joints put in the order of this library's G1 description by name, so that `tools/render.py` draws it as it draws this
library's policies:

```bash
# from NablaPO's checkout, in its environment and with the variables of its evaluation, on a GPU
python <this repository>/benchmarks/g1_lafan1_tracking/nablapo/record.py runs/npo_s0 --out npo_s0.npz
# from this repository's root
MUJOCO_GL=egl python tools/render.py <checkout>/npo_s0.npz dance1.mp4 --clips dance1_subject2 --seconds 10 --title NablaPO
```

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/nablapo/grid.webp" alt="NablaPO's policy tracking six LAFAN1 clips" width="968"/></p>
<p align="center"><i>NablaPO, its default recipe, seed 1 (the highest return after the hour of the three): its last checkpoint
on one A100 80GB SXM4 (update 8,127), in its own evaluation rollout.<br>The six clips of [LAFAN1's grid](../tasks/lafan1.md#clips), each its 10 s with the most motion.</i></p>
<p align="center"><sub>Renders of LAFAN1 motions (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0;
<a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">https://github.com/ubisoft/ubisoft-laforge-animation-dataset</a>),
retargeted to the G1 (LAFAN1 Retargeting Dataset), cut to 10 s and rendered. For non-commercial illustration only; not covered
by this repository's MIT license (see NOTICE).</sub></p>

## 4. Its evaluation beside this library's

Its evaluation is NablaMimic's ([that page's table](nablamimic.md#4-its-evaluation-beside-this-librarys) compares it with
`ndm_gym.evaluate` row by row): every clip once from its first frame with the Polyak-averaged actor, no noise and no
randomization, MuJoCo Warp forward physics with 10 solver iterations and float32 matrix products, on its G1 model built from
MuJoCo Menagerie's; the score is `full_norm_return`, where a fall forfeits the rest of its clip. It comes as named protocols
(`configs/eval/`, `docs/evaluation.md`):

| protocol | reference bodies' linear velocity in the scored reward | used for |
|---|---|---|
| `lafan1_nominal_origin` | at the body origin, as the robot's | the numbers its README and papers report; the columns of the results here |
| `lafan1_nominal_v1` | at the body's centre of mass | the run's own `[eval] protocol`; `npo_table.py --protocol lafan1_nominal_v1` |

`run.sh` evaluates both. By default its evaluator scores every light checkpoint of the first hour of training (every 250
updates), then every 1,000 updates, and the last one, once each, after the training.

**The clock.** `wall_s` is training time from the first update; the start-up compilation and the evaluation are outside it
(`run.hours` is a budget on that clock). `npo_table.py` gives the minutes on its clock and the minutes from update 50, as this
library's training speed counts from iteration 50, and the per-seed crossing interpolated linearly between the two
evaluations around it, as its results do.

**What a return means.** As with NablaMimic, a NablaPO policy's 0.82 is 0.82 by NablaPO's evaluation: the simulator, the G1's
colliders and the anchor body differ from this library's, and no checkpoint is scored by both evaluators. Its rows stand
beside this library's rows, not in one ranking.

## 5. Where an update's time goes

The time per update of the default recipe and of the recipe with one setting changed. The first column is from timing runs
on one A100 40GB SXM4 (seed 0, one run of 440 to 812 updates each, the median from update 50 on; the peak of JAX's
allocator, of its limit of 31.8 GB), which time the update and were not evaluated; the second, for the options timed to a
return, is the mean of the medians of the three one-hour runs on one A100 80GB SXM4 of the
[results](../../benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed), which give their times to each return.

| configuration | s per update, A100 40GB timing run | s per update, A100 80GB, seeds 0-2 | peak GPU memory (40GB timing run) | changes the training |
|---|---|---|---|---|
| default (`lafan1_tracking.toml`) | 0.452 | 0.433 | 20.5 GB | |
| `learner.window.remat=true`: each window step computed again in the backward pass | 0.434, 0.435 (two runs) | 0.422 | 9.3, 9.2 GB | no: the same algorithm, gradients equal up to rounding |
| `task.engine=forest`: NablaEngine's other G1 engine | 0.462 | | 20.6 GB | the engine's arithmetic |
| `learner.window.hoist_encoder=false`: the goal encoder inside the scan | 0.488 | | 30.6 GB | no |
| `learner.actor.precision=tf32`: the networks' matrix products in TF32 | 0.540 | | 20.4 GB | the networks' rounding |
| `learner.critic.epochs=1` (default 5) | 0.437 | 0.423 | 20.4 GB | yes |
| `learner.targets.steps=1` (default 8) | 0.346 | 0.334 | 20.9 GB | yes |
| `learner.window.horizon=32` (default 64) | 0.290 | 0.281 | 11.6 GB | yes |
| `learner.num_envs=1024` (default 2,048) | 0.342 | 0.334 | 10.7 GB | yes |
| `sampler.probe_share=0`: no evaluation-guided resets | 0.452 | | 20.4 GB | yes |

By the differences, about 0.32 s of the default's 0.45 s is the 64-step window (the simulator and the policy, forward and
backward: half the window saves 0.16 s), about 0.11 s is seven of the eight regression steps, and about 0.015 s is four of the
five critic epochs. The default already has the two settings that cost memory for time (`hoist_encoder`, bfloat16 products);
rematerialized windows are not slower on this GPU and take less than half the memory.

## 6. The hand tasks

NablaPO has no hand task. [`benchmarks/xhand_tracking/nablapo/`](../../benchmarks/xhand_tracking/nablapo/)
adds one, `dexhand`, as a task family its unmodified trainer loads through the entry-point group `nablapo.tasks`: this library's hand-object
tracking task (`ndm_gym.tasks.hand_tracking`) written again for NablaEngine's forest engine, which gives the trainer the analytic gradients of
the step. Unlike sections 3 to 5, the task's code is this repository's; the trainer, the learner and the simulator are NablaPO's at the same pin.

| | this library (`ndm_gym.evaluate_hand`) | the `dexhand` task on NablaEngine |
|---|---|---|
| scene | SPIDER's `scene.xml` of the clip, its contact pairs and solver settings | the same file, without the mocap markers and visual geoms, converted by `nablaengine.envs.convert.to_engine` |
| reference | the clip at 50 Hz, the last pose held for 25 frames | the same |
| observation, goal, action | `HandTask.obs`, `.goal`, `.setpoint`: tanh offsets of the position targets about the next reference pose | the same widths and terms (90 and 135 on the XHand; `tests/test_nablapo_dexhand.py`) |
| reward, termination | the task's | the same terms and thresholds; the target-rate penalty of `settings.json`'s rows for the hand (weight 4; the Inspire hand 12.5) |
| starts | the first frame, perturbed as training's; 256 of them, evaluation seed 0 | the same distribution drawn by its own generator: not the same 256 starts |
| success | no termination and the object within 5 cm of its last reference position | the same |
| actor | the last checkpoint's, without noise | the last checkpoint's, without noise: the weight-averaged actor on the XHand and the Allegro hand, the trained one on the Inspire hand |
| physics | MuJoCo Warp | NablaEngine's forest engine, 20 solver iterations, float32 |

**The clock.** As in section 4: training time from the first update, the compilation before it and the evaluations inside the training
outside it. A run stops after 0.4 hours on that clock or 3,000 updates, whichever comes first.

**What a row means.** The policies are trained in NablaEngine and a row is its evaluation there; the times are of another simulator and
trainer, so its rows stand beside SuperTrack's and SuperMimic's, not in one ranking with them. `warp_eval.py` of that folder scores a run's
actor with `ndm_gym.evaluate_hand` itself on MuJoCo Warp: all 27 reported runs' last actors read a success rate of 99.6 % or more there, with the
object within 4.8 mm ([the rows](../../benchmarks/xhand_tracking/results.md#the-same-actors-on-mujoco-warp)). On the XHand's `apple` the engine's rollout of the reference targets stays
within 0.0075 mm (object) and 0.0002 mm (palm) of MuJoCo's rollout of the same scene, and the reference targets' evaluation row matches this
library's (success 100 %, object 19.8 mm against 20.0 mm): `smoke.py` of that folder.

## 7. Licenses

NablaPO and NablaEngine: Apache License 2.0. NablaEngine's G1 model derives from MuJoCo Menagerie's Unitree G1
(BSD-3-Clause, Unitree Robotics) with mjlab's configuration (Apache-2.0). NablaPO's evaluation uses a fork of MuJoCo Warp
(Apache-2.0) with its patches. The G1 retargets of LAFAN1 (Ubisoft La Forge) are CC BY-NC-ND 4.0, non-commercial; NablaPO's
`scripts/download_lafan1.sh` fetches them into its checkout. The motion files and the retargeted data are not redistributed;
the rendered example is covered in NOTICE.

No file of NablaPO or NablaEngine is in this repository: `run.sh` runs the reader's own checkout.
