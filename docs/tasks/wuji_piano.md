# Wuji Hand piano playing

Contributed by [Anna Mei](https://github.com/annamei1) ([#9](https://github.com/Frank-ZY-Dou/ndm-gym/pull/9)).

Two floating Wuji Hand 2 hands play Eden's *Ode to Joy*, the melody and a held bass (19 notes, an 11.5 s episode with a
one-second lead-in), on 88 passive keys in MuJoCo Warp: 52 independent wrist and finger controls at 20 Hz, the score's
next half second as the goal, no fingering given.

Both algorithms train through the task's own world model, `PianoDynamics`: a polynomial fit of the fingertip geometry
and hand-set contact constants find the keys a fingertip can press, and two residual networks correct the actuators'
motion and the keys' depths.

**SuperTrack at horizon 3 is the most accurate; at horizon 8 SuperMimic's mean is the higher.**

| goal | configuration (`benchmarks/wuji_piano/run.sh`) | result |
|---|---|---|
| most accurate | `supertrack --horizon 3 --st-reg 0.01` | Eden F1 0.903 ± 0.015 |

256 held-out starts, seeds 0-2, A100 40GB.

## Results

Eden's precision, recall and F1 compare the measured key states with the score on each frame; a key is down at 87 % of
its travel. The event diagnostic counts attacks and releases at 50 ms resolution.

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **horizon 3** | | |
| Eden F1&nbsp;↑ | 0.903 ± 0.015 | 0.833 ± 0.079 |
| notes reached, of 19&nbsp;↑ | 18.5 | 17.4 |
| minutes a run, not engineered&nbsp;↓ | 7.2 | 8.7 |
| **horizon 8** | | |
| Eden F1&nbsp;↑ | 0.801 ± 0.027 | 0.820 ± 0.135 |
| minutes a run, not engineered&nbsp;↓ | 7.7 | 10.4 |

- The same 256 held-out starts for all; mean ± sample SD, seeds 0-2, one A100 40GB SXM4 per run. Each algorithm's configuration
  comes from the same settings screen.
- **SuperTrack:** `--st-reg 0.01`, at horizon 8 `--st-imag-noise 0.1 --st-reg 0.01`.
- **SuperMimic:** `--gamma 0.95 --bptt-decay 0.95`, at horizon 8 also `--critic-epochs 10`.

**In short:** after the same settings screen and at the same budget, SuperTrack at horizon 3 is the most accurate, Eden
F1 0.903 ± 0.015 against SuperMimic's 0.833 ± 0.079 there. At horizon 8 SuperMimic's mean is the higher, 0.820 ± 0.135
against 0.801 ± 0.027.

At both horizons SuperTrack's seeds lie closer together and its runs take less time (not engineered); an earlier set of
finals differs on the order at horizon 8 and on the seeds' spread (below).

## Clip

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/wuji_piano/ode.webp" alt="Two Wuji hands playing Ode to Joy on a simulated keyboard" width="640"/></p>
<p align="center"><i>SuperTrack at horizon 3, seed 0, from the nominal start: 19 of 19 notes, F1 0.921. Green: a correct press;<br>blue: a due key up; red: an extra press.</i></p>
<p align="center"><sub>The Wuji Hand 2 models are Wuji Technology's (MIT), the keyboard RoboPianist's through Eden's assets (Apache-2.0), the score Eden's (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/THIRD_PARTY_NOTICES.md#wuji-hand-piano">notices</a>).</sub></p>

## The runs

- **Runs:** 20 rounds of 32 worlds × 160 control steps (102,400 transitions) per seed, each run alone on one A100 40GB
  SXM4. The last checkpoint plays the whole song from 256 starts: one nominal, 255 with every control perturbed by up to
  0.20 of its scale.

    A run takes 7.2 and 7.7 min for SuperTrack (horizons 3 and 8) and 8.7 and 10.4 min for SuperMimic, at the F1 above,
    in the contributed implementation, not engineered for speed ([every seed](../../benchmarks/wuji_piano/results_a100.md),
    [the contributed study](../../benchmarks/wuji_piano/README.md#results)).

- **Two sets of finals:** training on the GPU does not repeat bit for bit.

    An earlier set with the same configurations, seeds, starts and GPU type gave 0.804 ± 0.140 and 0.708 ± 0.115 at
    horizon 3 and 0.888 ± 0.092 and 0.815 ± 0.024 at horizon 8 (SuperTrack, SuperMimic): SuperTrack's mean the higher at
    both horizons, its horizon-8 configuration the most accurate, SuperMimic's seeds the closer together ([both
    sets](../../benchmarks/wuji_piano/results_a100.md#results)).

- **Selection:** each algorithm got the same screen from its starting configuration: the horizon (3 or 8) and three of
  its own settings, 16 configurations at one seed, then per horizon the two best and the starting configuration at two
  more ([the screen](../../benchmarks/wuji_piano/results_a100.md#the-settings-screen)). SuperMimic needed a discount of 0.95
  in place of 0.99.

    A step's reward is at most 1, so a return is at most 100 at 0.99 and 20 at 0.95. In the starting configuration
    (0.99, horizon 3) the critic's estimates passed that bound on all three seeds (validation F1 0.17); at 0.95 they
    stayed within it in every run (0.82 with the gradient decay 0.95).

- **What the screen did not vary:** the settings both algorithms share (the weights of the loss's and the reward's
  terms, the learning rates and their schedule, the update counts, the world model's constants) come from the
  contributed study, where a pilot run of SuperTrack preceded its runs and SuperMimic's followed them; SuperMimic took
  them with the library's default discount and critic.

    Of the screened settings, the gradient decay, which `ndm-train` offers to both algorithms, is SuperMimic's alone in
    this trainer and is in both of its selections; the reach term's weight, part of both objectives, was varied for
    SuperTrack only and not selected.

- **As the simulator:** at 4,096 worlds the world model steps 46.2 M world-steps/s with its networks in bf16, 1,530
  times MuJoCo Warp's 30,213 for a control step (10 physics steps of the full scene).

    It steps only the policy's observed state, 192 numbers: a due key's predicted depth is off by 0.15 / 0.19 / 0.26 of
    its travel after 1 / 3 / 10 steps with SuperTrack's horizon-3 model, 0.16 / 0.19 / 0.32 with SuperMimic's, and least
    with SuperMimic's horizon-8 model, 0.09 / 0.10 / 0.13 ([speed and
    errors](../../benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator)).

Anna Mei's study ran both starting configurations on one RTX 3060 (seeds 0-2, the same budget): SuperTrack
0.8490 ± 0.0705 and SuperMimic 0.4123 ± 0.2090, SuperMimic there with the library's default discount (0.99) and critic
settings, untuned on this task.
[Every seed, the settings screen and the world model's speed](../../benchmarks/wuji_piano/results_a100.md)

## Commands

```bash
pip install -e '.[hand,contacts,render]'               # MuJoCo-Warp; the render extra for the video
python benchmarks/wuji_piano/download_assets.py          # the Wuji hands and the keyboard at pinned revisions into data/wuji_piano

# seeds 0-2 of each algorithm (benchmarks/wuji_piano/run.sh passes the trainer's options), then replay seed 0 and render it
benchmarks/wuji_piano/run.sh supertrack logs/piano_st --horizon 3 --st-reg 0.01
benchmarks/wuji_piano/run.sh supermimic logs/piano_sm --horizon 3 --gamma 0.95 --bptt-decay 0.95
benchmarks/wuji_piano/run.sh replay logs/piano_replay logs/piano_st/seed0/last.pt --eval-starts 32
HANDS=data/wuji_piano/wuji-description-c2cd7f8d1ef8b6dc8cb907c17daa5a88b4442d95/hand2/hand2_beta2/body/mjcf
MUJOCO_GL=egl python benchmarks/wuji_piano/render_fur_elise.py --song ode_to_joy --background light --hand-dir $HANDS \
       --keyboard data/wuji_piano/keyboard/piano.xml --rollout logs/piano_replay/seed0/rollout.npz --out piano.mp4
```

[Setup and reproduction](../../benchmarks/wuji_piano/README.md#commands)

## Setup

Two floating Wuji Hand 2 beta2 hands play Eden's 90 BPM arrangement of *Ode to Joy*: 15 melody notes and four held bass
notes, two pitches due together on 164 of the 230 control frames, 11.5 s with a one-second lead-in.
[Benchmark, commands and results](../../benchmarks/wuji_piano/README.md)

| Component | Configuration |
|---|---|
| Physics | MuJoCo-Warp at 200 Hz, gravity-compensated hands and 88 independently hinged passive keys |
| Controls | 20 finger targets and six wrist pose targets per hand at 20 Hz: 52 independent controls |
| Observation | 52 actuator positions, their last changes, 88 key depths and the previous action |
| Score | the current 88-key target and the next ten, without fingering or hand assignments |
| World model | `PianoDynamics` (`ndm_gym/worldmodels/piano.py`), task-specific and the same for both algorithms, not the library's acceleration or increment model: a polynomial fit of the fingertip geometry and hand-set contact constants, with residual networks for the actuators and the keys |
| Training | SuperTrack and SuperMimic through the hand trainers' updates, real transitions from 32 GPU worlds, 102,400 per run |
| Evaluation | the last checkpoint, 256 fixed starts including the nominal one, the whole song, without exploration |
