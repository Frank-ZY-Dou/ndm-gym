# Partner dance

Contributed by [Anna Deng](https://github.com/annadeng8) ([#22](https://github.com/Frank-ZY-Dou/ndm-gym/pull/22)).

Two G1s in one scene dance hand in hand on seven InterHuman clips (CC BY-NC-SA 4.0, not redistributed): in closed holds, at
arm's length and through turns under the joined hands. One policy per clip controls both.

**Within 15,000 iterations, the grip and the shared state raise the hold share of both algorithms, SuperTrack's from
66.3 to 86.6 % † and SuperMimic's from 71.8 to 93.4 % †, the mean of seven dances; with them, the two algorithms are
level by the benchmark's rule.**

| goal | configuration | result |
|---|---|---|
| highest hold share | `--config two-g1-hold-supertrack`, `--config two-g1-hold-supermimic` (level) | mean of the seven dances: SuperTrack 86.6 ± 5.5 % †, SuperMimic 93.4 ± 1.1 % †; both robots up in 63 / 63 of 63 evaluations; within 15,000 iterations (seeds 6-8, NVIDIA A100-SXM4-80GB) |
| lowest global MPJPE | `--config two-g1-hold-supertrack`, `--config two-g1-hold-supermimic` (level) | mean of the seven dances: SuperTrack 133.4 ± 13.6 mm †, SuperMimic 156.5 ± 12.7 mm †; both robots up in 63 / 63 of 63 evaluations; within 15,000 iterations (seeds 6-8, NVIDIA A100-SXM4-80GB) |

- `--config` takes the name; add `--motion_dir`, a clip joined by `tools/join_hands.py`. MLP world models, one policy per clip.
- **Runs:** seeds 6-8, each run alone on one A100 80GB SXM4, at most 15,000 iterations. One stop rule for both algorithms, fixed
  before the runs, picks the checkpoint ([rules](../../benchmarks/g1_partner_dance/README.md#rules)).

## Results

Hold share: of the frames in which the reference holds hands, those in which the robots' held hands are within 5 cm. A pair that
falls holds nothing from there on. Global MPJPE is in the world frame, root-relative MPJPE relative to each robot's root position
([all measures](../leaderboard.md#what-the-errors-mean)). The pair offset is where the second robot stands, seen from the first.

The mean of the seven dances:

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **with the grip and the shared state** | | |
| hold share, %&nbsp;↑ | 86.6 ± 5.5 † | 93.4 ± 1.1 † |
| global MPJPE, mm&nbsp;↓ | 133.4 ± 13.6 † | 156.5 ± 12.7 † |
| root-relative MPJPE, mm&nbsp;↓ | 25.4 ± 1.5 † | 28.0 ± 0.7 † |
| pair offset error, mm&nbsp;↓ | 101.1 ± 32.1 † | 66.0 ± 3.3 † |
| evaluations with both robots up, of 63&nbsp;↑ | 63 † | 63 † |
| **neither** | | |
| hold share, %&nbsp;↑ | 66.3 ± 6.1 | 71.8 ± 5.1 |
| global MPJPE, mm&nbsp;↓ | 189.1 ± 33.8 | 180.5 ± 12.5 |
| root-relative MPJPE, mm&nbsp;↓ | 28.5 ± 0.4 | **25.7 ± 0.9** |
| pair offset error, mm&nbsp;↓ | 174.7 ± 53.8 | 147.3 ± 18.5 |
| evaluations with both robots up, of 63&nbsp;↑ | 63 | 63 |

Seeds 6-8, each seed the mean of its seven dances, each dance the mean of three evaluations from the clip's first frame. **Bold**: the
better value, where the two ranges (mean ± standard deviation) do not overlap.

**†** not final: runs in it reached the cap of 15,000 iterations before the stop rule stopped them. Values with † have no bold.

"Neither" is the path of [Two G1s](two_g1s.md) on the same clips with two settings changed: 15,000 iterations instead of
9,396 for both algorithms, and `--lr 2e-4` instead of 4e-4 for SuperMimic, the tuning round's pick. That round ran with
both parts; neither and each part alone had none.

In the text, one number is higher or lower than another only where every seed of the one is beyond every seed of the other; otherwise the
two are level.

The hold share dance by dance, %&nbsp;↑:

| dance | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |
|---|---:|---:|---:|---:|
| 1922 | 98.1 ± 3.3 | 73.8 ± 35.5 | 91.5 ± 9.2 | 93.6 ± 3.9 |
| 2203 | 29.8 ± 18.2 | 90.8 ± 9.0 † | 13.1 ± 13.0 | 89.8 ± 5.2 |
| 2257 | 54.8 ± 8.7 | 91.7 ± 1.6 | 62.7 ± 5.4 | 86.6 ± 3.2 |
| 6735 | 97.8 ± 2.5 | 100.0 ± 0.0 | 96.9 ± 3.4 | 99.5 ± 0.8 |
| 1995 | 66.0 ± 26.7 | 94.6 ± 3.6 | 80.9 ± 3.9 | 92.2 ± 3.0 † |
| 2255 | 30.1 ± 2.6 | 72.2 ± 41.5 | 83.0 ± 6.6 | 94.7 ± 1.0 |
| 2544 | 87.3 ± 14.3 | 83.3 ± 9.3 | 74.7 ± 14.1 | 97.4 ± 1.1 |
| mean of the seven | 66.3 ± 6.1 | 86.6 ± 5.5 † | 71.8 ± 5.1 | 93.4 ± 1.1 † |

[Training time per iteration](../speed.md#time-per-training-iteration) covers clips 1995 and 2255.
The [full results](../../benchmarks/g1_partner_dance/results.md) give every measure and seed, including the grip and the shared state each alone.

**In short:** what follows holds within 15,000 iterations.

- **Both parts, against neither:** the hold share is higher on three of the seven dances for SuperTrack and on five for
  SuperMimic, and level on the others; the global MPJPE is lower on three and on two dances, and higher on one, 2255
  with SuperMimic (111.5 against 77.4 mm).
- **Each part alone,** on 1995 and 2255: each raises the hold share on one of the two dances for each algorithm. With
  both parts, the hold share is level with the shared state alone on both.
- **From 2255's first turn on,** SuperTrack's hold share is 3.9 % with neither, 7.0 % † with the shared state alone,
  78.7 % with the grip alone and 65.3 % with both, SuperMimic's 79.1, 92.7 †, 52.4 and 96.7 %.
- **Seed by seed, with both parts:** one of SuperTrack's three seeds has a hold share of 32.8 % on 1922 and one of
  24.4 % on 2255, the other seeds of the two algorithms there 90.0 to 98.2 %. Against neither, SuperTrack's hold share is
  level on both dances, SuperMimic's level on 1922 and higher on 2255.
- **The two algorithms, with both parts:** level in hold share, global MPJPE and pair offset error; the root-relative
  MPJPE is lower for SuperTrack (25.4 † against 28.0 † mm).
- **Motion:** with both parts, 12.5 † and 16.4 † % of the robots' velocity power is above 5 Hz (SuperTrack / SuperMimic),
  with neither 13.1 and 16.2 %; of the reference's, which itself shakes, 37.4 %. Every run is within the bounds of the
  [motion check](../../benchmarks/g1_partner_dance/results.md#motion-check), which are multiples of the reference's
  numbers and so wide here.

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/partner_dance/grid.webp" alt="two G1s dancing hand in hand on seven InterHuman clips" width="100%"/></p>
<p align="center"><i>With the grip and the shared state (<code>two-g1-hold-supertrack</code>, <code>two-g1-hold-supermimic</code>): per dance, of the six runs of the two algorithms, the one with the lowest global MPJPE. Shown is one recorded evaluation of its stop's checkpoint, with that evaluation's hold share and global MPJPE over the whole dance.<br>1922: SuperMimic, seed 7, 97.7 %, 64.3 mm; 2203: SuperTrack, seed 7, 96.0 % †, 348.9 mm †; 2257: SuperTrack, seed 6, 91.9 %, 79.1 mm; 6735: SuperTrack, seed 7, 100.0 %, 34.3 mm; 1995: SuperTrack, seed 7, 96.3 %, 49.0 mm; 2255: SuperMimic, seed 7, 97.1 %, 56.0 mm; 2544: SuperTrack, seed 6, 63.6 %, 78.3 mm.<br>The blue ghosts are the references. 1922 is 2.6 s long and holds its last frame.</i></p>

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/partner_dance/versions_2255.webp" alt="the four versions of both algorithms on InterHuman clip 2255, through the partners' first change of places" width="100%"/></p>
<p align="center"><i>Clip 2255 from 2.5 to 8.5 s, through the partners' first change of places (3.46 s): per version, of its three seeds, the run with the lowest global MPJPE, recorded in the same way.<br>From left to right, SuperTrack: seed 7, 37.8 %, 132.8 mm | seed 6, 33.9 % †, 139.7 mm † | seed 8, 93.2 %, 117.6 mm | seed 8, 93.8 %, 100.1 mm; SuperMimic: seed 6, 89.5 %, 68.3 mm | seed 7, 100.0 % †, 70.0 mm † | seed 8, 100.0 %, 83.2 mm | seed 7, 97.1 %, 56.0 mm.</i><br><sub>Renders of InterHuman clips 1922, 2203, 2257, 6735, 1995, 2255 and 2544 (CC BY-NC-SA 4.0), retargeted to the G1, with the held hands joined; shared under that license, not the MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## How the configurations were reached

- **Start:** the [Two G1s](two_g1s.md) configurations with the grip (`--grip`) and one state for the pair (`--shared_state`), to 15,000
  iterations.
- **One tuning round:** each configuration as it was, and with each of four single changes, on 1995 and 2255 with seed 5, outside the
  results' seeds: the same number of runs and one rule for both algorithms
  ([the round's results](../../benchmarks/g1_partner_dance/results.md#the-tuning-round)).

| configuration | from Two G1s' | the tuning round's single changes | the round's pick |
|---|---|---|---|
| `two-g1-hold-supertrack` | `two-g1-supertrack` with `--grip --shared_state`, to 15,000 iterations | `--st_fail_w 10`, `--st_balance_w 2`, `--lr 2e-4`, `--imag_start_perturb 0.3` | none |
| `two-g1-hold-supermimic` | `two-g1-supermimic` with `--grip --shared_state --lr 2e-4`, to 15,000 iterations | `--reward_std_scale 0.5`, `--action_noise 0.2`, `--lr 2e-4`, `--imag_start_perturb 0` | `--lr 2e-4` |

- **Mirroring:** every run keeps the recipe's `--wm_mirror 0.5`, which mirrors gripped pairs too; none trains without it, so its effect on
  the hold is not measured.
- **Runs:** none of the 108 broke ([how they were made](../../benchmarks/g1_partner_dance/results.md#how-the-runs-were-made)).

## Commands

```bash
# a two-person clip retargeted to two G1s: tools/convert_interhuman.py, as on the Two G1s page; then the reference pass, which brings the
# held hands within 1 cm where the clip holds them and marks where the grip may close
python tools/join_hands.py data/interhuman/interhuman_2255.npz --out data/interhuman_hold/interhuman_2255.npz

ndm-train --config two-g1-hold-supertrack --motion_dir data/interhuman_hold/interhuman_2255.npz --seed 6 --log_dir logs/hold_st
ndm-train --config two-g1-hold-supermimic --motion_dir data/interhuman_hold/interhuman_2255.npz --seed 6 --log_dir logs/hold_sm

# <run>: hold_st or hold_sm. Three evaluations from the clip's first frame, with the hold share, the pair offset error and the grip's
# measures; --turn adds the hold share from that second of the clip on
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip --motion_dir data/interhuman_hold/interhuman_2255.npz \
         --turn 3.46 --repeats 3 --out_json <run>.json
# one recorded evaluation and its video
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip --motion_dir data/interhuman_hold/interhuman_2255.npz \
         --record dance.npz
MUJOCO_GL=egl python tools/render.py dance.npz dance.mp4 --pair --seconds 12

# the results' 108 commands, and the tables from their records
python benchmarks/g1_partner_dance/summarize.py results --commands
python benchmarks/g1_partner_dance/summarize.py results
```

## Setup

- **Grip** (`--grip`): a ball joint between the held hands, switched on where the reference holds them and the hands are within 5 cm, and
  let go past 100 N, about 30 % of a G1's weight. In training and in evaluation; the networks have the same inputs with and without it,
  so none sees whether it holds.
- **One state for the pair** (`--shared_state`): the two robots are one input of the world model and of the policy, and each robot
  observes where its partner is. Without it, as on the Two G1s page, each robot's part is computed from its own state.
- **Clips:** the seven, of 21 retargeted clips of people dancing with their hands, whose held hands are within 5 cm for at least 2.5 s
  ([each clip](../../benchmarks/g1_partner_dance/README.md#task)).
- **Diverged physics:** a training episode whose simulation diverges ends there, and the robots start again
  ([rules](../../benchmarks/g1_partner_dance/README.md#rules)).

InterHuman (CC BY-NC-SA 4.0) and SMPL are not redistributed: `tools/convert_interhuman.py` retargets a clip with HoloMotion's
HoloRetarget, as for Two G1s.

Rules, tuning round, every measure and seed: [`benchmarks/g1_partner_dance/`](../../benchmarks/g1_partner_dance/README.md); records:
[`a100_runs/`](../../benchmarks/g1_partner_dance/a100_runs/README.md).
