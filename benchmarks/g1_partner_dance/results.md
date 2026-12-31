# Partner dancing with a hand hold: results

Contributed by [Anna Deng](https://github.com/annadeng8) ([#22](https://github.com/Frank-ZY-Dou/ndm-gym/pull/22)).

| goal | configuration | result |
|---|---|---|
| highest hold share | `--config two-g1-hold-supertrack`, `--config two-g1-hold-supermimic` (level) | mean of the seven dances: SuperTrack 86.6 ± 5.5 % †, SuperMimic 93.4 ± 1.1 % †; both robots up in 63 / 63 of 63 evaluations; within 15,000 iterations (seeds 6-8, NVIDIA A100-SXM4-80GB) |
| lowest global MPJPE | `--config two-g1-hold-supertrack`, `--config two-g1-hold-supermimic` (level) | mean of the seven dances: SuperTrack 133.4 ± 13.6 mm †, SuperMimic 156.5 ± 12.7 mm †; both robots up in 63 / 63 of 63 evaluations; within 15,000 iterations (seeds 6-8, NVIDIA A100-SXM4-80GB) |

**With the grip and the shared state, within 15,000 iterations, the mean hold share of the seven dances is higher for
both algorithms, 86.6 † and 93.4 † % against 66.3 and 71.8 % (SuperTrack / SuperMimic), and the mean global MPJPE is
lower, 133.4 † and 156.5 † mm against 189.1 and 180.5 mm.** On single dances the hold share is higher or level, and the
global MPJPE is lower or level but for 2255 with SuperMimic, where it is higher. With both, the two algorithms are level
in the two means by the benchmark's rule; the mean root-relative MPJPE is lower for SuperTrack (25.4 † against 28.0 †
mm).

All runs use the library's MLP world models, one policy per clip. Every value is the mean ± sample standard deviation
over training seeds 6-8, each seed the mean of three evaluations of its run's checkpoint at the stop, from the clip's
first frame and without exploration noise ([the measures](README.md#measures), [the rules](README.md#rules)); in [the
motion check](#motion-check), each seed is one more evaluation.

"Neither" is the path of [Two G1s](../g1_boxing/results.md) with two settings changed: 15,000 iterations instead of
9,396 for both algorithms, and `--lr 2e-4` instead of 4e-4 for SuperMimic, [the tuning round's](#the-tuning-round) pick.
"Both" is the task's configuration, with the grip and the shared state. The round ran with both parts; neither and each
part alone had none.

One number is called higher or lower than another only where every seed of the one is beyond every seed of the other; otherwise the
two are level.

- **†** not final: its runs, or some of the runs in its mean, reached the cap of 15,000 iterations before the stop rule
  stopped them, so a comparison with it holds within 15,000 iterations.

## The seven dances

Hold share (%): of the frames in which the reference holds hands, those in which the robots' held hands are within 5 cm.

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

A run's hold share can dip while it trains. In the stop rule's evaluations, between kept checkpoints 1,000 iterations apart,
it falls by more than 30 points 19 times in 8 of SuperTrack's 21 runs with the grip and the shared state, and 2 times in 2
of SuperMimic's 21; with neither, 16 times in 8 of 21 and 8 times in 5 of 21. Two runs with both parts stop in such a dip,
both SuperTrack's: seed 8 on 1922 (96.2 % at 7,000 iterations, 31.5 % at the stop, 95.1 % at 10,000) and seed 7 on 2255
(96.5 % at 4,000, 23.3 % at the stop, 97.5 % at 15,000). So the mean depends on when a run stops
([how the runs were made](#how-the-runs-were-made)).

Global MPJPE (mm), each robot's over its own steps until it ends or falls, the mean of the two:

| dance | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |
|---|---:|---:|---:|---:|
| 1922 | 71.3 ± 4.3 | 100.0 ± 33.1 | 80.8 ± 9.6 | 88.6 ± 29.0 |
| 2203 | 685.7 ± 156.4 | 338.4 ± 42.1 † | 727.3 ± 45.5 | 607.7 ± 32.1 |
| 2257 | 191.4 ± 40.4 | 94.4 ± 14.7 | 214.3 ± 61.3 | 115.4 ± 21.1 |
| 6735 | 39.8 ± 3.1 | 37.0 ± 3.1 | 40.7 ± 4.7 | 47.4 ± 11.6 |
| 1995 | 80.7 ± 25.0 | 52.2 ± 5.2 | 60.9 ± 7.5 | 58.2 ± 1.0 † |
| 2255 | 194.1 ± 75.1 | 235.7 ± 160.4 | 77.4 ± 9.6 | 111.5 ± 22.1 |
| 2544 | 60.6 ± 10.7 | 75.8 ± 27.7 | 61.7 ± 6.0 | 66.6 ± 13.0 |
| mean of the seven | 189.1 ± 33.8 | 133.4 ± 13.6 † | 180.5 ± 12.5 | 156.5 ± 12.7 † |

With both, by that rule and within 15,000 iterations:

- **Hold share:** higher on 2203, 2257 and 1995 for both algorithms, on 2255 and 2544 for SuperMimic too; level on the
  others. One of SuperTrack's three seeds has a hold share of 32.8 % on 1922 and one of 24.4 % on 2255, the other seeds
  of the two algorithms there 90.0 to 98.2 %.
- **Global MPJPE:** lower on 2203 and 2257 for both algorithms, on 1995 for SuperTrack too; higher on 2255 for
  SuperMimic; level on the others.
- **Root-relative MPJPE:** lower on 2257 for both algorithms, on 2203 for SuperTrack too; higher on 1995 and 2544 for
  both, on 2255 for SuperMimic too; level on the others. The mean of the seven is lower for SuperTrack (25.4 † against
  28.5 mm) and higher for SuperMimic (28.0 † against 25.7 mm).
- **Pair offset error:** lower on 2203 for both algorithms, on 2257 and 1995 for SuperTrack too; higher on 1922 for
  SuperTrack; level on the others. The mean of the seven is level for SuperTrack and lower for SuperMimic.

The other measures: how often both robots stay up, the root-relative MPJPE, and the pair offset error:

| dance | measure | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |
|---|---|---:|---:|---:|---:|
| 1922 | both stay up (of 9) | 9 | 9 | 9 | 9 |
| 1922 | root-relative MPJPE (mm) | 31.3 ± 1.0 | 33.4 ± 2.1 | 37.9 ± 1.1 | 38.1 ± 3.0 |
| 1922 | pair offset error (mm) | 76.3 ± 18.0 | 166.6 ± 81.9 | 67.8 ± 2.1 | 81.0 ± 32.4 |
| 2203 | both stay up (of 9) | 9 | 9 † | 9 | 9 |
| 2203 | root-relative MPJPE (mm) | 67.0 ± 9.9 | 42.1 ± 3.8 † | 39.1 ± 5.0 | 38.5 ± 3.8 |
| 2203 | pair offset error (mm) | 494.9 ± 230.4 | 71.3 ± 10.6 † | 639.1 ± 100.1 | 81.3 ± 20.8 |
| 2257 | both stay up (of 9) | 9 | 9 | 9 | 9 |
| 2257 | root-relative MPJPE (mm) | 33.2 ± 3.4 | 23.8 ± 0.3 | 32.0 ± 1.4 | 28.8 ± 0.5 |
| 2257 | pair offset error (mm) | 100.1 ± 18.5 | 34.0 ± 1.3 | 75.4 ± 19.3 | 58.8 ± 4.7 |
| 6735 | both stay up (of 9) | 9 | 9 | 9 | 9 |
| 6735 | root-relative MPJPE (mm) | 12.9 ± 0.4 | 12.0 ± 0.5 | 15.9 ± 1.1 | 19.6 ± 2.9 |
| 6735 | pair offset error (mm) | 37.6 ± 7.0 | 37.6 ± 2.2 | 33.9 ± 11.0 | 37.2 ± 11.3 |
| 1995 | both stay up (of 9) | 9 | 9 | 9 | 9 † |
| 1995 | root-relative MPJPE (mm) | 13.6 ± 0.3 | 16.3 ± 0.9 | 18.3 ± 0.8 | 22.0 ± 1.2 † |
| 1995 | pair offset error (mm) | 88.0 ± 37.2 | 46.1 ± 5.2 | 56.3 ± 11.7 | 50.4 ± 9.3 † |
| 2255 | both stay up (of 9) | 9 | 9 | 9 | 9 |
| 2255 | root-relative MPJPE (mm) | 30.8 ± 6.1 | 36.8 ± 8.0 | 22.2 ± 1.1 | 29.0 ± 0.7 |
| 2255 | pair offset error (mm) | 346.4 ± 205.1 | 260.5 ± 268.8 | 98.3 ± 12.9 | 101.9 ± 34.5 |
| 2544 | both stay up (of 9) | 9 | 9 | 9 | 9 |
| 2544 | root-relative MPJPE (mm) | 10.7 ± 0.6 | 13.7 ± 0.7 | 14.9 ± 0.5 | 19.8 ± 1.8 |
| 2544 | pair offset error (mm) | 79.7 ± 20.8 | 91.3 ± 28.4 | 60.5 ± 12.1 | 51.5 ± 5.7 |
| all seven | both stay up (of 63) | 63 | 63 † | 63 | 63 † |
| mean of the seven | root-relative MPJPE (mm) | 28.5 ± 0.4 | 25.4 ± 1.5 † | 25.7 ± 0.9 | 28.0 ± 0.7 † |
| mean of the seven | pair offset error (mm) | 174.7 ± 53.8 | 101.1 ± 32.1 † | 147.3 ± 18.5 | 66.0 ± 3.3 † |

## What the grip and the shared state add

**Within 15,000 iterations, each part alone raises the hold share on one of the two dances for each algorithm: the
shared state on 1995 for SuperTrack and on 2255 for SuperMimic, the grip on 2255 for SuperTrack and on 1995 for
SuperMimic.** With both parts, the hold share is level with the shared state alone on both dances, and higher than with
the grip alone on one, 2255 with SuperMimic.

"In the turn" is the hold share in 1995's twirl (4.1-6.3 s), and on 2255 from the partners' first change of places
(3.46 s) to the clip's end.

| algorithm | dance | version | hold share (%) | in the turn (%) | pair offset error (mm) | global MPJPE (mm) | root-relative MPJPE (mm) | both stay up |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SuperTrack | 1995 | neither | 66.0 ± 26.7 | 72.1 ± 13.6 | 88.0 ± 37.2 | 80.7 ± 25.0 | 13.6 ± 0.3 | 9 of 9 |
| SuperTrack | 1995 | the shared state alone | 89.2 ± 5.3 | 91.0 ± 3.3 | 60.0 ± 5.8 | 54.1 ± 2.3 | 13.5 ± 0.6 | 9 of 9 |
| SuperTrack | 1995 | the grip alone | 83.5 ± 8.0 | 83.6 ± 1.3 | 94.0 ± 27.6 | 102.9 ± 37.4 | 19.8 ± 1.0 | 9 of 9 |
| SuperTrack | 1995 | both | 94.6 ± 3.6 | 97.5 ± 4.3 | 46.1 ± 5.2 | 52.2 ± 5.2 | 16.3 ± 0.9 | 9 of 9 |
| SuperTrack | 2255 | neither | 30.1 ± 2.6 | 3.9 ± 3.1 | 346.4 ± 205.1 | 194.1 ± 75.1 | 30.8 ± 6.1 | 9 of 9 |
| SuperTrack | 2255 | the shared state alone | 32.9 ± 3.0 † | 7.0 ± 4.2 † | 191.3 ± 26.8 † | 136.9 ± 16.1 † | 27.4 ± 2.4 † | 9 of 9 † |
| SuperTrack | 2255 | the grip alone | 82.3 ± 23.8 | 78.7 ± 35.5 | 195.3 ± 161.1 | 173.6 ± 63.4 | 33.4 ± 1.0 | 9 of 9 |
| SuperTrack | 2255 | both | 72.2 ± 41.5 | 65.3 ± 55.5 | 260.5 ± 268.8 | 235.7 ± 160.4 | 36.8 ± 8.0 | 9 of 9 |
| SuperMimic | 1995 | neither | 80.9 ± 3.9 | 95.7 ± 7.5 | 56.3 ± 11.7 | 60.9 ± 7.5 | 18.3 ± 0.8 | 9 of 9 |
| SuperMimic | 1995 | the shared state alone | 88.0 ± 4.1 † | 97.8 ± 3.7 † | 39.2 ± 5.3 † | 51.0 ± 5.4 † | 17.6 ± 0.4 † | 9 of 9 † |
| SuperMimic | 1995 | the grip alone | 91.2 ± 5.4 | 91.0 ± 11.3 | 59.8 ± 13.3 | 65.0 ± 10.6 | 25.1 ± 1.5 | 9 of 9 |
| SuperMimic | 1995 | both | 92.2 ± 3.0 † | 93.6 ± 11.0 † | 50.4 ± 9.3 † | 58.2 ± 1.0 † | 22.0 ± 1.2 † | 9 of 9 † |
| SuperMimic | 2255 | neither | 83.0 ± 6.6 | 79.1 ± 9.2 | 98.3 ± 12.9 | 77.4 ± 9.6 | 22.2 ± 1.1 | 9 of 9 |
| SuperMimic | 2255 | the shared state alone | 92.7 ± 4.6 † | 92.7 ± 4.5 † | 83.8 ± 2.1 † | 92.4 ± 21.5 † | 23.4 ± 0.4 † | 9 of 9 † |
| SuperMimic | 2255 | the grip alone | 62.6 ± 17.0 | 52.4 ± 18.9 | 157.3 ± 40.0 | 113.8 ± 11.3 | 28.9 ± 0.8 | 9 of 9 |
| SuperMimic | 2255 | both | 94.7 ± 1.0 | 96.7 ± 1.4 | 101.9 ± 34.5 | 111.5 ± 22.1 | 29.0 ± 0.7 | 9 of 9 |

The versions compared by the rule above; a measure that a cell does not name is level:

| versions | SuperTrack, 1995 | SuperTrack, 2255 | SuperMimic, 1995 | SuperMimic, 2255 |
|---|---|---|---|---|
| the shared state alone, against neither | higher: hold share, in the turn; lower: global MPJPE | lower: pair offset error † | lower: pair offset error † | higher: hold share, in the turn; lower: pair offset error † |
| the grip alone, against neither | higher: root-relative MPJPE | higher: hold share, in the turn | higher: hold share, root-relative MPJPE | higher: pair offset error, global MPJPE, root-relative MPJPE |
| both, against neither | higher: hold share, in the turn, root-relative MPJPE; lower: pair offset error, global MPJPE | level | higher: hold share, root-relative MPJPE † | higher: hold share, in the turn, global MPJPE, root-relative MPJPE |
| both, against the shared state alone | higher: root-relative MPJPE; lower: pair offset error | level † | higher: global MPJPE, root-relative MPJPE † | higher: root-relative MPJPE † |
| both, against the grip alone | higher: in the turn; lower: pair offset error, global MPJPE, root-relative MPJPE | level | lower: root-relative MPJPE † | higher: hold share, in the turn |

In the turn on 2255 with neither, where each robot's part is computed from its own state, SuperTrack's pairs hold hands
in 3.9 % of the hold frames and SuperMimic's in 79.1 %. With the shared state alone it is 7.0 † and 92.7 † %, with the
grip alone 78.7 and 52.4 %, with both 65.3 and 96.7 %. Seed by seed, SuperTrack's pairs with both hold in 100.0, 1.3 and
94.8 % there and SuperMimic's in 98.1, 95.3 and 96.7 %: by the rule, both against neither is level for SuperTrack and
higher for SuperMimic. The shared state alone lowers the pair offset error on this clip for both algorithms (191.3 †
against 346.4 mm, and 83.8 † against 98.3 mm).

## The grip

| algorithm | version | dance | share gripped (%) | releases | force, median (N) | force, 99th percentile (N) |
|---|---|---|---:|---:|---:|---:|
| SuperTrack | the grip alone | 1995 | 58.2 ± 5.5 | 2.1 ± 0.8 | 19.6 ± 8.5 | 99.1 ± 5.4 |
| SuperTrack | the grip alone | 2255 | 80.0 ± 22.4 | 0.9 ± 0.2 | 19.4 ± 2.0 | 82.6 ± 2.6 |
| SuperTrack | both | 1922 | 55.6 ± 47.5 | 1.0 ± 0.0 | 55.9 ± 68.1 | 67.8 ± 57.9 |
| SuperTrack | both | 2203 | 88.4 ± 7.9 † | 0.4 ± 0.4 † | 18.0 ± 2.9 † | 61.8 ± 15.1 † |
| SuperTrack | both | 2257 | 90.5 ± 1.4 | 0.0 ± 0.0 | 24.8 ± 0.9 | 72.7 ± 2.1 |
| SuperTrack | both | 6735 | 99.3 ± 0.0 | 0.0 ± 0.0 | 19.4 ± 1.1 | 48.6 ± 1.7 |
| SuperTrack | both | 1995 | 67.1 ± 11.7 | 1.7 ± 0.6 | 17.8 ± 3.3 | 86.8 ± 16.2 |
| SuperTrack | both | 2255 | 70.5 ± 42.0 | 1.0 ± 0.0 | 18.7 ± 1.7 | 76.5 ± 14.9 |
| SuperTrack | both | 2544 | 82.5 ± 9.5 | 0.3 ± 0.3 | 19.3 ± 3.8 | 59.2 ± 8.1 |
| SuperMimic | the grip alone | 1995 | 83.5 ± 8.5 | 1.3 ± 0.6 | 20.2 ± 3.4 | 86.0 ± 12.5 |
| SuperMimic | the grip alone | 2255 | 61.2 ± 18.1 | 1.0 ± 0.6 | 19.3 ± 0.9 | 82.0 ± 5.8 |
| SuperMimic | both | 1922 | 80.5 ± 7.9 | 1.0 ± 0.0 | 23.3 ± 1.2 | 56.1 ± 18.6 |
| SuperMimic | both | 2203 | 86.2 ± 3.3 | 0.8 ± 0.7 | 15.5 ± 1.3 | 62.6 ± 13.4 |
| SuperMimic | both | 2257 | 79.4 ± 7.0 | 1.9 ± 1.6 | 23.5 ± 0.9 | 91.7 ± 6.6 |
| SuperMimic | both | 6735 | 95.3 ± 6.9 | 0.3 ± 0.6 | 24.3 ± 11.7 | 65.7 ± 29.1 |
| SuperMimic | both | 1995 | 69.5 ± 10.2 † | 1.3 ± 0.6 † | 16.8 ± 1.5 † | 89.6 ± 9.7 † |
| SuperMimic | both | 2255 | 91.0 ± 5.2 | 1.3 ± 0.6 | 17.2 ± 1.8 | 83.3 ± 7.4 |
| SuperMimic | both | 2544 | 96.9 ± 1.0 | 0.1 ± 0.2 | 16.6 ± 2.0 | 46.2 ± 9.4 |

Of the setups' means: the grip lets go 0.0 to 2.1 times in an evaluation. The median of its force is 15.5 to 24.8 N, 5
to 8 % of a G1's weight of 327 N, but for SuperTrack on 1922 (55.9 N), where one seed's hands are gripped in 0.8 % of
the hold frames. The 99th percentile is 46.2 to 99.1 N; past 100 N the grip lets go.

## Motion check

**All 108 runs are within the check's bounds, which are wide here, because the reference itself shakes:** 37.4 % of its
velocity power is above 5 Hz, against 4.8 % for the LAFAN1 clips of the
[H1 benchmark](../h1_lafan1_tracking/results.md#motion-check). The bounds are multiples of its numbers, and on 1922 and
2203 twice its share is more than 100 %, which no run can exceed. Of the robots' velocity power, 12.5 † and 16.4 † % is
above 5 Hz with both parts (SuperTrack / SuperMimic) and 13.1 and 16.2 % with neither, over the seven dances; the highest
by dance is on 1922, 23.1 and 31.4 % with both parts, 24.6 and 31.7 % with neither. Run by run, the jerk is 0.12 to 0.64
times the reference's, the share 0.16 to 0.71 times.

The numbers come from one more evaluation per run, apart from the three behind the other tables: a recorded one of its
checkpoint at the stop, from the clip's first frame and without exploration noise. They stand beside those of the
reference's same frames and take a pair's two robots together (`motion.py`, the same for both algorithms):

- **Jerk:** the RMS over the steps of a joint's third difference, over the time step cubed; its mean over the joints.
- **Velocity power above 5 Hz:** of the power of the joints' velocities, each joint's mean taken off, the share at
  frequencies above 5 Hz.
- **Steps at a joint's limit:** the share of the (step, joint) pairs within 1 % of the joint's range from a limit. "Where
  the reference is not": the share of all pairs at which the robot is at a limit and the reference's same frame is not at
  that one.
- **Foot slip:** over the steps at which a foot touches the floor at that step and the next, the horizontal displacement
  of its lowest point between the two.
- **Feet on the floor:** the share of the (step, foot) pairs at which the foot touches the floor at that step and the
  next. The reference's feet do so less often and slide farther: no floor holds them, and each robot's height is set once
  per clip, so that in 32 to 51 % of its frames neither foot reaches the floor.
- **× the reference's:** each dance's ratio, then the mean of the seven.

The measures and the bounds are the H1 benchmark's: a jerk of at most 1.5 times the reference's, a share above 5 Hz of at
most 2 times, and no more steps at a limit than the reference; the slip has no bound. The check was added after the runs
and changes no result.

| over the seven dances | the reference | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |
|---|---:|---:|---:|---:|---:|
| jerk (rad/s³) | 5,220 | 1,229 ± 10 | 1,175 ± 15 † | 1,508 ± 10 | 1,521 ± 47 † |
| jerk, × the reference's | 1 | 0.311 ± 0.001 | 0.302 ± 0.004 † | 0.358 ± 0.002 | 0.370 ± 0.006 † |
| velocity power above 5 Hz (%) | 37.4 | 13.1 ± 0.1 | 12.5 ± 0.1 † | 16.2 ± 0.0 | 16.4 ± 0.1 † |
| velocity power above 5 Hz, × the reference's | 1 | 0.372 ± 0.001 | 0.360 ± 0.003 † | 0.443 ± 0.005 | 0.459 ± 0.004 † |
| steps at a joint's limit (%) | 2.96 | 0.05 ± 0.01 | 0.03 ± 0.01 † | 0.06 ± 0.01 | 0.05 ± 0.01 † |
| steps at a limit where the reference is not (%) |  | 0.03 ± 0.01 | 0.01 ± 0.01 † | 0.04 ± 0.01 | 0.03 ± 0.00 † |
| foot slip (mm per step) | 4.67 | 1.17 ± 0.02 | 1.07 ± 0.05 † | 1.25 ± 0.03 | 1.32 ± 0.03 † |
| feet on the floor (%) | 26.7 | 71.1 ± 0.3 | 71.9 ± 0.2 † | 70.3 ± 0.3 | 73.4 ± 0.3 † |
| runs that pass (of 21) |  | 21 | 21 † | 21 | 21 † |

By the rule above and within 15,000 iterations:

- **Both parts, against neither,** in the means of the seven dances: the share above 5 Hz is lower for SuperTrack (12.5 †
  against 13.1 %) and higher for SuperMimic (16.4 † against 16.2 %), and so is the foot slip (1.07 † against 1.17 and
  1.32 † against 1.25 mm per step). The jerk is lower for SuperTrack (1,175 † against 1,229 rad/s³) and level for
  SuperMimic (1,521 † against 1,508 rad/s³); as a multiple of the reference's, it is lower (0.302 † against 0.311) and
  higher (0.370 † against 0.358). The steps at a limit are fewer for SuperTrack and level for SuperMimic. Dance by dance,
  SuperTrack's share is lower on 1922 and 6735 and level on the others; SuperMimic's is lower on 2203 and 2257, higher on
  6735, 1995 and 2255, and level on the others.
- **Each part alone, against neither,** on 1995 and 2255 (each seed's numbers are under [Every seed](#every-seed)): the
  grip raises the share on 1995 for both algorithms (7.1 against 6.6 % and 8.6 against 8.2 %), the shared state on 2255
  for SuperMimic (11.8 † against 10.4 %); the other shares are level. The jerk is higher in these three too, and for
  SuperMimic also with the shared state on 1995 and the grip on 2255; for SuperTrack with the shared state on 2255 it is
  lower.
- **The two algorithms,** with both parts as with neither: the mean jerk, share above 5 Hz and foot slip of the seven are
  lower for SuperTrack: 1,175 † against 1,521 † rad/s³, 12.5 † against 16.4 † % and 1.07 † against 1.32 † mm per step
  with both, 1,229 against 1,508 rad/s³, 13.1 against 16.2 % and 1.17 against 1.25 mm per step with neither.
- **Robot by robot:** both robots stay up in all 108 recordings, and each by itself is within the bounds too: its jerk is
  at most 0.85 times its reference's, its share at most 1.02 times. In no run are more than 0.27 % of the (step, joint)
  pairs at a limit, against 0.60 to 8.53 % in the references by dance.
- **The reference:** by dance, 18.7 to 62.7 % of its velocity power is above 5 Hz. The reference pass does not bring
  that in: by robot, the share is 9 to 66 % before the pass and after it. In 11 of the 14 robots' clips a joint turns by
  0.5 rad from one frame to the next, the retargeting's bound ([data audit](README.md#data-audit)).

By dance:

| dance | measure | the reference | SuperTrack, neither | SuperTrack, grip and shared state | SuperMimic, neither | SuperMimic, grip and shared state |
|---|---|---:|---:|---:|---:|---:|
| 1922 | jerk (rad/s³) | 7,616 | 1,700 ± 59 | 1,662 ± 75 | 2,163 ± 114 | 2,076 ± 213 |
| 1922 | velocity power above 5 Hz (%) | 62.7 | 24.6 ± 0.3 | 23.1 ± 0.4 | 31.7 ± 1.2 | 31.4 ± 1.1 |
| 1922 | foot slip (mm per step) | 8.20 | 1.48 ± 0.20 | 1.48 ± 0.14 | 2.02 ± 0.13 | 1.80 ± 0.09 |
| 2203 | jerk (rad/s³) | 7,228 | 1,702 ± 97 | 1,526 ± 60 † | 2,217 ± 149 | 2,114 ± 87 |
| 2203 | velocity power above 5 Hz (%) | 50.2 | 19.0 ± 1.3 | 17.7 ± 0.5 † | 24.0 ± 0.3 | 23.3 ± 0.1 |
| 2203 | foot slip (mm per step) | 4.90 | 1.21 ± 0.09 | 1.06 ± 0.03 † | 1.36 ± 0.13 | 1.40 ± 0.03 |
| 2257 | jerk (rad/s³) | 4,883 | 1,397 ± 24 | 1,225 ± 42 | 1,843 ± 15 | 1,745 ± 22 |
| 2257 | velocity power above 5 Hz (%) | 41.5 | 13.4 ± 0.3 | 12.5 ± 0.7 | 17.7 ± 0.4 | 16.4 ± 0.6 |
| 2257 | foot slip (mm per step) | 4.56 | 1.24 ± 0.05 | 1.18 ± 0.06 | 1.35 ± 0.05 | 1.81 ± 0.13 |
| 6735 | jerk (rad/s³) | 1,367 | 791 ± 18 | 734 ± 8 | 795 ± 6 | 860 ± 7 |
| 6735 | velocity power above 5 Hz (%) | 18.7 | 11.8 ± 0.1 | 11.4 ± 0.2 | 11.9 ± 0.3 | 13.2 ± 0.0 |
| 6735 | foot slip (mm per step) | 2.61 | 0.93 ± 0.01 | 0.70 ± 0.06 | 0.68 ± 0.05 | 0.88 ± 0.12 |
| 1995 | jerk (rad/s³) | 3,408 | 1,001 ± 13 | 1,045 ± 23 | 1,178 ± 12 | 1,283 ± 23 † |
| 1995 | velocity power above 5 Hz (%) | 24.8 | 6.6 ± 0.1 | 6.7 ± 0.2 | 8.2 ± 0.2 | 9.1 ± 0.4 † |
| 1995 | foot slip (mm per step) | 3.58 | 1.28 ± 0.04 | 1.22 ± 0.13 | 1.15 ± 0.04 | 1.11 ± 0.03 † |
| 2255 | jerk (rad/s³) | 10,544 | 1,361 ± 55 | 1,340 ± 112 | 1,692 ± 25 | 1,849 ± 119 |
| 2255 | velocity power above 5 Hz (%) | 44.4 | 7.5 ± 0.2 | 7.9 ± 0.8 | 10.4 ± 0.1 | 11.9 ± 1.1 |
| 2255 | foot slip (mm per step) | 7.05 | 1.44 ± 0.12 | 1.39 ± 0.12 | 1.75 ± 0.09 | 1.77 ± 0.11 |
| 2544 | jerk (rad/s³) | 1,494 | 649 ± 7 | 692 ± 44 | 670 ± 23 | 721 ± 16 |
| 2544 | velocity power above 5 Hz (%) | 19.2 | 8.5 ± 0.1 | 8.5 ± 0.3 | 9.3 ± 1.2 | 9.8 ± 0.8 |
| 2544 | foot slip (mm per step) | 1.76 | 0.59 ± 0.01 | 0.50 ± 0.04 | 0.46 ± 0.02 | 0.51 ± 0.06 |

## Time

| algorithm | version | ms per iteration, NVIDIA A100-SXM4-80GB | difference from neither |
|---|---|---:|---:|
| SuperTrack | neither | 146.7 ± 0.6 |  |
| SuperTrack | the shared state alone | 136.5 ± 0.4 | -10.3 (-7.0 %) |
| SuperTrack | the grip alone | 152.1 ± 1.3 | +5.3 (+3.6 %) |
| SuperTrack | both | 142.2 ± 0.9 | -4.6 (-3.1 %) |
| SuperMimic | neither | 129.9 ± 0.2 |  |
| SuperMimic | the shared state alone | 125.9 ± 0.4 | -4.0 (-3.0 %) |
| SuperMimic | the grip alone | 135.7 ± 0.6 | +5.9 (+4.5 %) |
| SuperMimic | both | 131.9 ± 0.5 | +2.0 (+1.6 %) |

On 1995 and 2255, the grip alone adds 3.6 and 4.5 % to the time per iteration (SuperTrack / SuperMimic) and the shared
state alone takes 7.0 and 3.0 % off; both together take 3.1 % off SuperTrack's and add 1.6 % to SuperMimic's. These are
the MLP world models' times: the Transformer's pair inputs have tests here, but no time and no result.

Training time to the stop, in minutes:

| dance | SuperTrack: neither | the shared state alone | the grip alone | both | SuperMimic: neither | the shared state alone | the grip alone | both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1922 | 27.9 ± 0.0 |  |  | 22.6 ± 0.0 | 29.1 ± 0.0 |  |  | 29.9 ± 0.0 |
| 2203 | 37.2 ± 0.0 |  |  | 36.2 ± 0.0 † | 20.0 ± 0.0 |  |  | 29.3 ± 0.0 |
| 2257 | 30.7 ± 0.0 |  |  | 29.9 ± 0.1 | 25.1 ± 0.1 |  |  | 35.2 ± 0.0 |
| 6735 | 19.8 ± 0.0 |  |  | 33.6 ± 0.0 | 26.3 ± 0.1 |  |  | 31.8 ± 0.0 |
| 1995 | 32.2 ± 0.0 | 25.4 ± 0.1 | 25.8 ± 0.1 | 29.0 ± 0.1 | 26.5 ± 0.3 | 31.9 ± 0.1 † | 29.9 ± 0.1 | 33.4 ± 0.1 † |
| 2255 | 36.8 ± 0.1 | 34.4 ± 0.1 † | 15.6 ± 0.3 | 17.1 ± 0.3 | 30.8 ± 0.4 | 31.7 ± 0.0 † | 32.1 ± 0.3 | 33.3 ± 0.2 |
| 2544 | 27.7 ± 0.1 |  |  | 16.1 ± 0.3 | 21.0 ± 0.3 |  |  | 23.3 ± 0.2 |

The times are to the stop, not engineered. The clock runs from the end of the warm-up collection, so the update steps'
compilation and their CUDA-graph capture are in it and the evaluations are not. The time per iteration is the median
over the log's 50-iteration intervals after the first 1,000 iterations.

## Every seed

Each cell gives seeds 6 / 7 / 8, each the mean of its run's three evaluations ([every evaluation](a100_runs/results/)).

| algorithm | version | dance | stop | hold share (%) | in the turn (%) | pair offset error (mm) | global MPJPE (mm) | root-relative MPJPE (mm) | both stay up (of 3) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| SuperTrack | neither | 1922 | 11,000 (rule) | 94.4 / 100.0 / 100.0 |  | 58.4 / 76.0 / 94.5 | 66.6 / 72.3 / 75.0 | 32.4 / 31.2 / 30.4 | 3 / 3 / 3 |
| SuperTrack | neither | 2203 | 15,000 (rule) | 15.6 / 23.5 / 50.2 |  | 594.6 / 658.8 / 231.5 | 815.7 / 729.2 / 512.1 | 56.3 / 76.1 / 68.5 | 3 / 3 / 3 |
| SuperTrack | neither | 2257 | 12,000 (rule) | 44.8 / 60.1 / 59.5 |  | 121.5 / 90.5 / 88.5 | 237.6 / 174.2 / 162.4 | 37.1 / 30.7 / 31.9 | 3 / 3 / 3 |
| SuperTrack | neither | 6735 | 8,000 (rule) | 98.3 / 95.2 / 100.0 |  | 30.9 / 36.9 / 45.0 | 38.3 / 43.5 / 37.8 | 12.8 / 13.3 / 12.5 | 3 / 3 / 3 |
| SuperTrack | neither | 1995 | 13,000 (rule) | 85.5 / 35.5 / 76.9 | 82.7 / 56.8 / 76.9 | 67.3 / 130.9 / 65.8 | 69.7 / 109.4 / 63.1 | 13.3 / 13.9 / 13.7 | 3 / 3 / 3 |
| SuperTrack | neither | 2255 | 15,000 (rule) | 27.1 / 31.4 / 31.7 | 0.3 / 6.1 / 5.2 | 583.2 / 226.5 / 229.3 | 272.4 / 122.8 / 187.3 | 37.6 / 25.9 / 28.8 | 3 / 3 / 3 |
| SuperTrack | neither | 2544 | 12,000 (rule) | 70.8 / 96.3 / 94.8 |  | 102.5 / 75.1 / 61.6 | 70.6 / 49.3 / 61.9 | 11.1 / 10.0 / 10.9 | 3 / 3 / 3 |
| SuperTrack | neither | mean of the seven |  | 62.4 / 63.1 / 73.3 |  | 222.6 / 185.0 / 116.6 | 224.4 / 185.8 / 157.1 | 28.7 / 28.7 / 28.1 | 21 / 21 / 21 of 21 |
| SuperTrack | the shared state alone | 1995 | 11,000 (rule) | 86.3 / 85.9 / 95.3 | 88.0 / 90.7 / 94.4 | 59.4 / 66.1 / 54.5 | 53.9 / 52.0 / 56.5 | 12.8 / 13.6 / 14.0 | 3 / 3 / 3 |
| SuperTrack | the shared state alone | 2255 | 15,000 (cap) † | 35.6 / 29.7 / 33.5 | 10.7 / 2.5 / 7.8 | 196.5 / 215.1 / 162.2 | 120.3 / 152.4 / 138.0 | 27.0 / 29.9 / 25.2 | 3 / 3 / 3 |
| SuperTrack | the grip alone | 1995 | 10,000 (rule) | 92.2 / 81.8 / 76.4 | 84.6 / 82.1 / 84.3 | 87.0 / 70.5 / 124.4 | 63.0 / 108.5 / 137.2 | 20.5 / 18.7 / 20.2 | 3 / 3 / 3 |
| SuperTrack | the grip alone | 2255 | 6,000 (rule) | 98.8 / 55.1 / 93.1 | 98.4 / 37.7 / 100.0 | 67.1 / 376.2 / 142.8 | 149.8 / 245.4 / 125.6 | 34.3 / 32.3 / 33.7 | 3 / 3 / 3 |
| SuperTrack | both | 1922 | 9,000 (rule) | 94.6 / 93.8 / 32.8 |  | 138.1 / 102.8 / 258.9 | 92.1 / 71.6 / 136.4 | 33.6 / 31.1 / 35.3 | 3 / 3 / 3 |
| SuperTrack | both | 2203 | 15,000 (cap) † | 80.4 / 95.5 / 96.4 |  | 83.4 / 66.9 / 63.7 | 347.1 / 292.6 / 375.4 | 39.2 / 46.3 / 40.7 | 3 / 3 / 3 |
| SuperTrack | both | 2257 | 12,000 (rule) | 92.0 / 89.9 / 93.1 |  | 33.3 / 35.5 / 33.3 | 80.1 / 93.8 / 109.4 | 23.6 / 23.6 / 24.2 | 3 / 3 / 3 |
| SuperTrack | both | 6735 | 14,000 (rule) | 100.0 / 100.0 / 100.0 |  | 36.1 / 36.6 / 40.1 | 36.6 / 34.2 / 40.3 | 12.6 / 11.8 / 11.7 | 3 / 3 / 3 |
| SuperTrack | both | 1995 | 12,000 (rule) | 97.3 / 95.9 / 90.5 | 92.6 / 100.0 / 100.0 | 40.1 / 48.8 / 49.4 | 49.6 / 48.7 / 58.2 | 15.6 / 17.3 / 16.0 | 3 / 3 / 3 |
| SuperTrack | both | 2255 | 7,000 (rule) | 98.2 / 24.4 / 93.9 | 100.0 / 1.3 / 94.8 | 62.8 / 566.6 / 152.2 | 172.1 / 418.1 / 116.9 | 29.8 / 45.6 / 35.0 | 3 / 3 / 3 |
| SuperTrack | both | 2544 | 7,000 (rule) | 88.1 / 89.2 / 72.6 |  | 82.6 / 68.3 / 123.1 | 55.8 / 64.2 / 107.5 | 13.5 / 13.1 / 14.4 | 3 / 3 / 3 |
| SuperTrack | both | mean of the seven | † | 93.0 / 84.1 / 82.8 |  | 68.1 / 132.2 / 103.0 | 119.1 / 146.2 / 134.9 | 24.0 / 27.0 / 25.3 | 21 / 21 / 21 of 21 |
| SuperMimic | neither | 1922 | 13,000 (rule) | 92.8 / 100.0 / 81.8 |  | 65.6 / 69.9 / 68.0 | 78.9 / 91.3 / 72.3 | 37.5 / 39.1 / 37.0 | 3 / 3 / 3 |
| SuperMimic | neither | 2203 | 9,000 (rule) | 5.6 / 28.0 / 5.5 |  | 544.3 / 743.8 / 629.3 | 714.8 / 689.4 / 777.7 | 41.1 / 33.3 / 42.7 | 3 / 3 / 3 |
| SuperMimic | neither | 2257 | 11,000 (rule) | 65.3 / 66.3 / 56.5 |  | 54.9 / 78.4 / 93.0 | 143.7 / 245.0 / 254.2 | 30.4 / 32.4 / 33.2 | 3 / 3 / 3 |
| SuperMimic | neither | 6735 | 12,000 (rule) | 97.6 / 93.2 / 100.0 |  | 29.1 / 26.1 / 46.4 | 44.6 / 35.5 / 41.9 | 14.8 / 15.8 / 16.9 | 3 / 3 / 3 |
| SuperMimic | neither | 1995 | 12,000 (rule) | 79.2 / 78.2 / 85.4 | 100.0 / 100.0 / 87.0 | 55.5 / 45.0 / 68.5 | 68.7 / 60.2 / 53.8 | 17.4 / 18.9 / 18.8 | 3 / 3 / 3 |
| SuperMimic | neither | 2255 | 14,000 (rule) | 87.8 / 85.7 / 75.4 | 85.5 / 83.1 / 68.5 | 86.9 / 95.7 / 112.3 | 66.5 / 84.6 / 81.2 | 21.3 / 22.0 / 23.5 | 3 / 3 / 3 |
| SuperMimic | neither | 2544 | 10,000 (rule) | 85.1 / 80.4 / 58.7 |  | 48.7 / 73.0 / 59.9 | 57.3 / 59.4 / 68.5 | 14.5 / 14.7 / 15.4 | 3 / 3 / 3 |
| SuperMimic | neither | mean of the seven |  | 73.3 / 76.0 / 66.2 |  | 126.4 / 161.7 / 153.9 | 167.8 / 180.8 / 192.8 | 25.3 / 25.2 / 26.8 | 21 / 21 / 21 of 21 |
| SuperMimic | the shared state alone | 1995 | 15,000 (cap) † | 87.6 / 92.2 / 84.2 | 100.0 / 100.0 / 93.5 | 34.6 / 38.0 / 45.0 | 45.1 / 55.4 / 52.6 | 18.0 / 17.8 / 17.1 | 3 / 3 / 3 |
| SuperMimic | the shared state alone | 2255 | 15,000 (cap) † | 90.2 / 97.9 / 89.8 | 88.1 / 97.2 / 93.0 | 81.8 / 83.5 / 86.0 | 113.6 / 70.7 / 93.0 | 23.8 / 23.2 / 23.1 | 3 / 3 / 3 |
| SuperMimic | the grip alone | 1995 | 13,000 (rule) | 91.5 / 96.5 / 85.7 | 100.0 / 94.8 / 78.4 | 69.6 / 44.7 / 65.1 | 72.9 / 53.0 / 69.1 | 26.9 / 24.2 / 24.1 | 3 / 3 / 3 |
| SuperMimic | the grip alone | 2255 | 14,000 (rule) | 58.0 / 48.4 / 81.4 | 41.8 / 41.3 / 74.2 | 158.7 / 196.7 / 116.7 | 121.8 / 118.7 / 100.9 | 28.9 / 29.7 / 28.1 | 3 / 3 / 3 |
| SuperMimic | both | 1922 | 13,000 (rule) | 90.0 / 97.7 / 93.1 |  | 107.6 / 44.9 / 90.4 | 120.7 / 64.4 / 80.7 | 41.4 / 37.1 / 35.8 | 3 / 3 / 3 |
| SuperMimic | both | 2203 | 13,000 (rule) | 84.1 / 91.2 / 94.3 |  | 71.7 / 105.1 / 67.0 | 597.0 / 582.3 / 643.8 | 38.8 / 42.1 / 34.5 | 3 / 3 / 3 |
| SuperMimic | both | 2257 | 15,000 (rule) | 90.3 / 84.7 / 84.9 |  | 54.8 / 63.9 / 57.6 | 103.5 / 102.9 / 139.7 | 29.3 / 28.3 / 28.8 | 3 / 3 / 3 |
| SuperMimic | both | 6735 | 14,000 (rule) | 100.0 / 100.0 / 98.6 |  | 24.5 / 46.4 / 40.6 | 39.6 / 41.9 / 60.7 | 19.6 / 16.7 / 22.6 | 3 / 3 / 3 |
| SuperMimic | both | 1995 | 15,000 (cap) † | 88.9 / 93.1 / 94.7 | 100.0 / 80.9 / 100.0 | 40.6 / 59.1 / 51.6 | 57.6 / 57.7 / 59.4 | 22.5 / 20.7 / 22.9 | 3 / 3 / 3 |
| SuperMimic | both | 2255 | 15,000 (rule) | 95.5 / 93.6 / 94.9 | 98.1 / 95.3 / 96.7 | 134.5 / 65.7 / 105.6 | 125.6 / 86.1 / 122.9 | 29.6 / 28.3 / 29.2 | 3 / 3 / 3 |
| SuperMimic | both | 2544 | 11,000 (rule) | 96.3 / 97.5 / 98.4 |  | 53.0 / 56.3 / 45.1 | 81.5 / 60.4 / 57.8 | 20.2 / 21.3 / 17.8 | 3 / 3 / 3 |
| SuperMimic | both | mean of the seven | † | 92.2 / 94.0 / 94.1 |  | 69.5 / 63.1 / 65.4 | 160.8 / 142.3 / 166.4 | 28.8 / 27.8 / 27.4 | 21 / 21 / 21 of 21 |

| algorithm | version | dance | stop | share gripped (%) | releases | force, median (N) | force, 99th percentile (N) |
|---|---|---|---|---:|---:|---:|---:|
| SuperTrack | the grip alone | 1995 | 10,000 (rule) | 52.6 / 58.5 / 63.6 | 3.0 / 2.0 / 1.3 | 29.4 / 15.2 / 14.4 | 104.1 / 99.7 / 93.4 |
| SuperTrack | the grip alone | 2255 | 6,000 (rule) | 95.9 / 54.4 / 89.8 | 0.7 / 1.0 / 1.0 | 21.3 / 19.5 / 17.3 | 79.8 / 85.0 / 83.0 |
| SuperTrack | both | 1922 | 9,000 (rule) | 83.9 / 82.3 / 0.8 | 1.0 / 1.0 / 1.0 | 13.9 / 19.4 / 134.5 | 30.7 / 38.0 / 134.5 |
| SuperTrack | both | 2203 | 15,000 (cap) † | 79.2 / 93.3 / 92.6 | 0.0 / 0.7 / 0.7 | 16.8 / 21.3 / 15.9 | 44.4 / 72.1 / 68.8 |
| SuperTrack | both | 2257 | 12,000 (rule) | 91.5 / 88.9 / 91.2 | 0.0 / 0.0 / 0.0 | 24.2 / 24.4 / 25.9 | 75.0 / 72.4 / 70.8 |
| SuperTrack | both | 6735 | 14,000 (rule) | 99.3 / 99.3 / 99.3 | 0.0 / 0.0 / 0.0 | 19.3 / 20.5 / 18.3 | 49.1 / 50.0 / 46.6 |
| SuperTrack | both | 1995 | 12,000 (rule) | 80.2 / 63.5 / 57.7 | 1.0 / 2.0 / 2.0 | 16.2 / 15.6 / 21.7 | 68.1 / 95.6 / 96.8 |
| SuperTrack | both | 2255 | 7,000 (rule) | 97.1 / 22.0 / 92.3 | 1.0 / 1.0 / 1.0 | 20.6 / 17.5 / 18.0 | 68.8 / 93.7 / 67.0 |
| SuperTrack | both | 2544 | 7,000 (rule) | 87.3 / 88.6 / 71.6 | 0.3 / 0.0 / 0.7 | 17.9 / 16.4 / 23.5 | 55.9 / 53.2 / 68.4 |
| SuperMimic | the grip alone | 1995 | 13,000 (rule) | 86.1 / 90.5 / 74.0 | 1.0 / 1.0 / 2.0 | 18.0 / 24.2 / 18.4 | 71.5 / 93.1 / 93.2 |
| SuperMimic | the grip alone | 2255 | 14,000 (rule) | 57.4 / 45.3 / 81.0 | 1.3 / 1.3 / 0.3 | 20.2 / 18.8 / 18.8 | 75.3 / 84.5 / 86.2 |
| SuperMimic | both | 1922 | 13,000 (rule) | 73.9 / 89.2 / 78.5 | 1.0 / 1.0 / 1.0 | 22.2 / 24.5 / 23.1 | 49.2 / 41.9 / 77.1 |
| SuperMimic | both | 2203 | 13,000 (rule) | 82.7 / 89.2 / 86.8 | 0.0 / 1.0 / 1.3 | 14.7 / 17.0 / 14.7 | 49.6 / 62.0 / 76.3 |
| SuperMimic | both | 2257 | 15,000 (rule) | 87.2 / 77.4 / 73.7 | 0.0 / 3.0 / 2.7 | 22.5 / 24.0 / 24.0 | 84.6 / 97.7 / 92.8 |
| SuperMimic | both | 6735 | 14,000 (rule) | 99.3 / 99.3 / 87.3 | 0.0 / 0.0 / 1.0 | 29.4 / 32.6 / 11.0 | 71.2 / 91.5 / 34.2 |
| SuperMimic | both | 1995 | 15,000 (cap) † | 64.1 / 81.3 / 63.1 | 1.0 / 1.0 / 2.0 | 17.8 / 17.5 / 15.1 | 81.2 / 87.4 / 100.2 |
| SuperMimic | both | 2255 | 15,000 (rule) | 94.2 / 85.0 / 93.9 | 1.0 / 2.0 / 1.0 | 17.7 / 18.6 / 15.2 | 74.8 / 87.2 / 88.0 |
| SuperMimic | both | 2544 | 11,000 (rule) | 95.9 / 96.9 / 97.9 | 0.3 / 0.0 / 0.0 | 18.2 / 17.2 / 14.3 | 52.1 / 51.1 / 35.4 |

The motion check of each seed's run, one recorded evaluation:

| algorithm | version | dance | stop | jerk, × the reference's | velocity power above 5 Hz (%) | velocity power above 5 Hz, × the reference's | steps at a joint's limit (%) | foot slip (mm per step) | runs that pass (of 3) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| SuperTrack | neither | 1922 | 11,000 (rule) | 0.232 / 0.217 / 0.221 | 24.88 / 24.61 / 24.30 | 0.397 / 0.393 / 0.388 | 0.09 / 0.04 / 0.05 | 1.25 / 1.56 / 1.62 | 3 |
| SuperTrack | neither | 2203 | 15,000 (rule) | 0.225 / 0.230 / 0.251 | 17.86 / 18.89 / 20.38 | 0.356 / 0.376 / 0.406 | 0.10 / 0.13 / 0.21 | 1.19 / 1.13 / 1.31 | 3 |
| SuperTrack | neither | 2257 | 12,000 (rule) | 0.285 / 0.292 / 0.282 | 13.50 / 13.61 / 12.99 | 0.325 / 0.328 / 0.313 | 0.12 / 0.07 / 0.04 | 1.24 / 1.29 / 1.19 | 3 |
| SuperTrack | neither | 6735 | 8,000 (rule) | 0.582 / 0.589 / 0.564 | 11.82 / 11.95 / 11.77 | 0.631 / 0.638 / 0.628 | 0.00 / 0.00 / 0.01 | 0.91 / 0.93 / 0.93 | 3 |
| SuperTrack | neither | 1995 | 13,000 (rule) | 0.292 / 0.292 / 0.298 | 6.65 / 6.50 / 6.69 | 0.268 / 0.262 / 0.270 | 0.00 / 0.00 / 0.00 | 1.28 / 1.24 / 1.32 | 3 |
| SuperTrack | neither | 2255 | 15,000 (rule) | 0.135 / 0.127 / 0.125 | 7.76 / 7.35 / 7.35 | 0.175 / 0.166 / 0.165 | 0.08 / 0.09 / 0.05 | 1.58 / 1.41 / 1.35 | 3 |
| SuperTrack | neither | 2544 | 12,000 (rule) | 0.440 / 0.430 / 0.433 | 8.70 / 8.43 / 8.47 | 0.454 / 0.440 / 0.442 | 0.01 / 0.01 / 0.01 | 0.58 / 0.59 / 0.60 | 3 |
| SuperTrack | neither | mean of the seven |  | 0.313 / 0.311 / 0.310 | 13.02 / 13.05 / 13.14 | 0.372 / 0.371 / 0.373 | 0.06 / 0.05 / 0.05 | 1.15 / 1.17 / 1.19 | 21 of 21 |
| SuperTrack | the shared state alone | 1995 | 11,000 (rule) | 0.298 / 0.302 / 0.296 | 6.67 / 6.40 / 6.35 | 0.269 / 0.258 / 0.256 | 0.00 / 0.00 / 0.03 | 1.42 / 1.28 / 1.30 | 3 |
| SuperTrack | the shared state alone | 2255 | 15,000 (cap) † | 0.124 / 0.122 / 0.121 | 7.41 / 7.07 / 7.32 | 0.167 / 0.159 / 0.165 | 0.02 / 0.04 / 0.02 | 1.77 / 1.60 / 1.44 | 3 |
| SuperTrack | the grip alone | 1995 | 10,000 (rule) | 0.321 / 0.323 / 0.318 | 7.03 / 7.16 / 7.22 | 0.283 / 0.289 / 0.291 | 0.00 / 0.00 / 0.00 | 1.10 / 1.21 / 1.42 | 3 |
| SuperTrack | the grip alone | 2255 | 6,000 (rule) | 0.132 / 0.123 / 0.124 | 7.90 / 7.31 / 7.44 | 0.178 / 0.165 / 0.168 | 0.04 / 0.02 / 0.07 | 1.31 / 1.19 / 1.31 | 3 |
| SuperTrack | both | 1922 | 9,000 (rule) | 0.211 / 0.214 / 0.229 | 23.01 / 22.70 / 23.52 | 0.367 / 0.362 / 0.375 | 0.01 / 0.08 / 0.08 | 1.45 / 1.63 / 1.36 | 3 |
| SuperTrack | both | 2203 | 15,000 (cap) † | 0.207 / 0.206 / 0.221 | 17.28 / 17.57 / 18.29 | 0.344 / 0.350 / 0.364 | 0.09 / 0.02 / 0.04 | 1.10 / 1.04 / 1.04 | 3 |
| SuperTrack | both | 2257 | 12,000 (rule) | 0.248 / 0.244 / 0.260 | 12.28 / 11.88 / 13.24 | 0.296 / 0.286 / 0.319 | 0.03 / 0.03 / 0.02 | 1.18 / 1.24 / 1.11 | 3 |
| SuperTrack | both | 6735 | 14,000 (rule) | 0.539 / 0.531 / 0.541 | 11.48 / 11.27 / 11.59 | 0.612 / 0.601 / 0.619 | 0.00 / 0.00 / 0.00 | 0.63 / 0.70 / 0.75 | 3 |
| SuperTrack | both | 1995 | 12,000 (rule) | 0.299 / 0.311 / 0.310 | 6.61 / 6.89 / 6.48 | 0.266 / 0.278 / 0.261 | 0.02 / 0.00 / 0.00 | 1.23 / 1.33 / 1.08 | 3 |
| SuperTrack | both | 2255 | 7,000 (rule) | 0.138 / 0.126 / 0.117 | 8.80 / 7.91 / 7.14 | 0.198 / 0.178 / 0.161 | 0.10 / 0.01 / 0.01 | 1.52 / 1.38 / 1.27 | 3 |
| SuperTrack | both | 2544 | 7,000 (rule) | 0.496 / 0.456 / 0.439 | 8.80 / 8.53 / 8.16 | 0.459 / 0.445 / 0.425 | 0.05 / 0.01 / 0.01 | 0.55 / 0.46 / 0.50 | 3 |
| SuperTrack | both | mean of the seven | † | 0.305 / 0.298 / 0.302 | 12.61 / 12.39 / 12.63 | 0.363 / 0.357 / 0.361 | 0.04 / 0.02 / 0.02 | 1.09 / 1.11 / 1.02 | 21 of 21 |
| SuperMimic | neither | 1922 | 13,000 (rule) | 0.293 / 0.292 / 0.267 | 32.95 / 30.53 / 31.48 | 0.526 / 0.487 / 0.502 | 0.12 / 0.27 / 0.13 | 1.86 / 2.09 / 2.10 | 3 |
| SuperMimic | neither | 2203 | 9,000 (rule) | 0.296 / 0.293 / 0.330 | 23.84 / 23.84 / 24.44 | 0.475 / 0.474 / 0.486 | 0.10 / 0.08 / 0.24 | 1.34 / 1.25 / 1.50 | 3 |
| SuperMimic | neither | 2257 | 11,000 (rule) | 0.376 / 0.375 / 0.381 | 17.52 / 17.38 / 18.05 | 0.422 / 0.419 / 0.435 | 0.04 / 0.07 / 0.06 | 1.33 / 1.40 / 1.31 | 3 |
| SuperMimic | neither | 6735 | 12,000 (rule) | 0.586 / 0.581 / 0.578 | 12.31 / 11.77 / 11.75 | 0.657 / 0.628 / 0.627 | 0.01 / 0.00 / 0.00 | 0.68 / 0.74 / 0.63 | 3 |
| SuperMimic | neither | 1995 | 12,000 (rule) | 0.342 / 0.349 / 0.346 | 8.06 / 8.32 / 8.33 | 0.325 / 0.335 / 0.336 | 0.01 / 0.00 / 0.02 | 1.18 / 1.10 / 1.17 | 3 |
| SuperMimic | neither | 2255 | 14,000 (rule) | 0.159 / 0.159 / 0.163 | 10.29 / 10.57 / 10.43 | 0.232 / 0.238 / 0.235 | 0.04 / 0.03 / 0.03 | 1.68 / 1.71 / 1.85 | 3 |
| SuperMimic | neither | 2544 | 10,000 (rule) | 0.435 / 0.465 / 0.446 | 8.30 / 10.68 / 9.00 | 0.433 / 0.557 / 0.469 | 0.02 / 0.01 / 0.00 | 0.48 / 0.46 / 0.44 | 3 |
| SuperMimic | neither | mean of the seven |  | 0.355 / 0.359 / 0.359 | 16.18 / 16.16 / 16.21 | 0.438 / 0.448 / 0.441 | 0.05 / 0.07 / 0.07 | 1.22 / 1.25 / 1.28 | 21 of 21 |
| SuperMimic | the shared state alone | 1995 | 15,000 (cap) † | 0.355 / 0.360 / 0.360 | 8.39 / 8.23 / 8.46 | 0.338 / 0.332 / 0.341 | 0.01 / 0.03 / 0.02 | 1.09 / 1.13 / 1.22 | 3 |
| SuperMimic | the shared state alone | 2255 | 15,000 (cap) † | 0.178 / 0.173 / 0.175 | 11.98 / 11.48 / 11.94 | 0.270 / 0.259 / 0.269 | 0.01 / 0.04 / 0.01 | 1.86 / 1.62 / 1.63 | 3 |
| SuperMimic | the grip alone | 1995 | 13,000 (rule) | 0.390 / 0.372 / 0.368 | 8.81 / 8.53 / 8.48 | 0.355 / 0.344 / 0.342 | 0.02 / 0.00 / 0.00 | 1.23 / 1.17 / 1.16 | 3 |
| SuperMimic | the grip alone | 2255 | 14,000 (rule) | 0.176 / 0.180 / 0.165 | 11.34 / 11.82 / 10.52 | 0.255 / 0.266 / 0.237 | 0.03 / 0.09 / 0.07 | 1.90 / 1.79 / 1.86 | 3 |
| SuperMimic | both | 1922 | 13,000 (rule) | 0.304 / 0.250 / 0.264 | 30.37 / 32.47 / 31.34 | 0.484 / 0.518 / 0.500 | 0.12 / 0.07 / 0.05 | 1.89 / 1.78 / 1.71 | 3 |
| SuperMimic | both | 2203 | 13,000 (rule) | 0.306 / 0.289 / 0.282 | 23.16 / 23.35 / 23.26 | 0.461 / 0.465 / 0.463 | 0.17 / 0.17 / 0.13 | 1.42 / 1.41 / 1.37 | 3 |
| SuperMimic | both | 2257 | 15,000 (rule) | 0.357 / 0.353 / 0.362 | 16.95 / 16.57 / 15.70 | 0.408 / 0.399 / 0.378 | 0.03 / 0.03 / 0.08 | 1.90 / 1.87 / 1.66 | 3 |
| SuperMimic | both | 6735 | 14,000 (rule) | 0.635 / 0.627 / 0.626 | 13.18 / 13.23 / 13.13 | 0.703 / 0.706 / 0.701 | 0.00 / 0.00 / 0.00 | 0.78 / 0.83 / 1.02 | 3 |
| SuperMimic | both | 1995 | 15,000 (cap) † | 0.369 / 0.382 / 0.378 | 8.72 / 9.44 / 9.07 | 0.351 / 0.380 / 0.365 | 0.00 / 0.01 / 0.00 | 1.12 / 1.12 / 1.07 | 3 |
| SuperMimic | both | 2255 | 15,000 (rule) | 0.178 / 0.163 / 0.185 | 12.33 / 10.74 / 12.78 | 0.278 / 0.242 / 0.288 | 0.07 / 0.02 / 0.14 | 1.65 / 1.88 / 1.76 | 3 |
| SuperMimic | both | 2544 | 11,000 (rule) | 0.487 / 0.491 / 0.471 | 10.72 / 9.43 / 9.37 | 0.559 / 0.492 / 0.488 | 0.00 / 0.01 / 0.01 | 0.49 / 0.57 / 0.47 | 3 |
| SuperMimic | both | mean of the seven | † | 0.376 / 0.365 / 0.367 | 16.49 / 16.46 / 16.38 | 0.463 / 0.457 / 0.455 | 0.06 / 0.04 / 0.06 | 1.32 / 1.35 / 1.30 | 21 of 21 |

## How the runs were made

- **Runs:** 108: the task's configuration and the path of Two G1s on the seven clips, the grip and the shared state each alone on
  1995 and 2255, for each algorithm with training seeds 6, 7 and 8, which no tuning choice had seen. Each ran alone on one
  NVIDIA A100-SXM4-80GB; all four versions of an algorithm have the same options but for the grip and the shared state
  (`python benchmarks/g1_partner_dance/summarize.py results --commands` prints the 108 commands).
- **Clips:** every version tracks the joined clips (`tools/join_hands.py`), one policy per clip.
- **Stop:** each run trains to the cap of 15,000 iterations and keeps a checkpoint every 1,000. The
  [stop rule](README.md#rules) is then applied to the means of a setup's three seeds, so that its runs stop together:
  31 of the 36 setups by the rule, 5 at the cap. The checkpoint at the stop is the result, not the best one.
- **One checkpoint per result:** a run's measures go up and down from one kept checkpoint to the next, in every version, and a result
  is the one checkpoint at the stop. Of the 108 runs, 11 have a hold share at the stop more than 10 points below the
  mean of the kept checkpoints next to it, the one before and the one after (at 15,000 iterations, where 27 runs stop,
  the one before): neither 5 of 42, the grip alone 3 of 12, both 3 of 42. Another 14 are more than 10 points above (8, 3
  and 3). The largest gap in the rule's evaluations is `st_neither_1995_s7`'s: 30.6 % at 13,000 iterations, between 74.6
  and 78.6 %.
- **Stops during a fall:** the stop rule asks only whether the hold share and the error still improve, so it also stops
  a setup whose hold share falls. Between 3,000 iterations before the stop and the stop, the hold share (the rule's mean
  over the seeds and three checkpoints) fell by more than 10 points in three of the 36 setups: SuperTrack with both on
  2255 (27.0) and on 1922 (12.3) and with the grip alone on 2255 (10.5); SuperMimic's largest fall is 6.7, with neither
  on 2544. SuperTrack's two low seeds with both are at such stops. In the rule's evaluations, seed 8 on 1922 holds in
  31.5 % at the stop and in 95.1 % at the next kept checkpoint; seed 7 on 2255 in 23.3 % at the stop and in 97.5 % at
  15,000 iterations, where seeds 6 and 8 hold in 30.0 and 25.8 %.
- **Another choice of checkpoint:** with the mean of the stop's checkpoint and the two before it in place of the stop's
  alone, the mean hold share of the seven dances is still higher with both than with neither for both algorithms, and
  SuperTrack's mean global MPJPE still lower; SuperMimic's is then level. The two algorithms with both are then no
  longer level in hold share, 85.7 † and 92.2 † % (SuperTrack / SuperMimic). With the rule's own three evaluations of
  the stop's checkpoint in place of the three final ones, they are level in neither mean: 86.0 † and 93.5 † %, 130.1 †
  and 154.3 † mm. This look was made after the runs and changes no result.
- **Broken runs and restarts:** none of the 108 broke. They are the second set of runs: with 44 of the first complete,
  five trainings on 1922 had broken, two faults of the code were repaired, and all 108 were made again
  ([rules](README.md#rules), "A departure from that rule"). The cluster stopped 16 runs during their training, 21 times
  in all, and each started over in a new folder; it stopped 5 after their training, 7 times in all, and only their
  missing evaluations were made.
- **Mirroring:** every run keeps the recipe's `--wm_mirror 0.5`, which mirrors gripped pairs too; none trains without it, so
  its effect on the hold is not measured.
- **Records:** [`a100_runs/results/`](a100_runs/results/) ([what they hold](a100_runs/README.md)), from which
  `python3 benchmarks/g1_partner_dance/summarize.py results` prints every table above.

## The tuning round

| goal | configuration | result |
|---|---|---|
| SuperTrack's configuration for the task, by [the rules' pick](README.md#rules) | `two-g1-hold-supertrack` and its four single changes (`--st_fail_w 10`, `--st_balance_w 2`, `--lr 2e-4`, `--imag_start_perturb 0.3`), each on the joined clips 1995 and 2255 with seed 5 | the configuration itself: 97.6 % hold share, 89.0 mm global MPJPE, 6 of 6 evaluations succeeded |
| SuperMimic's, the same way | `two-g1-hold-supermimic` before its pick (with `--lr 4e-4`) and its four (`--reward_std_scale 0.5`, `--action_noise 0.2`, `--lr 2e-4`, `--imag_start_perturb 0`), the same way | `--lr 2e-4`: 98.3 % hold share, 81.9 mm global MPJPE, 6 of 6 evaluations succeeded |

Every candidate's six evaluations succeed; SuperTrack keeps its configuration, 14.7 points of hold share above its best
change, and SuperMimic takes `--lr 2e-4`, 2.2 points above `--action_noise 0.2`, outside the one-point band in which the
lower global MPJPE would decide.

| algorithm | change | hold share, 1995 | hold share, 2255 | hold share, mean | global MPJPE (mm) | evaluations succeeded | stops (1995, 2255) |
|---|---|---:|---:|---:|---:|---:|---|
| SuperTrack | none | 96.7 % | 98.5 % | 97.6 % | 89.0 | 6 of 6 | 11,000 (rule), 9,000 (rule) |
| SuperTrack | `--st_fail_w 10` | 98.0 % | 51.2 % | 74.6 % | 147.6 | 6 of 6 | 11,000 (rule), 8,000 (rule) |
| SuperTrack | `--st_balance_w 2` | 92.2 % | 73.6 % | 82.9 % | 122.7 | 6 of 6 | 11,000 (rule), 7,000 (rule) |
| SuperTrack | `--lr 2e-4` | 100.0 % | 64.7 % | 82.3 % | 107.1 | 6 of 6 | 15,000 (cap), 11,000 (rule) |
| SuperTrack | `--imag_start_perturb 0.3` | 82.1 % | 54.0 % | 68.0 % | 116.6 | 6 of 6 | 11,000 (rule), 15,000 (cap) |
| SuperMimic | none | 81.1 % | 99.0 % | 90.0 % | 75.8 | 6 of 6 | 12,000 (rule), 15,000 (cap) |
| SuperMimic | `--reward_std_scale 0.5` | 90.7 % | 82.0 % | 86.3 % | 83.7 | 6 of 6 | 10,000 (rule), 15,000 (rule) |
| SuperMimic | `--action_noise 0.2` | 93.1 % | 99.0 % | 96.1 % | 58.4 | 6 of 6 | 9,000 (rule), 15,000 (rule) |
| SuperMimic | `--lr 2e-4` | 98.0 % | 98.6 % | 98.3 % | 81.9 | 6 of 6 | 7,000 (rule), 11,000 (rule) |
| SuperMimic | `--imag_start_perturb 0` | 88.7 % | 85.6 % | 87.1 % | 92.5 | 6 of 6 | 12,000 (rule), 9,000 (rule) |

A stop with "(cap)": the rule had not stopped the run by the cap of 15,000 iterations, so its numbers are not final.

Seed 5, each run alone on one NVIDIA A100-SXM4-80GB. Each run trains to the cap of 15,000 iterations, and the README's
[stop rule](README.md#rules) is then applied to its kept checkpoints, one every 1,000 iterations, each evaluated three
times; the checkpoint at the stop is the run's result. That checkpoint is evaluated three more times from the clip's
first frame, with the grip and without exploration noise, and the table gives these three final evaluations: each clip's
mean of three, then the two clips' mean ([the measures](README.md#measures)). The candidates are the configurations as
the round ran them, before the pick: since the round, `two-g1-hold-supermimic` has the pick, `--lr 2e-4`, so its
row "none" is `--config two-g1-hold-supermimic --lr 4e-4`, and each of its changes is that and the change. A
checkpoint's three final evaluations differ by at most 1.3 points of hold share for SuperTrack's candidates and 3.6 for
SuperMimic's on 1995; on 2255, by 0.3 points for SuperTrack's configuration and 38 to 73 for its four changes (97.4,
98.4 and 25.0 % with `--st_balance_w 2`), and by at most 11.8 for SuperMimic's five. Every candidate keeps the
recipe's `--wm_mirror 0.5`, which mirrors gripped pairs too; none trains without it, so its effect on the hold is not
measured here. The records, each final evaluation included: [`a100_runs/round/`](a100_runs/round/)
([what they hold](a100_runs/README.md));
`python3 benchmarks/g1_partner_dance/summarize.py round` prints this table and the picks from them.
