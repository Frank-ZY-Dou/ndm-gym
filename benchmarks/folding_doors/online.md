# Online training on the drawer and the folding door

SuperTrack and SuperMimic start from the [pilots'](README.md#reproduce-both-pilots) training on one demonstration and continue in
simulated episodes. The measure is sample efficiency: the number of online transitions until a policy opens at least 18 of 20 validation
conditions. It is not a time. Networks and physics ran on CPU (Xeon Platinum 8357B), apart from the library's results on A100 and H100 GPUs.

The plan is [Sakai](https://github.com/lauyihong)'s ([#28](https://github.com/Frank-ZY-Dou/ndm-gym/pull/28)).

| goal | configuration | result |
| --- | --- | --- |
| open both fixtures before the first online transition | SuperTrack or SuperMimic with the pilots' imitation | at least 18 of 20 validation conditions in all 24 runs |
| open the drawer without imitation, fewest online transitions | SuperTrack, main set, episodes up to 10&nbsp;s, actor rate 0.00003 | 5,000 / 5,000 / 5,000 transitions (three seeds, CPU) |
| open the door without imitation, fewest online transitions | SuperTrack, main set, episodes up to 10&nbsp;s, actor rate 0.00003 | 5,000 / 10,000 / 10,000 transitions (three seeds, CPU) |

With imitation both methods open both fixtures before the first online transition. Without it SuperTrack needs fewer online transitions than
SuperMimic in three of four cases when a training episode may last 10 s, and in three of four when a failed episode ends. In the other two
cases their ranges overlap.

## Online transitions until the fixture opens

Without imitation, seeds 0 / 1 / 2:

| set · fixture · training episodes | SuperTrack | SuperMimic | difference of the means |
| --- | --- | --- | --- |
| main · drawer · up to 10 s | 5,000 / 5,000 / 5,000 | 15,000 / 45,000 / 15,000 <sup>a</sup> | 20,000 |
| main · drawer · end at a failure | 5,000 / 5,000 / 5,000 | 20,000 / 30,000 / 15,000 | 16,667 |
| main · door · up to 10 s | 5,000 / 10,000 / 10,000 | 90,000 / >100,000&nbsp;(4/20) / 55,000 | at least 73,333 |
| main · door · end at a failure | 10,000 / 10,000 / 15,000 | >100,000&nbsp;(0/20) / 70,000 / >100,000&nbsp;(0/20) | at least 78,333 |
| second · drawer · up to 10 s | 5,000 / 5,000 / 5,000 | 40,000 / 65,000 / 35,000 <sup>a</sup> | 41,667 |
| second · drawer · end at a failure | 5,000 / 5,000 / 5,000 | 10,000 / 15,000 / 5,000 | 5,000 |
| second · door · up to 10 s | 15,000 / 10,000 / 10,000 <sup>a</sup> | 10,000 / 20,000 / 5,000 | 0 |
| second · door · end at a failure | 10,000 / 10,000 / 10,000 | >100,000&nbsp;(0/20) / 70,000 / >100,000&nbsp;(0/20) | at least 80,000 |

- **Set.** In the main set, the recorded velocity is the simulator's velocity at the end of a control step, as in the pilots. In the second,
  it is [the step's change of position over its length](#with-the-recorded-velocity-defined-as-the-steps-change-of-position-over-its-length).
- **Training episodes.** There are two rules. Under "up to 10 s", an episode continues even after the hand loses the handle. Under "end at a
  failure", it ends as soon as the hand or the fixture is more than 15 cm from the reference. This is the library's limit for tracking an
  object with a hand.
- **`>100,000 (n/20)`.** The run reached the limit of 100,000 transitions without reaching the target. Its last policy opens n of 20. The run
  enters the mean as 100,000. The difference is therefore "at least" the number shown.
- **<sup>a</sup>** The actor rate is 0.00001. In every other cell, it is 0.00003.
- **Start.** Every run without imitation opens 0 of 20 before its first online transition. Every run [with imitation](#with-imitation)
  opens 18 to 20 of 20 there, so it ends at zero transitions.

"Fewer" and "more" appear only where all three seeds of one side lie below all three of the other.

**Drawer.** The two sets give different answers:

- *Main set.* SuperTrack needs fewer transitions than SuperMimic with both rules. SuperTrack: no clear change. SuperMimic: no clear change.
- *Second set.* When every episode may last 10 s, SuperTrack needs fewer transitions than SuperMimic. When a failed episode ends, their
  ranges overlap. SuperTrack: no clear change. SuperMimic needs fewer transitions when a failed episode ends than when it goes on.

**Door.** The two sets give different answers:

- *Main set.* SuperTrack needs fewer transitions than SuperMimic with both rules. SuperTrack: no clear change. SuperMimic: no clear change.
- *Second set.* When every episode may last 10 s, their ranges overlap. When a failed episode ends, SuperTrack needs fewer transitions than
  SuperMimic. SuperTrack: no clear change. SuperMimic needs more transitions when a failed episode ends than when it goes on.

When a failed episode ends, SuperMimic's imagined rewards and values are also weighted by the survival. Three seeds a method, validated
every 5,000 transitions. By chance alone three numbers lie apart from three others in up to one case of ten.

Survival is the probability of staying within the 15 cm, as in the library's hand tasks. SuperTrack's loss has no reward or value to weight.
Only its episodes end. The library's optional failure penalty is not used. The runs whose episodes end at a failure were added after the
others.

The actor rate was chosen anew for each rule. Where a failed episode ends, it is 0.00003 for both methods on both fixtures in both sets.
Where every episode may last 10 s, it is 0.00001 in three cases (<sup>a</sup>): SuperMimic on the drawer in both sets and SuperTrack on the
door in the second set. There the rate changes too, so a difference between the two rules cannot be put down to the rule alone.

**What the number says.** It is the point at which a policy opens the fixture, not how. Any way of opening counts. The policy need not hold
the handle or follow the demonstration.

## How the last policies open it

The last policy of every run in the main set on 20 other conditions, seeds 0 / 1 / 2:

| drawer, without imitation, main set | training episodes | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| opened, of 20 | up to 10 s | 20 / 20 / 20 | 20 / 17 / 20 |
|  | end at a failure | 20 / 20 / 20 | 20 / 20 / 20 |
| both fingers on the handle, % of samples | up to 10 s | 37.2 / 87.5 / 96.7 | 84.2 / 5.0 / 25.5 |
|  | end at a failure | 100.0 / 79.8 / 95.9 | 14.2 / 10.5 / 41.4 |
| a finger left the handle, episodes of 20 | up to 10 s | 20 / 20 / 20 | 20 / 20 / 20 |
|  | end at a failure | 0 / 20 / 20 | 20 / 20 / 20 |
| tracking RMSE of the opening, cm | up to 10 s | 0.54 / 0.38 / 0.47 | 6.02 / 4.47 / 4.94 |
|  | end at a failure | 0.41 / 0.66 / 0.49 | 4.86 / 2.95 / 6.81 |
| highest joint speed, share of the limit | up to 10 s | 0.26 / 0.26 / 0.29 | 0.84 / 2.73 / 2.89 |
|  | end at a failure | 0.26 / 0.30 / 0.27 | 3.27 / 0.78 / 0.55 |
| hand or link beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 20 / 20 / 20 |
|  | end at a failure | 0 / 0 / 0 | 20 / 0 / 0 |
| finger beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 0 / 20 / 6 |
|  | end at a failure | 0 / 0 / 0 | 1 / 0 / 0 |

| door, without imitation, main set | training episodes | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| opened, of 20 | up to 10 s | 20 / 20 / 20 | 20 / 4 / 18 |
|  | end at a failure | 20 / 20 / 20 | 0 / 20 / 0 |
| both fingers on the handle, % of samples | up to 10 s | 97.8 / 32.3 / 98.1 | 0.0 / 0.0 / 0.0 |
|  | end at a failure | 42.8 / 83.1 / 27.7 | 0.1 / 45.7 / 0.0 |
| a finger left the handle, episodes of 20 | up to 10 s | 19 / 20 / 19 | 20 / 20 / 20 |
|  | end at a failure | 20 / 20 / 20 | 20 / 20 / 20 |
| tracking RMSE of the opening, cm | up to 10 s | 1.77 / 0.39 / 0.66 | 6.26 / 18.71 / 21.40 |
|  | end at a failure | 0.94 / 1.06 / 1.23 | 23.46 / 8.12 / 30.38 |
| highest joint speed, share of the limit | up to 10 s | 0.43 / 0.38 / 0.30 | 3.05 / 5.16 / 3.00 |
|  | end at a failure | 0.37 / 0.32 / 0.58 | 2.94 / 0.70 / 1.38 |
| hand or link beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 20 / 0 / 12 |
|  | end at a failure | 0 / 0 / 0 | 0 / 0 / 0 |
| finger beside the handle, episodes of 20 | up to 10 s | 0 / 20 / 0 | 0 / 2 / 0 |
|  | end at a failure | 20 / 20 / 20 | 0 / 20 / 0 |

On the door a finger also touches the fixture beside the handle in 4 of 6 last policies of SuperTrack and 2 of 6 of SuperMimic, on the drawer
in 0 of 6 and 3 of 6. The hand or an arm link touches it in 0 of 12 and 6 of 12.

"Beside the handle" is contact with the fixture anywhere but the handle. The joint speed limit is the Panda's: 2.175 rad/s for joints 1 to 4
and 2.61 rad/s for joints 5 to 7. Contacts and speeds are read once per control step.

The scene limits the arm's motor torques ([87 N m][arm] on joints 1 to 4, [12 N m][wrist] on joints 5 to 7). It does not limit joint speeds.
The [drawer](drawer.xml#L9) and [door](trifold.xml#L8) stops are soft limits with MuJoCo's default stiffness (time constant 0.02 s, damping
ratio 1).

[arm]: https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda/panda.xml#L10
[wrist]: https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda/panda.xml#L270-L273

Every number is in [online_runs.csv](online_runs.csv) (one row per run), [online_test.csv](online_test.csv) (one row per test episode) and
[online_validation.csv](online_validation.csv) (one row per validation).

### With imitation

The last policy is the start because the target is reached there. Both sets, seeds 0 / 1 / 2:

| with imitation, main set | fixture | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| online transitions until 18 of 20 open | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 0 | 0 / 0 / 0 |
| validation conditions open at the start, of 20 | drawer | 20 / 20 / 20 | 20 / 20 / 20 |
|  | door | 20 / 20 / 19 | 20 / 20 / 19 |
| opened, of 20 | drawer | 20 / 20 / 20 | 20 / 20 / 20 |
|  | door | 20 / 20 / 17 | 20 / 20 / 17 |
| both fingers on the handle, % of samples | drawer | 99.8 / 100.0 / 99.1 | 100.0 / 100.0 / 100.0 |
|  | door | 98.9 / 98.6 / 62.4 | 98.6 / 98.4 / 61.2 |
| a finger left the handle, episodes of 20 | drawer | 5 / 0 / 9 | 0 / 0 / 0 |
|  | door | 18 / 17 / 19 | 18 / 20 / 20 |
| tracking RMSE of the opening, cm | drawer | 0.50 / 0.35 / 0.76 | 0.20 / 0.17 / 0.52 |
|  | door | 0.30 / 0.39 / 6.24 | 0.51 / 0.44 / 6.21 |
| highest joint speed, share of the limit | drawer | 0.24 / 0.23 / 0.50 | 0.24 / 0.25 / 0.27 |
|  | door | 0.50 / 0.46 / 3.41 | 0.39 / 0.30 / 3.35 |
| hand or link beside the handle, episodes of 20 | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 3 | 0 / 0 / 3 |
| finger beside the handle, episodes of 20 | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 0 | 0 / 0 / 0 |

| with imitation, second set | fixture | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| online transitions until 18 of 20 open | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 0 | 0 / 0 / 0 |
| validation conditions open at the start, of 20 | drawer | 20 / 20 / 20 | 20 / 20 / 20 |
|  | door | 20 / 20 / 20 | 20 / 20 / 18 |
| opened, of 20 | drawer | 20 / 20 / 20 | 20 / 20 / 20 |
|  | door | 20 / 20 / 20 | 20 / 20 / 20 |
| both fingers on the handle, % of samples | drawer | 100.0 / 99.8 / 100.0 | 100.0 / 100.0 / 100.0 |
|  | door | 100.0 / 99.7 / 97.1 | 99.1 / 97.8 / 96.3 |
| a finger left the handle, episodes of 20 | drawer | 0 / 2 / 0 | 0 / 0 / 0 |
|  | door | 0 / 9 / 20 | 15 / 20 / 19 |
| tracking RMSE of the opening, cm | drawer | 0.16 / 0.27 / 0.13 | 0.20 / 0.26 / 0.44 |
|  | door | 0.09 / 0.16 / 1.52 | 0.71 / 0.61 / 1.98 |
| highest joint speed, share of the limit | drawer | 0.23 / 0.65 / 0.22 | 0.24 / 0.26 / 0.27 |
|  | door | 0.30 / 0.29 / 0.42 | 0.44 / 0.41 / 0.43 |
| hand or link beside the handle, episodes of 20 | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 0 | 0 / 0 / 0 |
| finger beside the handle, episodes of 20 | drawer | 0 / 0 / 0 | 0 / 0 / 0 |
|  | door | 0 / 0 / 0 | 0 / 0 / 0 |

## With the recorded velocity defined as the step's change of position over its length

The pilots record the simulator's velocity at the end of each control step. The servos get a new target every 20 ms, so during the
opening it is about 10 % below the step's mean, and SuperTrack's model, whose one output gives both the new velocity and the new
position, cannot match the two together. SuperMimic's model predicts both separately, so this change removes an error that only one
of the two models has.

This definition was chosen after the offline pilot was seen. There, SuperTrack's error decreased in five of six cases and SuperMimic's
increased in five of six ([velocity_pilot.csv](velocity_pilot.csv), means of three rail settings).

| offline pilot, tracking RMSE in cm, seeds 0 / 1 / 2 | recorded velocity | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| drawer | at the step's end | 0.319 / 0.241 / 1.006 | 0.197 / 0.168 / 0.524 |
| | the step's mean | 0.094 / 0.124 / 0.113 | 0.202 / 0.261 / 0.445 |
| door | at the step's end | 0.190 / 0.291 / 1.772 | 0.097 / 0.265 / 0.347 |
| | the step's mean | 0.088 / 0.148 / 2.419 | 0.126 / 0.341 / 1.012 |

The pilots were retrained for this table with the versions named below. Their own tables were made with torch 2.15.0. They give 0.33 cm for
both methods on the drawer and 0.78 and 0.23 cm on the door.

The last policy of every online run with this definition (the second set) on the 20 other conditions:

| drawer, without imitation, second set | training episodes | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| opened, of 20 | up to 10 s | 20 / 20 / 20 | 20 / 19 / 20 |
|  | end at a failure | 20 / 20 / 20 | 20 / 20 / 18 |
| both fingers on the handle, % of samples | up to 10 s | 96.9 / 97.2 / 71.0 | 14.2 / 3.8 / 1.8 |
|  | end at a failure | 99.8 / 99.9 / 93.9 | 92.1 / 15.5 / 55.3 |
| a finger left the handle, episodes of 20 | up to 10 s | 20 / 20 / 20 | 20 / 20 / 20 |
|  | end at a failure | 4 / 2 / 20 | 20 / 20 / 20 |
| tracking RMSE of the opening, cm | up to 10 s | 0.59 / 0.24 / 0.41 | 11.52 / 3.71 / 6.33 |
|  | end at a failure | 0.43 / 0.24 / 0.98 | 1.96 / 3.36 / 6.37 |
| highest joint speed, share of the limit | up to 10 s | 0.30 / 0.25 / 0.25 | 2.53 / 1.98 / 4.51 |
|  | end at a failure | 0.33 / 0.25 / 0.30 | 0.40 / 1.13 / 1.64 |
| hand or link beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 20 / 0 / 20 |
|  | end at a failure | 0 / 0 / 0 | 0 / 20 / 0 |
| finger beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 0 / 0 / 0 |
|  | end at a failure | 0 / 0 / 0 | 0 / 16 / 0 |

| door, without imitation, second set | training episodes | SuperTrack | SuperMimic |
| --- | --- | --- | --- |
| opened, of 20 | up to 10 s | 20 / 20 / 20 | 18 / 20 / 18 |
|  | end at a failure | 20 / 20 / 20 | 0 / 20 / 0 |
| both fingers on the handle, % of samples | up to 10 s | 1.0 / 97.7 / 66.2 | 16.9 / 65.3 / 8.8 |
|  | end at a failure | 29.2 / 95.6 / 66.4 | 0.0 / 64.8 / 0.4 |
| a finger left the handle, episodes of 20 | up to 10 s | 20 / 18 / 19 | 20 / 20 / 20 |
|  | end at a failure | 20 / 19 / 20 | 20 / 20 / 20 |
| tracking RMSE of the opening, cm | up to 10 s | 1.33 / 3.02 / 2.12 | 27.55 / 9.86 / 28.63 |
|  | end at a failure | 1.81 / 4.44 / 1.35 | 18.81 / 6.15 / 8.70 |
| highest joint speed, share of the limit | up to 10 s | 0.65 / 0.41 / 0.67 | 4.97 / 0.65 / 2.66 |
|  | end at a failure | 0.38 / 0.40 / 0.33 | 0.48 / 1.16 / 0.52 |
| hand or link beside the handle, episodes of 20 | up to 10 s | 0 / 0 / 0 | 0 / 0 / 0 |
|  | end at a failure | 0 / 0 / 0 | 0 / 0 / 0 |
| finger beside the handle, episodes of 20 | up to 10 s | 20 / 20 / 20 | 5 / 20 / 0 |
|  | end at a failure | 20 / 20 / 20 | 20 / 20 / 20 |

On the door a finger also touches the fixture beside the handle in 6 of 6 last policies of SuperTrack and 5 of 6 of SuperMimic, on the drawer
in 0 of 6 and 1 of 6. The hand or an arm link touches it in 0 of 12 and 3 of 12.

## Settings

From the plan: 20 validation and 20 test conditions for each fixture, drawn with seed 28 and screened with the scripted controller only.
Seeds 0-2 with and without imitation. One model and one policy update for every four transitions. A checkpoint and a validation at zero and
at every 5,000 transitions, until 18 of 20 open or 100,000 transitions. On seed 3, actor rates of 0.00001 (the pilot's) and 0.00003 with at
most 20,000 transitions. The test conditions were used only after the runs had ended: first the runs with episodes of up to 10 s, then those
whose episodes end at a failure.

Both methods use the same additions where the plan leaves choices open:

- **Start.** Runs begin with the pilot's 300 model updates, 1,600 imitation updates and 100 imagined policy updates. Without imitation, the
  imitation updates are left out. A run uses one actor rate, also for these.
- **Actor rate.** The rate is chosen without imitation. With imitation, both rates can reach 18 of 20 before the first online transition. The
  chosen rate is used with and without imitation.
- **Conditions.** Moving-part mass and inertia and the rail's friction loss (drawer) or damping (door) vary from 0.5 to 2 times the pilot's
  setting. Sampling is uniform in the logarithm. In this range, handle pull peaks at 1.1 to 2.9 N on the drawer and 0.25 to 0.88 N on the
  door. The scripted controller opens all 80 drawn conditions. It still opens the drawer at 16 times the nominal load and the door at 32
  times.
- **Training episodes.** Each episode uses its own condition from the same range. It ends when the fixture has been open for 0.5 s, after 10
  s, or at a failure with the second rule. The 0.5 s of settling before an episode is not counted.
- **Exploration.** Gaussian noise on the normalized action has a standard deviation of 0.01. It is the largest of 0.01, 0.02, 0.05, 0.1 and
  0.2 with which the scripted controller still opens both fixtures in 10 of 10 episodes. A finger then leaves the handle in 5 % of samples on
  the drawer and 8 % on the door. Both methods use the same noise. With the pilots' velocity, it enlarges the error that only SuperTrack's
  model has. Under the scripted controller, that error grows by 9 to 10 % on the drawer's rail and 18 to 19 % on the door's. Validation and
  test have no noise.
- **Rewards and errors** are the pilots'. SuperTrack minimizes the error itself. SuperMimic's reward is exp(-error / width) with widths of
  0.04 rad and 1 cm. This reward is almost flat far from the reference. Other widths were not tested.
- **Replay.** Sampling draws 64 windows of four transitions from the demonstration and all online episodes alike. Model normalizers follow the
  new transitions. Policy normalizers stay at the demonstration's.
- **After the reference** its last state stays the goal, as in the pilot.

Each run uses one thread. The software is Python 3.12.14, torch 2.11.0, NumPy 2.5.1 and MuJoCo 3.15.0.
[Commands](README.md#online-comparison).

| transitions, all 36 runs | demonstration | online | validation | test |
| --- | --- | --- | --- | --- |
| SuperTrack | 5,634 | 185,000 | 462,233 | 95,218 |
| SuperMimic | 5,634 | 1,130,000 | 2,280,317 | 120,716 |

Seed 3 compares the two actor rates. The main set comes first, then the second. The better rate is chosen by fewer transitions to 18 of 20,
then more openings, then the lower tracking error.

| seed 3, main set: transitions, opened, RMSE | rate 0.00001 | rate 0.00003 | chosen |
| --- | --- | --- | --- |
| drawer · SuperTrack · up to 10 s | 10,000, 20/20, 0.94 cm | 5,000, 20/20, 0.31 cm | 0.00003 |
| drawer · SuperTrack · end at a failure | 15,000, 20/20, 1.36 cm | 5,000, 20/20, 0.47 cm | 0.00003 |
| drawer · SuperMimic · up to 10 s | 20,000, 20/20, 5.00 cm | >20,000, 15/20, 12.75 cm | 0.00001 |
| drawer · SuperMimic · end at a failure | >20,000, 0/20, 3.90 cm | 10,000, 20/20, 2.67 cm | 0.00003 |
| door · SuperTrack · up to 10 s | 15,000, 20/20, 11.46 cm | 10,000, 20/20, 1.65 cm | 0.00003 |
| door · SuperTrack · end at a failure | >20,000, 0/20, 13.38 cm | 10,000, 18/20, 2.09 cm | 0.00003 |
| door · SuperMimic · up to 10 s | >20,000, 0/20, 16.86 cm | 15,000, 20/20, 29.19 cm | 0.00003 |
| door · SuperMimic · end at a failure | >20,000, 0/20, 30.36 cm | >20,000, 0/20, 24.16 cm | 0.00003 |

| seed 3, second set: transitions, opened, RMSE | rate 0.00001 | rate 0.00003 | chosen |
| --- | --- | --- | --- |
| drawer · SuperTrack · up to 10 s | 10,000, 20/20, 1.31 cm | 5,000, 20/20, 0.50 cm | 0.00003 |
| drawer · SuperTrack · end at a failure | 15,000, 20/20, 1.54 cm | 5,000, 20/20, 1.11 cm | 0.00003 |
| drawer · SuperMimic · up to 10 s | 15,000, 20/20, 10.86 cm | >20,000, 11/20, 10.75 cm | 0.00001 |
| drawer · SuperMimic · end at a failure | >20,000, 0/20, 16.27 cm | >20,000, 0/20, 10.07 cm | 0.00003 |
| door · SuperTrack · up to 10 s | 15,000, 20/20, 1.76 cm | >20,000, 1/20, 9.78 cm | 0.00001 |
| door · SuperTrack · end at a failure | >20,000, 0/20, 11.56 cm | 15,000, 20/20, 0.34 cm | 0.00003 |
| door · SuperMimic · up to 10 s | >20,000, 0/20, 24.59 cm | 15,000, 20/20, 32.92 cm | 0.00003 |
| door · SuperMimic · end at a failure | >20,000, 0/20, 30.38 cm | >20,000, 0/20, 28.26 cm | 0.00003 |
