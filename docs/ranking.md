# Do learned simulators rank policies like the physics?

On a task without contact, the racing quadrotor, yes. On a task with contact, the Adroit door, only roughly, and only
for policies close to the model's own training data; the disagreement starts where contacts change.

We scored the same policies twice, once in the physics and once in each learned simulator (the world models of three
SuperTrack and three SuperMimic runs), and compared the two orderings with Spearman's rho.

- On the racing quadrotor, which flies without contact, the orderings agree: rho is 0.995-1.000 for 50 policies over
  the whole 17 s flight.
- On the Adroit door, which has contact, they agree only for policies close to the model's own training data. A model
  orders its own algorithm's policies at rho 0.35-0.68 (SuperTrack's models) and 0.34-0.72 (SuperMimic's), and the other
  algorithm's at -0.00 to 0.15 and 0.03-0.46.

    Running the physics again, with only the rounding changed, gives 0.997.

- Each model underrates the other algorithm's policies, so over all 241 door policies the result depends on which
  algorithm's policies lead on the chosen score. By return, where SuperTrack's lead, rho is 0.66-0.77 for SuperTrack's
  models and -0.30 to -0.44 for SuperMimic's. By opening rate, where SuperMimic's lead, it is 0.28-0.47 and 0.43-0.50.
- The models' error starts at contact changes: the 24 % of steps within 20 ms of one hold 38-49 % of the one-step error
  in the door's angle. The gap to the physics then grows mostly while the hand is off the door (62-67 % of the growth),
  and the orderings flip after the contacts.

    Two physics runs with different rounding drift apart in the same places.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/ranking/ranking.png" alt="Left: Spearman's rho between each learned simulator's policy scores and the physics', over the policies of the model's own algorithm, of the other algorithm, and over all of them by return and by opening rate, for the Adroit door (241 policies) and the racing quadrotor (50 policies). Right: where the door's error starts and where the gap to the physics grows, per class of step, beside two runs of the physics" width="100%"/></p>
<p align="center"><i>Each dot one world model, three seeds per algorithm.<br>Right: the door's angle; near a contact change:
within 20 ms of one.</i></p>

In practice, on a contact-free task like the quadrotor, a learned simulator can stand in for the physics when choosing
among policies. With contact, as on the door, its ranking is a rough guide for policies like its own training data and
unreliable for others; compare those in the physics.

The tables, the measure and the check follow.

A learned simulator can score a policy the way the physics does. The policy acts on the model's state, the model steps,
and the task's own scoring reads the states. We scored the same policies in the physics and in six learned simulators
per task: the world models of three SuperTrack and three SuperMimic runs. Then we compared the orderings.

![Rank agreement with the physics, and where the door's error starts and grows](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/ranking/ranking.png)

*Each dot one world model, three seeds per algorithm. Right: the door's angle; near a contact change: within 20 ms of
one.*

## What we found

On a task without contact, the racing quadrotor, yes. On a task with contact, the Adroit door, only roughly, and only
for policies close to the model's own training data; the disagreement starts where contacts change.

- On the racing quadrotor, which flies without contact, the orderings agree. Spearman's rho is 0.995-1.000 for 50
  policies over the whole 17.3 s flight, and at least 0.992 at every shorter length from 0.25 s. All six models pick the
  physics' best policy, and every start ends the same way in the model as in the physics.
- On the Adroit door, which has contact, the orderings agree only for policies close to the model's own training data.
  A model orders its own algorithm's policies at rho 0.35-0.68 (SuperTrack's models) and 0.34-0.72 (SuperMimic's). It
  orders the other algorithm's at -0.00 to 0.15 and 0.03-0.46.
- Running the door's physics again, with only the rounding of the policy's arithmetic changed, gives rho 0.997.
- Each model underrates the other algorithm's policies. So over all 241 door policies the result depends on which
  algorithm's policies lead on the chosen score. By return, where SuperTrack's lead (8.05 against 7.79 on average), rho
  is 0.66-0.77 for SuperTrack's models and -0.30 to -0.44 for SuperMimic's.

    By opening rate, where SuperMimic's lead (98.1 % against 95.4 % of starts), it is 0.28-0.47 and 0.43-0.50.

- The models' error starts at contact changes: the hand touching or leaving the handle or the door, and the latch
  releasing. The 24 % of steps within 20 ms of a change hold 38-49 % of the one-step error in the door's angle, and
  51-61 % of the one-step error in the latch's angle.
- The gap to the physics then grows mostly while the hand is off the door and the door swings freely: 62-67 % of the
  growth falls in those 47 % of the steps. From 0.5 s to 1.5 s, while the hand works the handle and the door, the mean
  gap in the door's angle falls from 65-112 to 26-70 mrad. By the end of the clip it is 228-669 mrad.
- The orderings flip after the contacts. For a separated pair that a model orders the wrong way, its return error
  first outweighs the physics' gap at a median of 0.85-1.89 s; the hand meets the door at 0.61 s.
- Two physics runs with different rounding drift apart in the same places. 91 % of their first 1 mrad differences start
  in contact or next to a contact change, and 72 % of their later growth happens in free motion.
- Length alone does not break the ordering. On the quadrotor the closed loop keeps each model within 0.03-0.22 mm
  (SuperTrack's models) and 0.08-1.31 mm (SuperMimic's) of the physics (medians over 17 s). Run open loop, the same
  models drift 8.7 and 10.7 mm in 1 s ([drift over long rollouts](../benchmarks/ndm_drift/results.md)).

In practice, on a contact-free task like the quadrotor, a learned simulator can stand in for the physics when choosing
among policies. With contact, as on the door, its ranking is a rough guide for policies like its own training data and
unreliable for others; compare those in the physics.

## How we measured

- Door policies: every 500th training iteration, from 500 to 20,000, of three SuperTrack and three SuperMimic runs of
  the most accurate configurations (240 policies), plus the demonstration's own controls.
- Quadrotor policies: the 50 different policies trained on the ellipse, from both algorithms, every tuned setting and
  seed.
- Simulators: the physics (MuJoCo's C library; for the quadrotor it steps the drone as the task's MuJoCo Warp does), and
  the world models of the three SuperTrack and three SuperMimic runs of the most accurate configuration. The same six
  models score every policy. We also scored each policy in its own run's model.
- Starts: the door's 256 evaluation starts, with the door and latch started up to 0.3 rad open (226 steps), and 256
  perturbed starts of the quadrotor's flight (1,734 steps). Every simulator starts from the same states and uses the
  task's own scoring.
- Ranking: door policies by mean return, and by opening rate. Quadrotor policies by mean position error up to a
  termination; ranking by success first and then the error gives the same agreement. We report Spearman's rho and
  Kendall's tau-b.

    A pair counts as separated when the physics' paired difference over the starts is larger than two standard errors.

- Where the error starts: MuJoCo's contacts on the physics' states give the contact changes. At every control step we
  measure the model's one-step error from the physics' state, and the growth of the gap between the two closed-loop
  rollouts.

## The check

- The door's physics, run here in fp32 on a CPU, reproduces the published finals. The opening rate is 99.2 ± 1.0 % and
  99.7 ± 0.5 % (published 99.3 ± 0.8 % and 99.5 ± 0.9 %). The return is 8.167 ± 0.050 and 7.934 ± 0.057 (published 8.165
  ± 0.054 and 7.927 ± 0.066). A repeat gives the same numbers bit for bit.

    The demonstration's controls give 65.23 % and 6.1009, as recorded.

- Single door policies move with the rounding. A GPU, a CPU and an fp64 policy agree on 98.6 % of the openings, and a
  policy's mean return moves by 0.007 on average (at most 0.055). The orderings stay at rho 0.997.
- The quadrotor's unperturbed start reproduces every policy's recorded error to 0.00012 mm, and every success.

## Adroit door

| learned simulator | rho, own algorithm's / other's policies | rho, all 241, by return | by opening rate | Kendall's tau-b, by return |
| --- | ---: | ---: | ---: | ---: |
| SuperTrack's model, seed 0 | 0.681 / 0.146 | 0.767 | 0.279 | 0.561 |
| SuperTrack's model, seed 1 | 0.350 / 0.049 | 0.681 | 0.470 | 0.471 |
| SuperTrack's model, seed 2 | 0.372 / -0.001 | 0.661 | 0.311 | 0.455 |
| SuperMimic's model, seed 0 | 0.719 / 0.456 | -0.297 | 0.500 | -0.124 |
| SuperMimic's model, seed 1 | 0.335 / 0.028 | -0.436 | 0.430 | -0.270 |
| SuperMimic's model, seed 2 | 0.629 / 0.091 | -0.376 | 0.483 | -0.213 |
| each policy's own run's model | 0.391 / 0.818 (SuperTrack's / SuperMimic's policies) | 0.647 | 0.530 | 0.493 |
| the physics, run again |  | 0.997 |  | 0.959-0.961 |

How often a pair of policies changes its order, and how often the learned simulator and the physics agree on whether a start opens the door:

| learned simulator | separated pairs reversed, by return | starts whose opening agrees |
| --- | ---: | ---: |
| SuperTrack's model, seed 0 | 17.8 % | 68.4 % |
| SuperTrack's model, seed 1 | 23.2 % | 70.9 % |
| SuperTrack's model, seed 2 | 23.9 % | 77.5 % |
| SuperMimic's model, seed 0 | 57.7 % | 52.0 % |
| SuperMimic's model, seed 1 | 65.7 % | 57.1 % |
| SuperMimic's model, seed 2 | 62.6 % | 59.3 % |
| each policy's own run's model | 22.7 % | 91.6 % |
| the physics, run again | 0.004-0.03 % | 98.6 % |

- SuperTrack's models score SuperTrack's policies 0.70-0.91 below the physics' return, and open the door on 62-70 % of
  starts against 95.4 %. They score SuperMimic's policies 0.89-1.35 below, and open on 69-83 % against 98.1 %.
- SuperMimic's models score SuperMimic's policies 0.23-0.38 below, and open on 94-98 % against 98.1 %. They score
  SuperTrack's policies 2.46-3.02 below, and open on 5-17 % against 95.4 %.
- Of the pairs within one standard error of each other, every model reverses about half (45-51 %).
- Over all 241 policies by return, rho is highest at 0.3-0.8 s (0.86-0.89 for SuperTrack's models, 0.40-0.62 for
  SuperMimic's) and ends at the values in the table.

## Racing quadrotor

| learned simulator | rho, own algorithm's / other's policies | rho, all 50 | Kendall's tau-b |
| --- | ---: | ---: | ---: |
| SuperTrack's model, seed 0 | 0.997 / 1.000 | 1.000 | 0.995 |
| SuperTrack's model, seed 1 | 0.998 / 0.998 | 1.000 | 0.993 |
| SuperTrack's model, seed 2 | 0.996 / 0.997 | 0.999 | 0.990 |
| SuperMimic's model, seed 0 | 0.994 / 0.985 | 0.997 | 0.972 |
| SuperMimic's model, seed 1 | 0.988 / 0.970 | 0.995 | 0.959 |
| SuperMimic's model, seed 2 | 0.995 / 0.991 | 0.998 | 0.982 |
| each policy's own run's model | 0.994 / 0.976 (SuperTrack's / SuperMimic's policies) | 0.996 | 0.967 |

How many pairs of policies change their order, and how far apart the two closed-loop rollouts are:

| learned simulator | separated pairs reversed | near-equal pairs reversed | closed-loop gap to the physics |
| --- | ---: | ---: | ---: |
| SuperTrack's model, seed 0 | 0 of 968 | 3 of 22 | 0.04-0.21 mm |
| SuperTrack's model, seed 1 | 2 of 968 | 2 of 22 | 0.03-0.22 mm |
| SuperTrack's model, seed 2 | 2 of 968 | 4 of 22 | 0.05-0.18 mm |
| SuperMimic's model, seed 0 | 8 of 968 | 9 of 22 | 0.24-1.31 mm |
| SuperMimic's model, seed 1 | 13 of 968 | 12 of 22 | 0.33-1.21 mm |
| SuperMimic's model, seed 2 | 6 of 968 | 5 of 22 | 0.08-1.17 mm |
| each policy's own run's model | 12 of 968 | 8 of 22 | 0.18-0.89 mm |

- The gap is the median over the 45 policies that finish every flight of each policy's median over the starts, read at
  0.25-17.3 s.
- The other five policies leave the track after 3.7-4.2 s on average. They do so in every simulator, within 0.022 s of
  the physics.

## Where the door's error starts

Each number is a quantity's share in a class of control steps, divided by that class's share of the steps. 24.3 % of
the steps lie within 20 ms of a contact change, 28.8 % are in contact, and 46.8 % are free.

| | near a contact change | in contact | free |
|---|---:|---:|---:|
| one-step error, door angle: SuperTrack's / SuperMimic's models | 1.56-1.63 / 1.83-1.99 | 0.97-1.04 / 0.63-0.76 | 0.66-0.73 / 0.71-0.75 |
| one-step error, latch angle | 2.33-2.50 / 2.11-2.17 | 0.97-1.14 / 1.14-1.21 | 0.22-0.24 / 0.29-0.30 |
| growth of the gap, door angle | 0.79-1.08 / 1.00-1.04 | 0.36-0.46 / 0.41-0.47 | 1.35-1.44 / 1.32-1.34 |
| two physics runs: growth of the gap, door angle | 0.63 | 0.43 | 1.54 |
| two physics runs: where they first differ by 1 mrad | 1.57 | 1.83 | 0.19 |

- Within 20 ms of a contact change, the one-step error of the door's angle is 1.03-1.85 mrad for SuperTrack's models and
  1.74-3.99 mrad for SuperMimic's. At random times of the same starts it is 0.73-1.03 and 1.15-1.92 mrad.
- For a separated pair that a model orders the wrong way, its return error first outweighs the physics' gap at a median
  of 1.11-1.56 s (SuperTrack's models), 0.85-0.92 s (SuperMimic's) and 1.89 s (each policy's own model). The hand meets
  the door at 0.61 s and leaves the handle at 0.86 s (medians).
