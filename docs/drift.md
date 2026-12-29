# Drift over long rollouts

A world model run open loop drifts away from the simulator at a rate set by the system: the quadrotor integrates its
errors, the balancing G1 amplifies them, and the Adroit hand's servos pull its joints back to their targets.

Training never runs the model that far: each imagined rollout lasts the task's horizon (100, 32 and 16 steps here) from
a state the simulator recorded, the simulator's actions and starts are perturbed, and the policy is scored closed loop
in the simulator.

| error after k open-loop steps | SuperTrack | SuperMimic |
|---|---:|---:|
| **racing quadrotor: position, mm** | | |
| k = 1 | 0.016 | 0.92 |
| 8 | 0.22 | 2.1 |
| 32 | 1.4 | 3.1 |
| 128 | 13 | 16 |
| **G1 on LAFAN1: tracked bodies, mm** | | |
| k = 1 | 0.53 | 0.33 |
| 8 | 3.1 | 3.4 |
| 32 | 20 | 23 |
| 128: fallen, % | 91 | 93 |
| **Adroit door: hand joints, mrad** | | |
| k = 1 | 7.1 | 6.5 |
| 8 | 26 | 28 |
| 32 | 47 | 49 |
| 128 | 60 | 52 |

The imagined horizon is 100 steps on the quadrotor, 32 on the G1 and 16 on the Adroit door.

SuperTrack's / SuperMimic's world model of each task's most accurate configuration, mean of three seeds trained on
A100s, run in fp32 on a CPU. Fallen: the rollouts that the task's own termination test has ended.

**In short:** the error compounds fastest where the robot itself is unstable, but policies learn only from each
rollout's first 16 to 100 steps, where it is 8.7 / 10.7 mm, 20 / 23 mm and 29 / 37 mrad.

Trained this way, with noisy actions and perturbed starts, the policies end up tighter than their models drift: in the
simulator they track the quadrotor's ellipse to 3.1 / 5.7 mm and the G1's clips to 10.8 / 16.7 mm, and open 99.3 / 99.5
% of the doors ([the measurements and the training side](../benchmarks/ndm_drift/results.md)).

The G1's policies here are the training seeds 7-9 of `lafan1-supertrack-accurate` and `lafan1-supermimic-accurate`: 10.8 ± 0.0 and
16.7 ± 0.1 mm after 3 h on one A100 40GB SXM4. The [LAFAN1 page](tasks/lafan1.md) reports the seeds 12-14 of the same two
configurations, at the same budget: 10.8 ± 0.2 and 16.4 ± 0.3 mm.
