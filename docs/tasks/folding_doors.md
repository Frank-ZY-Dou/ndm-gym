# Drawer and folding door checks

Contributed by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26),
[#28](https://github.com/Frank-ZY-Dou/ndm-gym/pull/28)).

A fixed-base Panda pulls a passive drawer and opens and closes a guided three-panel door in MuJoCo.

| goal | configuration | result |
| --- | --- | --- |
| hold the drawer open | scripted pull on CPU, at least 18 cm for 0.5 s | 19.50 cm at 2.26 s |
| open the door and close it again | scripted 8 s cycle on CPU | 34.08 cm peak clearance, 0.10 mm return error |

With the fingers open, both fixtures stay closed. [Reproduce the checks and measure clearance](../../benchmarks/folding_doors/README.md).

## The clearance of a folded door

How much room does a folded door leave? Two layouts can put the handle in the same place while only one
lets a 25 cm probe through. The test projects every panel across the probe's path. It measures the widest
straight passage after allowing 5 mm on each side. The robot is excluded from this measurement.

| goal | configuration | result |
| --- | --- | --- |
| distinguish two folds at the same handle position | three 30 cm panels in a 90 cm frame | 21.52 cm and 48.78 cm of clearance |
| check motion through contact alone | guided 12, 24 and 12 cm panels, scripted Panda motion | 34.08 cm peak clearance, 0.10 mm return error |
| hold a drawer open | 20 cm rail, scripted Panda pull | 19.50 cm at 2.26 s |

The two layouts test the geometry calculation. The guided door is a separate physical model.

Run the [CPU checks](../../benchmarks/folding_doors/README.md) from the repository root with the test dependencies installed.
The first command downloads the Panda model and meshes. Both motions start with the gripper on the handle.

```bash
python -m benchmarks.folding_doors.panda
python -m benchmarks.folding_doors.drawer
python -m benchmarks.folding_doors.trifold
python -m pytest -q tests/test_folding_doors.py tests/test_trifold.py
```

These commands use scripted controls in MuJoCo. With the fingers open, both mechanisms stay closed.

## SuperTrack and SuperMimic on both fixtures

Both methods learn to open the fixtures from one demonstration. They train first offline, then online in simulated episodes. The target is a
policy that opens at least 18 of 20 conditions with other masses and rail loads. How many online transitions does each need to reach it?

| goal | configuration | result |
| --- | --- | --- |
| open both fixtures before the first online transition | SuperTrack or SuperMimic with the pilots' imitation | at least 18 of 20 validation conditions in all 24 runs |
| open the drawer without imitation, fewest online transitions | SuperTrack, main set, episodes up to 10&nbsp;s, actor rate 0.00003 | 5,000 / 5,000 / 5,000 transitions (three seeds, CPU) |
| open the door without imitation, fewest online transitions | SuperTrack, main set, episodes up to 10&nbsp;s, actor rate 0.00003 | 5,000 / 10,000 / 10,000 transitions (three seeds, CPU) |

With imitation both methods open both fixtures before the first online transition. Without it SuperTrack needs fewer online transitions than
SuperMimic in three of four cases when a training episode may last 10 s, and in three of four when a failed episode ends. In the other two
cases their ranges overlap.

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

The table counts simulated transitions, not time. Networks and physics ran on CPU (Xeon Platinum 8357B). In the main set, the recorded
velocity is the simulator's velocity at the end of a control step. In the second, it is the step's mean. There are two rules for training
episodes. Under "up to 10 s", an episode continues after a failure. Under "end at a failure", it ends on failure. A failure occurs when the
hand or the fixture is more than 15 cm from its reference. `>100,000 (n/20)` marks a run that reached its limit without reaching the target.
The run opens n of 20. <sup>a</sup> The actor rate is 0.00001. In every other cell, it is 0.00003.

[Results, how the last policies open the fixtures, and all settings](../../benchmarks/folding_doors/online.md) · offline pilots:
[drawer](../../benchmarks/folding_doors/drawer_pilot.md), [door](../../benchmarks/folding_doors/trifold_pilot.md)
