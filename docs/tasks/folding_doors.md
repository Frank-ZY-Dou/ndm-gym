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

Both methods learn to open the fixtures offline from one scripted demonstration, on the CPU. The pilots are evaluated in MuJoCo:
[drawer](../../benchmarks/folding_doors/drawer_pilot.md), [door](../../benchmarks/folding_doors/trifold_pilot.md).
