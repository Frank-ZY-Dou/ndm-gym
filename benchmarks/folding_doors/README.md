# From drawers to three-panel folding doors

How much interaction do SuperTrack and SuperMimic need to learn to open a door as its mechanical constraints change?
The main case is a three-panel folding door. Moving its handle can leave a panel across the opening, so the task
measures the space the robot clears.

## Reproduce the CPU checks

Use the repository's test environment and run from the repository root.

```sh
python -m benchmarks.folding_doors.panda
python -m benchmarks.folding_doors.drawer
python -m pytest -q tests/test_folding_doors.py
```

The first command fetches the [Panda model and meshes](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
into `data/folding_doors`. Each load checks the SHA-256 manifest. Without the model, pytest skips the Panda
rollout and still checks the passive rail, geometry and input integrity offline.

### Drawer

`Drawer.reset()` closes the fingers for 0.5 s before the episode and checks for a stationary grasp with both
fingers touching the handle. The drawer has a passive 20 cm slide. The Panda uses gravity compensation,
a finger servo with stiffness 1500 and damping 40 in tendon coordinates, and the original actuator force limits.
Contact uses an elliptic friction cone with impratio 10.

At 50 Hz, `step(action)` accepts seven joint targets in radians and one gripper command (0 closed, 255 open).
It returns a copy of positions followed by velocities, normalized travel, done and success. The 10 s clock
excludes settling. Travel must stay at or above 18 cm for 0.5 s, checked every physics step.
The command-line smoke test uses differential inverse kinematics to pull 19.5 cm. The negative control
repeats the hand path with open fingers. Neither run uses a trained policy.

### Probe clearance

In a top view, x spans the frame and y is depth. A rigid probe moves straight along y at constant x.
Clip each rectangular panel footprint to the swept depth interval, project onto x, merge blocked intervals
and subtract the two side margins from the widest remaining gap. The arm and gripper are excluded so this
metric measures the fixture alone. It assumes panels cover the probe height and ignores paths that turn.
`Aperture.measure` returns centimetres and a fraction of a supplied maximum. Calibrate that maximum
on the actual reachable opening with the same margins before evaluating a physical fixture.

The geometric regression uses three 30 cm panels, each 1.2 cm thick, in a 90 cm frame. It checks the
depth band from −10 to +10 cm with 5 mm clearance per side. Both poses put the handle at (67, 0) cm
and the second hinge at (49, 24) cm. Reflecting the first hinge across the line from the pivot to the
second hinge preserves all three lengths. In one pose the middle panel prevents a 25 cm probe from
passing. Omitting that panel would incorrectly allow passage. These are geometry test cases. Reachability
under a particular set of guides remains to be checked in a folding-door simulation.

## Scope

Use a fixed-base Franka Panda with a parallel gripper in MuJoCo. Start with a settled physical grasp on the handle.
Only the robot is actuated. Contact transmits force to the passive mechanism throughout the episode.
This isolates the opening motion from reaching and grasp acquisition. [Adroit Door](../adroit_door/) tracks a
hand demonstration, and [#19](https://github.com/Frank-ZY-Dou/ndm-gym/pull/19) studies mobile manipulation.

| Mechanism | What changes |
| --- | --- |
| Drawer | Straight travel provides a baseline for pulling against friction. |
| Side-hinged cabinet | The handle follows a horizontal arc. |
| Bottom-hinged flap | Gravity changes the load along a vertical arc. |
| Two-panel fold | A sliding guide constrains two hinged panels. |
| Three-panel fold | A third panel can obstruct the opening even when the leading edge moves. |

For the folding cases, specify hinge limits, guide placement and the initial fold before training. Check that
each mechanism opens through handle contact alone and that the arm can reach the full path. Record the independent
degrees of freedom after imposing the guides. Panel count alone does not determine this number.

## First comparison

Train a separate policy per mechanism and method. For each door, share the reference motion, observations, action
limits, tuning budget, seeds and evaluation starts across methods. Reserve variations in friction, mass and handle
position for held-out evaluation. Freeze the splits, seeds, evaluation interval and interaction cap before training.

- Define progress as normalized drawer travel or the fraction of the clear aperture available to a rigid probe.
  For doors, measure the largest contiguous unobstructed span across the opening (height for the flap, width
  otherwise), accounting for every panel. Fix probe depth and clearance per fixture before runs.
- Count success when progress stays at or above 90% for 0.5 seconds within a 10-second episode.
  Verify the metric on closed, fully open and partially folded states with an obstructing middle panel.
- Measure training cost in simulator transitions to the first evaluation with at least 90% success on a fixed
  validation set. Stop there or at the shared cap. Report every seed and mark missed targets explicitly.
- On held-out starts, report success, simulated time to stable opening, peak contact force and grasp loss.
  Report failures alongside completion times. Compare multi-step model predictions with simulator rollouts
  under the same actions, including the onset of folding.

A follow-up question is whether one policy can adapt to an unseen mechanism from recent motion and force feedback
without receiving the joint type or hinge locations.
