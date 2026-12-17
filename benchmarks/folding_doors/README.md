# From drawers to three-panel folding doors

How much interaction do SuperTrack and SuperMimic need to learn to open a door as its mechanical constraints change?
The main case is a three-panel folding door. Moving its handle can leave a panel across the opening, so the task
measures the space the robot clears.

## Reproduce the CPU checks

Use the repository's test environment and run from the repository root.

```sh
python -m benchmarks.folding_doors.panda
python -m benchmarks.folding_doors.drawer
python -m benchmarks.folding_doors.trifold
python -m pytest -q tests/test_folding_doors.py tests/test_trifold.py
```

The first command fetches the [Panda model and meshes](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
into `data/folding_doors`. Each load checks the SHA-256 manifest. Without the model, pytest skips the Panda
rollouts and still checks the passive fixtures, geometry and input integrity offline.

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
under a particular set of guides is not assumed. The guided fixture below has different dimensions.

### Guided three-panel door

Top view of the pre-fold and the open stop, with the handle offset toward the robot. The dots trace
the straight guide. A is the fixed pivot, B and C are vertical hinges and D is the sliding end pin.

```text
     Start (12°)                           Open (76°)
           B                                B
         /   \                             / \
       /       \                          /   \
     A...........\...........D           A.....\.....D...................
                   \       / |                  \   /|
                     \   /   |                   \ / |
                       C     H                    C  H
```

The 12, 24 and 12 cm leaves form a symmetric Z. For pivot angle θ their headings are θ, −θ and θ.
An ideal passive gear couples the relative angles at B and C with ratio −1. A pin constraint connects
the last leaf to a carriage that can only slide along x. These constraints leave one independent
coordinate. The 12° lower stop selects the fold direction before the gripper moves. The straight
configuration at 0° would have zero first-order handle travel per degree of rotation.

The end pin lies at x = 48 cos θ cm. At 76° the last panel's outer face extends another 0.3 sin θ cm.
Subtracting this from the closed span and reserving 0.5 cm on each side gives a nominal maximum gap
of 34.05 cm. The test checks this against the simulated opening within 1 mm. The reported width uses
actual hinge positions and keeps small excursions from compliant stops. Only the fraction saturates at one.
The probe crosses the middle of the leaves at rail depths from −10 to +10 cm. The handle bracket is
above this cross-section.

The Panda follows a smooth handle path for 3.2 s, holds for 0.8 s, and reverses with the same timing.
The servo corrects for slip using the difference between hand and carriage travel. It commands only
the Panda. At 50 Hz the test checks two-finger contact, absence of other contacts, fold direction,
pin error below 0.1 mm and return to within 1 mm of closed. A second pass with the fingers open must
leave the door closed. This is a scripted mechanics check, separate from the policy comparison.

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
