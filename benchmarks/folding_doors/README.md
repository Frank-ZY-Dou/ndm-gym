# From drawers to three-panel folding doors

How much interaction do SuperTrack and SuperMimic need to learn to open a door as its mechanical constraints change?
The main case is a three-panel folding door. Moving its handle can leave a panel across the opening, so the task
measures the space the robot clears.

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
