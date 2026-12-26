# Drawer and folding door checks

Contributed by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)).

A fixed-base Franka Panda starts with both fingers on the handle. Contact alone moves the passive fixture.
Scripted motions in MuJoCo isolate the opening mechanics from reaching and learning a grasp.

| goal | configuration | result |
| --- | --- | --- |
| hold a drawer open | 20 cm rail, 50 Hz control | 19.50 cm at 2.26 s |
| measure the passage at a fixed handle position | two layouts, three 30 cm panels each | 21.52 cm and 48.78 cm |
| open and close a guided door | one 8 s cycle with 12, 24 and 12 cm panels | 34.08 cm peak clearance, 0.10 mm return error |

Only one layout admits a 25 cm probe, even though the handle is in the same place.

## Reproduce the CPU checks

Run from the repository root with the test dependencies installed. The values above use MuJoCo 3.15.0 on CPU.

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
Once the hold is complete, the next observation reports success even if the drawer slips back before that control step ends.
The scripted pull uses differential inverse kinematics to move the hand 19.5 cm.
Repeating the motion with open fingers leaves the drawer closed.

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
of 34.05 cm. The simulated opening stays within 1 mm of this value during the final 0.5 s of the hold. The reported width uses
actual hinge positions and keeps small excursions from compliant stops. The fraction is capped at one.
The probe crosses the middle of the leaves at rail depths from −10 to +10 cm. The handle bracket is
above this cross-section.

The Panda follows a smooth handle path for 3.2 s, holds for 0.8 s, and reverses with the same timing.
The servo corrects for slip using the difference between hand and carriage travel. It commands only
the Panda. At 50 Hz the test checks two-finger contact, absence of other contacts, fold direction,
pin error below 0.1 mm and return to within 1 mm of closed. A second pass with the fingers open leaves
the door closed.

## Reproduce both pilots

With the Panda assets installed, run from the repository root in a fresh Linux environment.
The recorded CPU runs used Python 3.13.13, torch 2.15.0+cpu, NumPy 2.5.5 and MuJoCo 3.15.0.
Only `cpu_pilot` checks MuJoCo's version. The other commands on this page use the installed version.
Use a new output directory. The runner uses one torch thread and deterministic algorithms.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.folding_doors.cpu_pilot logs/cpu315
diff -u benchmarks/folding_doors/episodes.csv logs/cpu315/episodes.csv
```

[episodes.csv](episodes.csv) contains 72 policy episodes and two scripted references.
Filter by fixture, method, stage, seed and setting (drawer friction loss in N or door damping
in N·s/m). For scripts, only contact and command statistics are recorded. The nominal settings
are 1 N and 2 N·s/m respectively. Each run saves both checkpoints and the nominal final
trajectory. Floating-point differences across systems can affect contact and subsequent motion.

## Drawer training pilot

See [pilot results by seed](drawer_pilot.md) for the physical evaluations and contact checks.

Run on Linux with the Panda assets above. The default device is CPU. For CUDA training add
`--device cuda` to each training command and to the evaluator for CUDA inference. Each output directory must be new.

```sh
mkdir -p logs
python -m benchmarks.folding_doors.prepare_drawer logs/drawer.pt
for method in supertrack supermimic; do
    python -m benchmarks.folding_doors.train_drawer --method "$method" --seed 0 \
        --data logs/drawer.pt --output "logs/$method-0"
    python -m benchmarks.folding_doors.eval_drawer "logs/$method-0"
done
python -m pytest -q tests/test_drawer_training.py
```

The export contains one physical pull (positions, velocities, controls, initial setpoint and MJCF
layout). Omit `--data` to regenerate it during training. The same transitions are reused offline.
This checks the training pipeline at a fixed update budget. It does not measure online sample efficiency.

Both methods use the repository's Door algorithms and MJCF world models. The policy sees the current
ten joint positions and the next ten reference positions, including drawer travel. After the last
reference frame the target stays fixed. The action prior is zero throughout. Network outputs are
offsets from the stationary grasp with arm scales (0.02, 0.85, 0.02, 0.95, 0.02, 0.30, 0.02) rad
and a gripper range of 0 to 10 on the 0 to 255 command scale. These limits specialize the policy
to pulling from a pre-grasp. It cannot learn a full release and regrasp.

1. Fit each world model for 300 updates on batches of 64 four-step windows. SuperTrack predicts
   accelerations and SuperMimic predicts increments.
2. Fit the policy to the demonstrated controls for 1,600 full-batch updates at learning rate 0.001.
3. Start a fresh policy optimizer at 0.00001 and take 100 four-step imagined updates. SuperTrack
   balances arm and drawer position errors. SuperMimic uses exponential rewards with widths
   0.04 rad and 0.01 m and a learned critic.

The evaluator reloads `final.pt` in CPU MuJoCo, compares it with `imitation.pt` and checks the
zero-output policy. Use `--final-only` for a standalone final checkpoint. Report time in simulated
seconds, drawer travel, tracking RMSE over the episode and whether either finger lost contact at
a control sample. The nominal slide friction loss is 1 N. The 0.5 and 2 N runs are sensitivity
checks from the same start. No reference actions, IK controller or post-reset state assignments
are used for evaluation. A successful imitation baseline already opens the drawer, so final success
alone cannot establish a benefit from the world-model updates.

## Three-panel opening pilot

The [three-panel results](trifold_pilot.md) report measured clearance, contact loss and the
limitations of the reduced world model. The trainer shares one opening demonstration across
both methods and all seeds. Use a fresh output directory. The default device is CPU.

```sh
python -m benchmarks.folding_doors.train_trifold --seeds 0 1 2 --output logs/trifold
python -m benchmarks.folding_doors.eval_trifold logs/trifold/supertrack-0/final.pt
python -m benchmarks.folding_doors.eval_trifold logs/trifold/supermimic-0/final.pt
python -m pytest -q tests/test_trifold_training.py
```

Add `--device cuda` to the training command to train on a GPU. Add it to the replay commands for GPU
inference. Add `--record path.npy` to save the nominal rollout's 13 physical joint positions at each
50 Hz control sample.

## Online comparison

Both methods continue from the pilot's training in simulated episodes. The measure is the number of online
transitions until a policy opens at least 18 of 20 validation conditions. On Linux with the Panda assets above:

```sh
python -m benchmarks.folding_doors.online_study run logs/online --workers 8
python -m benchmarks.folding_doors.online_study test logs/online
python -m pytest -q tests/test_folding_doors_online.py
```

Every run takes one CPU thread and about 1 GB. Networks and physics both run on CPU. `run` keeps finished runs when it is
started again. `test` starts only after all runs have ended and evaluates their last checkpoints once.
`--velocity mean` repeats the whole comparison with another definition of the recorded velocity (below). `--end-on-failure`
repeats its runs without imitation with training episodes that end at a failure.

The same settings hold for SuperTrack and SuperMimic:

- **Conditions.** [conditions.json](conditions.json) holds 20 validation and 20 test conditions for each fixture, drawn
  with seed 28 by `python -m benchmarks.folding_doors.conditions OUT.json`. They scale the moving parts' mass and the rail's
  friction loss (drawer) or damping (door) by 0.5 to 2, uniformly in the logarithm. Only the scripted controller screens them.
- **Start.** The pilot's 300 model updates, 1,600 imitation updates and 100 imagined policy updates on the demonstration.
  Half of the runs leave the imitation updates out.
- **Online training.** One model and one policy update follow every four transitions, on 64 windows of four transitions drawn
  from the demonstration and all online episodes. Every episode has its own condition from the same range. Gaussian noise with a
  standard deviation of 0.01 is added to the normalized action.
- **Episodes.** A training episode ends when the fixture has opened or after 10 s, as in the evaluation. With `--end-on-failure`
  it also ends with the first transition after which the hand or the fixture is more than 15 cm from its reference, the
  library's limit for hand-object tracking. SuperMimic's imagined rewards and value are then weighted by the probability of
  having stayed within it. SuperTrack's loss has neither, so only its episodes end.
- **Checkpoints.** The policy is validated and saved at zero and at every 5,000 transitions. A run ends at 18 of 20 openings
  or at 100,000 transitions.
- **Actor rate.** Seed 3 compares 0.00001 and 0.00003 for each method and fixture, without imitation and with at most 20,000
  transitions. The better one has fewer transitions to 18 of 20, then more openings, then the lower tracking error.
  A run has one actor rate, also for the start's imagined updates.
- **Seeds.** 0, 1 and 2, with and without imitation.

The state that a run records holds the simulator's velocity at the end of each control step, as in the pilot. With
`--velocity mean` it holds the step's change of position over its length.
