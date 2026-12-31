# Partner dancing with a hand hold: two G1s on InterHuman's dances

Contributed by [Anna Deng](https://github.com/annadeng8) ([#22](https://github.com/Frank-ZY-Dou/ndm-gym/pull/22)).

The task and the rules of its benchmark, fixed before its runs ([the task](../../docs/tasks/g1_partner_dance.md),
[results](results.md)). The task extends [Two G1s](../../docs/tasks/two_g1s.md), in which two G1s track a retargeted
two-person clip in one scene, to dances in which the people hold hands for seconds at a time.

## Task

A held hand joins two floating-base bodies, each balancing against the other's pull. In Two G1s each robot's step, in
the world model and in the policy, is computed from its own state alone, which suits boxing, where contacts are brief.
The task adds a grip between the held hands and, behind a flag, one state for the pair, and measures how much of the
reference's holding the robots keep. SuperTrack and SuperMimic train the policy, as in Two G1s.

- **Clips:** [InterHuman](https://github.com/tr3e/InterGen) (CC BY-NC-SA 4.0), converted locally with
  `tools/convert_interhuman.py` (it needs a licensed SMPL model) and not redistributed, as for Two G1s; the versions and
  licences of what the clips are made from:
  [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md#partner-dancing-two-g1s). Of the clips whose descriptions
  mention dancing and hands, 21 were retargeted and measured with `tools/pair_hand_gap.py`. The benchmark's are the
  seven whose most-held pair of hands is within 5 cm for at least 2.5 s (in the other 14, at most 2.3 s). 2544 is cut to
  its hand-in-hand stretch, frames 550-1310 of the converted clip, shifted so that the pair's pelvis midpoint starts at
  the origin, as the converter places a clip. One policy per clip, as in Two G1s.

  | clip | length | the hold | held pair | held hands within 5 cm | longest unbroken | partings over 0.1 s |
  |---|---|---|---|---|---|---|
  | 1922 | 2.6 s | closed | p1's right, p2's left | 2.6 s (99%) | 2.6 s | 0 |
  | 2203 | 15.5 s | closed, let go after 11.4 s | p1's left, p2's right | 8.8 s (57%) | 4.0 s | 4 |
  | 2257 | 9.4 s | closed | p1's right, p2's left | 6.8 s (72%) | 3.2 s | 6 |
  | 6735 | 7.6 s | closed, barely travels | p1's right, p2's left | 5.5 s (72%) | 5.5 s | 0 |
  | 1995 | 7.2 s | one hand: a brief closed hold, then a twirl at arm's length (4.1-6.3 s) | p1's left, p2's right | 5.1 s (71%) | 2.1 s | 1 |
  | 2255 | 12.4 s | hand in hand; the partners change places, the first time at 3.46 s | p1's right, p2's left | 10.2 s (83%) | 3.5 s | 5 |
  | 2544, 11.0-26.2 s | 15.2 s | hand in hand at arm's length, moving slowly | p1's right, p2's left | 14.7 s (97%) | 14.4 s | 1 |

- **Success:** a pair succeeds when neither robot terminates, as in Two G1s.
- **Simulator and scene:** those of Two G1s: Isaac Lab 3 with MuJoCo-Warp, two G1s per environment, a pair resetting and
  ending together, 4,096 robots in 2,048 environments.

## What the task adds

- **Grip** (`--grip`, with `--paired`, in `ndm-train` and `ndm-eval`): a ball joint (MuJoCo's CONNECT equality, at
  MuJoCo's default `solref` and `solimp`) between the held hands, one per world, the same pair of hands in every clip
  of a run. At the end of a control step it switches on where the reference holds the hands at the next frame (its hold
  windows, below) and their surface gap is at most 5 cm, over 64 points of each hand's meshes as
  `tools/pair_hand_gap.py` takes them; its anchor is the midpoint of the two nearest points, fixed in each hand. It
  stays on, however far the hands drift, until the window ends, its force passes a release cap of 100 N (about 30% of a
  G1's weight, 327 N in its MJCF) or the episode resets; after a release it grips again only once the hands have been
  more than 5 cm apart. Its force, the norm of its three constraint rows' forces at the control step's last substep, is
  read once per control step. An episode's first step has it off, and in an evaluation a pair's grip is off for good
  once either robot is done. A ball joint rather than a weld, because the dances twirl under joined hands and the G1's
  wrist pitch and yaw motors give 5 N·m. It is switched inside the captured CUDA graph by writing the solver's
  `eq_active` and `eq_data` in place, the only route for the anchor: in the Newton the library pins, a CONNECT's second
  anchor comes from the two bodies' reference pose. Its three constraint rows are counted in `njmax`. Three guards:
  - a test of the layout at the installed Newton, MuJoCo-Warp and Isaac Lab, failing if it changes: `eq_active`
    (worlds × equalities), `eq_data` (a CONNECT's two anchors, each in its body's frame), the grip's row, a CONNECT
    between bodies (a site-based one ignores `eq_data`) and the buffer the grip's force is read from;
  - a test that the captured step with the grip matches the same step run eagerly, and that the flag written in place
    matches Newton's own route (`equality_constraint_enabled`, then `notify_model_changed`) in an eager run;
  - the buffers set after the last model-change notice before the capture (the captured steps refuse a later one) and
    again after any notice in the eager path: a notice rewrites both buffers from Newton's arrays, and recomputing
    MuJoCo's constants resets the second anchor to the reference pose.

  A run is evaluated with the grip exactly when it trained with it: `ndm-eval`, and `ndm-train --resume`, stop with an
  error when their `--grip` differs from the run's. No network sees whether the grip holds, on purpose: the policy, the
  critic and the world model have the same inputs with and without it (the replay keeps no flag for it), so that joined
  hands and hands that only touch look the same to them.

  A capped spring force between the hands (`register_state_force_callback`) would change the physics of the hold and
  add a stiffness to tune.
- **Reference pass** (`tools/join_hands.py`), after `tools/convert_interhuman.py`, which retargets each person on
  their own: it brings the held hands within 1 cm where the reference holds them, moving only the two held arms'
  shoulder, elbow and wrist joints, and marks the hold windows that switch the grip. Each frame is joined from where the
  frame before it was, scaled back where that would bring the hands nearer than the clip has them or than 1 cm,
  whichever is less; a change no longer needed, and the change at a window's edge beyond it, fade out over 0.2 s. A
  window is a run of frames with the held pair within 5 cm, joined across partings of at most 0.7 s (2255's and 1995's,
  0.66 s at most, are bridged; 2203's and 2257's longest, 1.0-1.1 s, are not); windows under 0.5 s are dropped. The pass
  also cuts a clip to a stretch (2544's). Its clips go to `data/interhuman_hold/`, with the windows in each clip's
  record.
- **One state for the pair** (`--shared_state`, with `--paired`, in `ndm-train`; `ndm-eval` takes it from the
  checkpoint), behind a flag whose default, off, keeps today's path bit for bit, as
  [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15) put two hands in one state: the pair's two G1s as one
  instance of the world model and of the policy, for SuperTrack and SuperMimic, with an MLP world model or one with a
  Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)).
  Every batch keeps one robot per row, in pair order (rows j and j + n/2 are an env's two robots,
  `ndm_gym/pair_order.py`); the networks join each pair's two rows into one input and split their output back into
  rows. Reward, termination, the losses, the replay's columns, the normalizers, the critic and the per-row kernels stay
  per robot, so the fused kernels `--st_wm_fused`, `--critic_fused` and `--fused_adam` run with the flag (a GPU test
  runs them).
  - **The world model** (`pair=True` of the three MLP world models): each robot's features gain the partner's root in
    the robot's heading frame (its position, 3, and its rotation in 6D, 6: 9 terms), and the network reads both robots'
    features and gives both robots' outputs.
  - **The Transformer** (`RigidFormerNet(pair=True)`): each row's tokens are embedded as today, with a side embedding,
    and the pair's two token sets form one set, of 32 tokens with the `-rf` configurations, so their fused training
    kernel runs. The rotary positions are in side 1's heading frame, with each robot's registers at its own ground
    projection. One bias class covers two tokens of different robots. FiLM takes both robots' contexts and partner
    roots. Each robot is read out on its own, after the set is split back into rows.
  - **The policy** (`PairTrackingPolicy`): one encoder reads both robots' goals and gives one latent, put in both
    rows; one decoder reads that latent and both robots' observation histories and gives both robots' setpoints.
  - **The partner terms** (`PairMDP`): 18 in each robot's observation and in its critic's input, 9 of the partner's
    actual root in the robot's heading frame and 9 of the reference's partner root in the heading frame of the
    robot's own reference root at the same frame; the observation is 18 wider, with no noise on them. A pair moved or
    turned as a whole keeps the same terms.
  - **The replay and the mirror:** the replay draws whole pairs (`ReplayBuffer(pairs=True)`: rows j and j + B/2 are
    partners), `--wm_mirror` mirrors whole pairs (its count rounded down to an even number), and batch sizes count
    robots, as today.
  - **Refused with a clear error, never a fallback:** `--shared_state` without `--paired`; `--rf_fused_inputs`,
    `--rf_anchors` above 1 and `--rf_rope_center`; `--rf_fused_train` with a pair of other than 16 or 32 tokens; the G1
    world models' inference copy and the whole-network inference kernel; `--pi_rollout_clip`, `--imag_fail_starts`
    and `--wm_fail_windows` and `--wm_sample prioritized`, which pick rows on their own; `--wm_smooth_w`, which calls
    the world model's network outside the pair's step; `--eprobe_share`, which builds its own policy; `--layout` other
    than `1GPU`; an odd `--pi_batch` or `--wm_batch`; every other trainer that takes `ndm-train`'s options
    (`ndm_gym.train_hoi`, `train_hand` and the rest); `tools/wm_diagnose.py`, `tools/grad_stats.py` and, in
    `ndm_gym/wmbench/`, `fit.py`, `replay_engine.py` and `speed_pair.py`, which would feed the pair's world model rows
    that are not pairs; a resumed run whose `--shared_state` differs from its checkpoint's; and, in `ndm-eval`, a
    checkpoint with the flag evaluated without `--paired` or with `--group`.
  - With the flag off, the SuperTrack golden tests and the SuperMimic equivalence tests pass unchanged.
  - Its tests, `tests/test_shared_state.py`: CPU tests of the pair order, the partner terms, the world models, the
    Transformer's pair inputs, the policy, the replay, the mirror, the algorithms' updates, the refusals and the
    checkpoints; and, marked slow, a run of each configuration's trainer and its evaluation (the `-rf` runs among
    them), and the two-robot scene's rows. `tests/test_rf_train.py` (GPU) compares the fused kernels with the plain
    path for a pair.
- `tools/pair_hand_gap.py` and `tools/join_hands.py` with their CPU tests (`tests/test_pair_hand_gap.py`,
  `tests/test_join_hands.py`), the measures in the evaluation (`ndm_gym/pair_measures.py`, `tests/test_pair_measures.py`),
  a CPU test for each new component; a task page in `docs/`, `configs.py` entries and renders from
  `tools/render.py`.

## Measures

Per evaluation, from the clip's first frame, both robots at once:

- **Pair success**, as in Two G1s.
- **Hold share:** the share of the reference's hold frames in which the held hands are within 5 cm, over the whole
  clip: a hold frame after either robot is down counts as not held, so that a pair that falls before a turn scores
  nothing in it. The held pair is the pair of hands the reference holds most (ties: the lower median gap), and its hold
  frames are those with that pair within 5 cm. The gaps are `tools/pair_hand_gap.py`'s, on the G1's visual meshes at
  500 points per mesh. Also the same share in the turns: 1995's twirl (4.1-6.3 s) and 2255 from its first turn
  (3.46 s) on.
- **Tracking:** global and root-relative MPJPE as Two G1s' evaluation computes them: each robot's over its own steps
  until it ends or fails, the pair's the mean of the two.
- **Pair offset error:** the median distance between p2's horizontal position relative to p1 and the reference's, over
  the steps before either robot is down.
- **Grip:** over the hold share's frames, the share gripped (a frame after either robot is down counts as not gripped);
  the releases past the cap; and the force while gripped (median and 99th percentile).
- **Motion** (`motion.py`), of one recorded evaluation of a run's checkpoint at the stop: the joints' jerk, the share of
  their velocity power above 5 Hz, the steps at a joint's limit and the feet's slip, beside the reference's same frames.
  They are the numbers of the [H1 benchmark's check](../h1_lafan1_tracking/motion.py), whose docstring defines them, with
  its bounds: a jerk of at most 1.5 times the reference's, a share of at most 2 times, no more steps at a limit. A
  pair's two robots count together, each over its steps until it ends or fails; the tables refuse a run with a robot down
  within 2 s, too soon for these numbers.
- **Time:** the grip's and the shared state's time per iteration beside today's two-G1 path, with the GPU type and the
  settings. A run's time per iteration is the median over its log's 50-iteration intervals after the first 1,000
  iterations. The versions are compared on 1995 and 2255, where all four run: six runs each, every run alone on its GPU,
  all on one GPU type.

`ndm-eval --paired` gives these measures in every evaluation in the two-robot scene. Each pair's result gains `mpjpe_l`,
`held_hands` (the held pair), `hold_frames`, `held_frames`, `hold_share` and `offset_err`; with `--grip`, `gripped_frames`,
`grip_share`, `grip_releases`, `grip_force_median` and `grip_force_p99`. `hold_frames` counts the reference's hold frames
among the counted ones (frame 0, the reset pose, is not counted) and `held_frames` those the robots hold within 5 cm.
`--turn FROM [TO]`, in seconds, adds `turn_frames`, `held_turn_frames` and `hold_share_turn`: the same two counts and
their share, inside the span from FROM to TO (to the clip's end without TO). `turn_frames` is the hold frames in the span,
not the span's length (1995's twirl: 108 hold frames in its 110). Use `--turn 4.1 6.3` for 1995's twirl and `--turn 3.46`
for 2255; `--turn` needs a library of one two-person clip. With `--ckpt`, `--out_json` is the list of each evaluation's
result, one per `--repeats` and `--push_mag`. In the watcher and the all-checkpoint mode, each checkpoint's
`ckpt_<iteration>_eval.json` holds the means of the shares, the offset error and the grip's measures over the `--repeats`
evaluations (`eval.csv`'s columns are unchanged). A step counts for a pair while both its robots were up at the step's
start. "Within 5 cm" is a gap under 5 cm. The held pair is checked against the clip's hold record, and a clip whose record
names another pair stops the evaluation with an error. The gaps are computed in `ndm_gym/pair_measures.py` from the wrist
yaw links' poses, at 500 points per mesh, and `tests/test_pair_measures.py` pins them to `tools/pair_hand_gap.py`'s.

## Rules

Fixed before the runs, the same for both algorithms.

- **Conditions:** the task's configuration has the grip and the shared state. Beside it, today's two-G1 path (neither)
  runs on every clip, and each one alone on 1995 and 2255, all at the configuration the round below selects.
  Every condition, today's path included, tracks the joined clips (`data/interhuman_hold/`).
- **Configurations:** for each algorithm, one of five candidates from the Two G1s configurations (`two-g1-supertrack`,
  `two-g1-supermimic`) with the grip and the shared state: the configuration itself and four single changes of the
  algorithm's options.
  - SuperTrack: failure weight 10 instead of 5, balance weight 2 instead of 4, learning rate 2e-4 instead of 4e-4,
    imagination-start perturbation 0.3 instead of 0.
  - SuperMimic: reward kernel scale 0.5 instead of 0.7, action noise 0.2 instead of 0.3, learning rate 2e-4 instead of
    4e-4, imagination-start perturbation 0 instead of 0.3.

  Each runs on 1995 and 2255 with training seed 5, stopped by the rule below on that seed. The rule: among the
  candidates whose evaluations all succeed, the highest hold share averaged over the two clips; within one point of it,
  the lower global MPJPE. A candidate's evaluations are the six at its two stop checkpoints (three per clip, as in
  "Evaluation"), and one succeeds when neither robot fails. If no candidate's six all succeed, the pick is among those
  with the most that do, in the same order.
- **Seeds:** training seeds 6-8, which no choice has seen: the round uses seed 5, and a trial before these rules, at
  a fixed budget, used seeds 0-2 and informed them (the bridging of the hold windows, for one). Used too, for no
  choice: seed 3 by the task page's preview, and seeds 4, 9, 10 and 16-24 by test runs of the tools and of the repairs
  below. Per clip and condition: the mean and sample SD over the seeds (each seed the mean of its three evaluations),
  and every seed; the GPU type stated. A broken run enters the means as three failures holding nothing, and every
  number with one in it is marked. A mean is given only when all nine evaluations have the value: a broken run has no
  MPJPE, and a grip that never closes has no force. Every seed's values are given either way. Over the seven clips: each
  seed's mean over them, then the mean and sample SD over the seeds.
- **Training:** a cap of 15,000 iterations (the configurations' own is 9,396), a checkpoint kept every 1,000.
- **Stop rule:** each kept checkpoint is evaluated three times from the clip's first frame, as the simulation is not
  bit-reproducible. Let H(i) and E(i) be the hold share and the global MPJPE averaged over the seeds and over the
  evaluations at i, i - 1,000 and i - 2,000. The runs of one algorithm, condition and clip stop at the first i from
  6,000 on where H(i) < H(i - 3,000) + 3 points and E(i) > 0.97 E(i - 3,000): the hold share rose by less than 3 points
  and the error fell by less than 3% over 3,000 iterations. Otherwise they run to the cap. The checkpoint at the stop,
  not the best one, is each run's result. Each run trains to the cap, and the rule is applied to its kept checkpoints
  afterwards: it picks the checkpoint at which stopping would have ended the run. A window with a non-finite value stops
  nothing. H and E are averaged over the seeds whose training reached the cap. If the rule has not stopped the runs by
  the cap, the checkpoint at the cap is still their result, and it is marked as not final wherever it is shown.
- **Evaluation:** each run's stop checkpoint, evaluated three more times from the clip's first frame (not the stop
  rule's evaluations), without exploration noise; the measures above.
- **Comparisons:** one number is called higher or lower than another only where every seed of the one is beyond every
  seed of the other; otherwise the two are level. The rule is of 24 December 2026, before the runs (`summarize.py`
  picks the settings table's configurations by it); it was added to this list on 30 December.
- **Runs that break:** a run whose training stops with an error before the cap counts as failing and is not run again:
  three failed evaluations on its clip, holding nothing. An evaluation whose global MPJPE is not finite fails too. A run
  stopped by the cluster (a preemption, a node fault) starts over and is not counted; a CUDA error counts as a node
  fault once, and a second one, on another node, as the run breaking. If every run of an algorithm breaks with the same
  error, the fault is in the code: it is fixed, and all the runs are made again on the fixed code. An error in an
  evaluation, not the training, is fixed and the evaluations are made again.
- **A departure from that rule,** 25 December 2026, with 44 of the 108 runs complete: on 1922, the shortest clip (131
  frames), every training of the task's configuration so far broke: SuperTrack's and SuperMimic's with seeds 6 and 7,
  and SuperTrack's with seed 6 a second time on another node, which the rule counts as failing. No other run broke. But
  two faults of the code were found, so both are repaired, and all 108 runs are made on the repaired code, these 44
  again.
  - The policy update draws twice the starts it needs from the replay and keeps those with 32 more frames in their clip;
    nothing checked that there were enough. On 1922 little more than half have them, and four of these five trainings
    broke when a draw came up short and a start read past the reference's end. The valid starts are now taken again.
  - The physics of one env among 2,048 can diverge, and its state, no longer finite, stopped the training: caught in a
    repeat of SuperMimic's training on 1922, with the shared state and without the grip. A training step now ends the
    episode of such an env (a value that is not finite, or beyond 1,000 m, m/s, rad or rad/s, the bound of the object
    and muscle trainers), and `train.json` counts these episodes.

  SuperMimic's training with seed 6 broke between iterations 350 and 400, most likely for the second: in repeats a draw
  held at least 1.29 times the valid starts it needs at those iterations, and none came up short before iteration 3,400.
  The round's 20 runs, on 1995 and 2255, were made before the repairs and are not made again: they reached the cap,
  their networks and statistics finite.
- **Added after the runs,** 29 December 2026: the motion check ("Measures"), once the repository's guide asked for the
  motion beside the error ([CONTRIBUTING.md](../../CONTRIBUTING.md#common-problems)), and with it the check of the
  references' own motion in the [data audit](#data-audit). The motion check's measures, its bounds and its recording,
  one per run at the stop, were fixed before any of its numbers was seen. Neither changes a result: nothing was trained
  or picked again.
- **Runs:** 20 for the round (five candidates, two algorithms, two clips) and 108 for the results: 84 for the task's
  configuration and today's path on the seven clips, and 24 for each component alone on two clips.

## Data audit

- Per-person retargeting can leave held hands apart: 2603 is described as hand in hand, but no pair of its hands is
  within 5 cm for more than 0.5 s of its 4.7 s, so it is not among the clips.
- The hand on the partner's shoulder floats 8-25 cm off it in 2257, 6735, 2255 and 1995. Only the held pair is measured
  and gripped.
- Outside the cut, 2544 lets go often, and one partner goes down to the floor at the end. Despite the clip's
  description, the root heights show no lift.
- The references shake, joints reach their limits and the feet do not stand still. By dance, 18.7 to 62.7 % of the
  joints' velocity power is above 5 Hz, and 0.60 to 8.53 % of the (step, joint) pairs are within 1 % of the joint's range
  from a limit. In 11 of the 14 robots' clips a joint turns by 0.5 rad from one frame to the next (25 rad/s), the
  retargeting's bound, and in 5 of the 11 the reference pass then moves a joint of the held arm faster, at most at
  46 rad/s. Each robot's height is set once per clip, by the median over the frames of its lowest foot point: that point
  is between 43 mm below the floor and 75 mm above it, and in 32 to 51 % of a robot's frames neither foot reaches the
  floor. A foot on the floor slides 1.76 to 8.20 mm per step, by dance.
- InterHuman has little hand holding: 74 s in the seven whole clips, 54 s with 2544 cut.

```bash
# <config>: two-g1-supertrack or two-g1-supermimic; for run.sh two-g1-hold-supertrack or two-g1-hold-supermimic
python tools/pair_hand_gap.py data/interhuman/interhuman_2255.npz      # the reference's hand gaps, frame by frame
python tools/join_hands.py data/interhuman/interhuman_2255.npz --out data/interhuman_hold/interhuman_2255.npz   # the pass
python tools/join_hands.py data/interhuman/interhuman_2544.npz --frames 550 1310 \
  --out data/interhuman_hold/interhuman_2544_11to26.npz                 # the pass on 2544's stretch
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --motion_dir data/interhuman_hold/interhuman_2255.npz \
  --record logs/<run>/eval.npz                                          # a recorded evaluation of both robots (a run with the grip: add --grip)
python tools/pair_hand_gap.py logs/<run>/eval.npz --csv logs/<run>/hand_gaps.csv   # its gaps beside its reference's
python -m pytest tests/test_pair_hand_gap.py tests/test_join_hands.py   # the tools' CPU tests
ndm-train --config <config> --motion_dir data/interhuman_hold/interhuman_2255.npz --grip \
  --log_dir logs/<run>                                                  # training with the grip
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip \
  --motion_dir data/interhuman_hold/interhuman_2255.npz                 # its evaluation, with the grip
python -m pytest tests/test_grip.py   # the grip's tests: CPU, and with a GPU and Isaac Lab the scene's (marked slow)
ndm-train --config <config> --motion_dir data/interhuman_hold/interhuman_2255.npz --grip --shared_state \
  --log_dir logs/<run>                                                  # training with the grip and the shared state
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip \
  --motion_dir data/interhuman_hold/interhuman_2255.npz                 # its evaluation: the flag is the run's
python -m pytest tests/test_shared_state.py   # the shared state's tests: CPU, and with a GPU and Isaac Lab the runs' (slow)
ndm-eval --run_dir logs/<run> --ckpt <ckpt> --motions interhuman --paired --grip --turn 3.46 --repeats 3 \
  --motion_dir data/interhuman_hold/interhuman_2255.npz --out_json logs/<run>/eval.json   # the measures: one result per evaluation, three
python -m pytest tests/test_pair_measures.py   # the measures' CPU tests
bash benchmarks/g1_partner_dance/run.sh <config> data/interhuman_hold/interhuman_2255.npz 5 \
  logs/round/<run>                                                      # one run: its training, then its checkpoints' evaluations
python benchmarks/g1_partner_dance/stop_rule.py logs/round/<run>         # the stop rule over a group, the stop's evaluations, the records
python benchmarks/g1_partner_dance/summarize.py round                   # the round's table and picks, from a100_runs/round
python benchmarks/g1_partner_dance/summarize.py results --commands      # the results' 108 runs, one run.sh command each
python benchmarks/g1_partner_dance/motion.py logs/results/<run>          # the motion check: the stop's recorded evaluation, motion.json
python benchmarks/g1_partner_dance/summarize.py results                 # the results' tables, from a100_runs/results
python -m pytest tests/test_partner_dance_round.py tests/test_partner_dance_motion.py tests/test_partner_dance_results.py   # their CPU tests
```
