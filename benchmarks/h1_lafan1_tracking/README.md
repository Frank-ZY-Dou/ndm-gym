# Humanoid motion tracking: a Unitree H1 on LAFAN1

A Unitree H1 tracks LAFAN1 clips retargeted to it with SuperTrack and SuperMimic, on MuJoCo-Warp
([the task](../../docs/tasks/humanoid.md), [results](results.md)). It adds a humanoid other than the G1 to the library:
the H1 is taller and heavier (51.6 kg in its description against the G1's 33.3 kg), has one ankle joint per leg (pitch, no
roll) and no wrists.

- **Motions:** the H1 retargets of LAFAN1 (Ubisoft La Forge) in the dataset the library already reads for the G1,
  [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (`h1/`, 40
  clips at 30 fps, at the revision `tools/download_data.sh` pins; CC BY-NC-ND 4.0), downloaded by `tools/download_h1.sh`,
  checked against hashes and not redistributed here. The retargets are kinematic (the dataset's README: no dynamics, no
  actuator limits).
- **Robot:** the dataset's H1 description, Unitree's ([unitree_ros](https://github.com/unitreerobotics/unitree_ros),
  `robots/h1_description`, BSD-3-Clause), converted to MJCF as the G1's is; its motors as joint position servos within
  the description's torque limits, with the gains of Unitree's H1 training configuration
  ([unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), BSD-3-Clause) and the joints' armature and
  damping of Unitree's MuJoCo model of the H1 ([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco),
  BSD-3-Clause).
- **Training options:** the Go2 task's selected options as the starting point; the termination, the 10 s episodes,
  the episode starts, the wider bound on the position targets' offsets and the targets not clamped to the joints'
  ranges follow the library's G1 training (`ndm_gym/train.py`, whose policy is unbounded). The imagined window is 48
  steps for both algorithms (the library G1's on LAFAN1 is 32; below, "The imagined window").

| file | |
|---|---|
| `run.sh` | train and evaluate one task and seed: the last checkpoint (64 rollouts per clip, with pushes), its motion check, every kept checkpoint, and for `train` the held-out clips |
| `motion.py` | the motion check of a run's saved rollouts beside the reference's same frames |
| `summarize.py` | the tables of `results.md` from the runs |
| `results.md` | setup, results, findings |

## Rules

Fixed before the runs they govern.

- **Clips:** one policy on 34 clips: LAFAN1's 40 without the six whose names start with `fallAndGetUp`. The rule is by
  name. It was fixed with the first configurations of both algorithms, with which neither completed a rollout of these
  six (seed 0, all 40 clips; results, "Earlier runs"), and it is kept: the tuning and the main result are on the 34
  clips. The selected configurations are also run on all 40 clips, on the same three seeds, and reported beside the
  main result.
- **Clips not seen in training:** LAFAN1's own split (`benchmarks/g1_lafan1_tracking/splits`): training on the clips of
  subjects 1 to 4 (28 of the 34), subject 5's (6) held out.
- **Algorithms:** SuperTrack and SuperMimic through one trainer. An algorithm's own options are the ones the trainer
  refuses for the other: SuperTrack's `--st_task_weights`, `--st_fail_w`, `--st_imag_noise` and `--st_reg`
  (`ndm_gym/train_quadruped.py`) and `--st_terms`, `--st_balance_w` and `--accel_mean_velocity`
  (`ndm_gym/train_humanoid.py`; these three at their defaults in every run but the diagnostic with the library G1's
  loss terms); SuperMimic's `--gamma`, `--lam`, `--bptt_decay`, `--critic_epochs` and `--critic_minibatches`. Every
  other option is shared and has one value for both, in every run: the clips, the budget,
  the episodes, the action bound and the accepted position targets; the imagined window and the rollout's length,
  `--horizon 48` (below, "The imagined window"); the policy batch, the learning rate and
  the optimizer; the exploration noise (`--action_noise`); the start sampling's discount (`--start_gamma 0.99`, its own
  option, apart from SuperMimic's `--gamma`); and the weights of the reward's action-rate and soft joint-limit terms in
  the policy's objective (`--action_rate_w`, `--joint_limit_w`, multiples of the task's weights). A test asserts it for
  the named configurations.
  - **What differs:** the objective and the world model's output, which are the algorithms'. SuperTrack minimizes the
    tracked quantities' errors over the imagined window, each at the reward's weight over its kernel's width
    (`--st_task_weights`), with a penalty on imagined failures (`--st_fail_w`), a regularizer on the actions
    (`--st_reg`) and noise on the imagined actions (`--st_imag_noise`); its world model predicts accelerations.
    SuperMimic maximizes the task's reward over the imagined window with a critic beyond it; its world model predicts
    the state's increment. Both objectives carry the reward's action-rate and soft joint-limit terms at the same
    multiple of the task's weights.
- **Starting configurations,** prepared the same way: the shared options with `--pi_batch 4096`, `--lr 4e-4`, Adam
  (the trainer's default optimizer options), `--action_noise 0.2` (the mean of the Go2's two values, SuperTrack's 0.1
  and SuperMimic's 0.3) and `--action_rate_w 1 --joint_limit_w 1` (the reward's weights as they are); and the Go2's
  values of each algorithm's own options (SuperTrack: `--st_task_weights --st_fail_w 2 --st_imag_noise 0.2 --st_reg
  0.01`; SuperMimic: `--gamma 0.95 --bptt_decay 0.95 --lam 0.95`). Each is run on seeds 0, 1, 2.
- **Tuning,** on seed 0 at the budget (34 clips, 16,000 iterations, the last checkpoint with 64 rollouts per clip), in
  two stages; every run is one change of its stage's reference configuration.
  - **Shared options,** decided for both algorithms together. Ten changes of the starting configurations, each run
    with both algorithms: `--action_noise 0.1` and `0.4`, `--lr 2e-4` and `8e-4`, `--pi_batch 2048`, HOI's optimizer
    options (Muon; `ndm_gym/configs.py`, `HOI_OPT`), `--action_rate_w 0.25` and `4`, `--joint_limit_w 0.25` and `4`. A
    change is adopted, for both, if the mean of the two algorithms' return gains over their references is at least
    max(0.02, 2 d_return), neither algorithm's return is below its reference by more than d_return, and neither's
    success is below its reference by more than max(0.02, 2 d_success).
  - **Own options,** per algorithm, at the selected shared options. Six changes each, a value below and a value above
    for three options: SuperTrack's `--st_fail_w 1` and `4`, `--st_imag_noise 0.1` and `0.4`, `--st_reg 0.0025` and
    `0.04`; SuperMimic's `--gamma 0.9` and `0.99`, `--bptt_decay 0.9` and `1.0`, `--lam 0.9` and `1.0`. A change is
    adopted if its return is above the reference by at least max(0.02, 2 d_return) and its success is not below the
    reference by more than max(0.02, 2 d_success).
  - **Reference and noise:** a stage's reference configuration is run three times on seed 0 with each algorithm. A
    change's reference is the mean of its algorithm's three; d_return and d_success are the larger of the two
    algorithms' ranges (the highest minus the lowest of the three).
  - **Two passing values of one option:** the one with the higher return (shared options: the higher mean of the two
    algorithms' returns).
  - **Several adopted changes in a stage:** one run of all of them together (shared options: with both algorithms),
    kept if its return is at least the best single change's (shared options: the mean of the two algorithms'
    returns); otherwise the best single change. With none, the reference configuration stays.
  - The decisions are computed from the runs' `metrics.json`; every run of both stages is reported (results,
    "Tuning"), with its motion check.
- **The imagined window:** 48 steps for both algorithms, in every run. The round before this one had the library G1's
  32, and its runs with 48 are the basis of the change (results, "Earlier runs"; SuperTrack / SuperMimic). On all 40
  clips (seed 6) the return was 0.912 / 0.904 with 48 against 0.825 / 0.902 with 32, and the six `fallAndGetUp` clips'
  rollouts completed in 99.5 % / 83 % against 31 % / 99 %. On the 34 clips (seed 0) the return was 0.933 / 0.929
  against 0.911 / 0.921: gains of +0.022 / +0.008, a mean of +0.015, below the 0.02 that the tuning asks of a shared
  option. The change was decided on those runs, for both algorithms, and not by the tuning's rule; so every run of this
  round is new and the results are on seeds no run had used. Not tuned further: both selected configurations are also
  run with `--horizon 32` on seed 0 and reported beside their run with 48; no choice follows from these runs or from
  the diagnostics with 32 steps below, and no other window was run in this round. `--horizon` is the imagined window
  only: runs with 32 and with 48 collect the same number of simulation steps.
- **Diagnostics,** reported only (results, "Diagnostics"): no selected option follows from them, and the results page
  cites them beside its results, not as results (at its top, in "Tuning" and in "Findings").
  Each is one change of a selected configuration: on all 40 clips the imagined window at 32 steps (seeds 9, 10,
  11, beside the results' runs with 48) and twice the budget (`--iterations 32000`, seed 9), each with both
  algorithms; and SuperTrack with the library G1's loss terms (`--st_terms g1 --st_balance_w 2` in place of
  `--st_task_weights`) on the 34 clips (seed 0) and on all 40 (seed 9). They share their seeds with the tuning or the
  results and are single runs but for the window's three seeds. The same diagnostics of the round before (seed 6) are
  under "Earlier runs". Fixed after this round's results and before its own runs: the imagined window at 32 steps on
  the 34 clips, with both algorithms on seeds 9, 10 and 11, beside the results' runs with 48, so that both windows are
  reported on the same seeds.
- **Budget:** 16,000 iterations for both algorithms, the learning rate decaying over them; the last checkpoint is
  evaluated. Plateau check, reported for every run: the return of the 4-rollout evaluation of the checkpoints at 14,000
  and 16,000 iterations; a change below 0.01 is a plateau, and a run that fails the check is reported as still changing.
  No run is extended, repeated or left out.
- **Seeds:** the selected configurations on three training seeds that no earlier run used (9, 10, 11; seeds 0 to 2 are
  the tuning's, and seeds 3 to 5 and 6 to 8 carried the results of the rounds before this one: results, "Earlier
  runs"), on the 34 clips, on subjects 1 to 4's and on all 40; mean and sample SD, every seed listed.
- **Evaluation:** `ndm_gym.evaluate_humanoid` on the last checkpoint: 64 rollouts per clip of the whole clip from
  perturbed starts, without exploration noise and without resets; a rollout succeeds if it never terminates (the
  library G1's termination: the pelvis 0.25 m off the reference's height, or tilted by 0.8). Reported: the success rate,
  the normalized return (nothing counted after a termination), the clips with a failed rollout, MPJPE in the world and
  about the pelvis, the pelvis' and the joints' errors, and the success under pelvis pushes of 1 and 2 m/s every 2 s.
  Beside them, the reference's joint positions as the targets, open loop.
- **Motion check,** the same for both algorithms (`motion.py`): one rollout per clip from the unperturbed start beside
  the reference's same frames: the joints' jerk, the share of their velocity's power above 5 Hz, the steps at a joint
  limit and the feet's slip on the floor. The bounds are the animal task's
  (`benchmarks/mimic_mjx_animal_tracking/motion.py`): a jerk of at most 1.5 times the reference's, a share above 5 Hz of
  at most 2 times, and no more steps at a limit than the reference; the slip has no bound. Reported for every run
  and, per run, the clips beyond each bound.
- **Rendered clips:** of the walking, running and dancing clips, per kind the first by name that is within the three
  bounds in both algorithms' runs of seed 9; a kind without such a clip is shown by its first clip by name and marked
  as outside the bounds.
- **Training time:** the wall time of 16,000 iterations on the 34 clips (seeds 9-11), each run a job with one H200 of
  its own; and the return of every kept checkpoint (every 500 iterations); not a time to a target.
- **Length:** a run is expected to take minutes; a configuration that needs more than an hour is treated as a defect.
