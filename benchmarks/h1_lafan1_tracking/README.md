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
- **Training options:** the Go2 task's selected options as the starting point; the imagined window, the termination,
  the 10 s episodes, the episode starts, the wider bound on the position targets' offsets and the targets not clamped to
  the joints' ranges follow the library's G1 training (`ndm_gym/train.py`, whose policy is unbounded).

| file | |
|---|---|
| `run.sh` | train and evaluate one task and seed: the last checkpoint (64 rollouts per clip, with pushes), its motion check, every kept checkpoint, and for `train` the held-out clips |
| `motion.py` | the motion check of a run's saved rollouts beside the reference's same frames |
| `summarize.py` | the tables of `results.md` from the runs |
| `results.md` | setup, results, findings |

## Rules

Fixed before the runs they govern.

- **Clips:** one policy on 34 clips: LAFAN1's 40 without the six whose names start with `fallAndGetUp`. The rule is by
  name: with the first configurations of both algorithms (seed 0, all 40 clips) neither completes any rollout of these
  six (results, "Earlier runs"); the 40-clip numbers of one seed are reported beside the main result.
- **Clips not seen in training:** LAFAN1's own split (`benchmarks/g1_lafan1_tracking/splits`): training on the clips of
  subjects 1 to 4 (28 of the 34), subject 5's (6) held out.
- **Algorithms:** SuperTrack and SuperMimic, each with the library's selected values of its own options on the Go2
  task. Every option the two share has one value for both: the episodes, the action bound and the accepted position
  targets; the imagined window and the rollout's length, `--horizon 32` (the library G1's on LAFAN1 for both
  algorithms; not tuned); the policy batch, the learning rate and the optimizer; the start sampling's discount
  (`--start_gamma 0.99`, its own option, apart from SuperMimic's `--gamma`); the clips and the budget.
- **Starting configurations,** prepared the same way: the shared options with `--pi_batch 4096`, `--lr 4e-4` and Adam
  (the trainer's default optimizer options), and the Go2's values of each algorithm's own options (SuperTrack:
  `--st_fail_w 2 --st_imag_noise 0.2 --action_noise 0.1`; SuperMimic: `--gamma 0.95 --bptt_decay 0.95 --action_noise
  0.3`). Each is run on seeds 0, 1, 2.
- **Tuning:** one round per algorithm of the same size on seed 0, at the budget (34 clips, 16,000 iterations, the last
  checkpoint with 64 rollouts per clip): ten runs, each one change of the starting configuration. Eight are a value
  below and a value above for four options (SuperTrack: `--st_fail_w`, `--st_imag_noise`, `--action_noise`, `--lr`;
  SuperMimic: `--gamma`, `--bptt_decay`, `--action_noise`, `--lr`), two are the same for both: `--pi_batch 2048` and
  HOI's optimizer options (Muon; `ndm_gym/configs.py`, `HOI_OPT`).
  - **Noise:** each starting configuration is run three times on seed 0. A change's reference is the mean of its
    algorithm's three; d_return and d_success are the larger of the two algorithms' ranges (the highest minus the
    lowest of the three).
  - **Adoption,** the same for both: a change is adopted if its return is above the reference by at least
    max(0.02, 2 d_return) and its success is not below the reference by more than max(0.02, 2 d_success). With
    several adopted changes, one run of all of them together, adopted if its return is at least the best single
    change's (otherwise the best single change); with none, the starting configuration.
  - Every run of both rounds is reported (results, "Tuning").
- **Budget:** 16,000 iterations for both algorithms, the learning rate decaying over them; the last checkpoint is
  evaluated. Plateau check, reported for every run: the return of the 4-rollout evaluation of the checkpoints at 14,000
  and 16,000 iterations; a change below 0.01 is a plateau, and a run that fails the check is reported as still changing.
  No run is extended, repeated or left out.
- **Seeds:** the selected configurations on three training seeds the tuning did not use (3, 4, 5); mean and sample SD,
  every seed listed.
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
  at most 2 times, and no more steps at a limit than the reference; the slip has no bound.
- **Training time:** the wall time of 16,000 iterations on the 34 clips (seeds 3-5), each run a job with one H200 of
  its own; and the return of every kept checkpoint (every 500 iterations); not a time to a target.
- **Length:** a run is expected to take minutes; a configuration that needs more than an hour is treated as a defect.
