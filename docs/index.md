# NDM Gym

**Neural Dynamics Modeling Gym**: neural world models for controlling physical agents.

[Project page](https://frank-zy-dou.github.io/projects/NDMGym/) · [Speedups](speed.md) ·
[Leaderboard](leaderboard.md) · [Tasks](tasks.md) · [Quickstart](quickstart.md) ·
[Contribute a task](../CONTRIBUTING.md#add-a-new-task) · [Contributors](#contributors)

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/home.webp" alt="Two G1s dance together, a Wuji Hand 2 turns a cube and ALOHA passes a cube between arms. PMM follows a route in the second row. The final two blocks show planning." width="100%"/></p>
<p align="center"><sub>Policies are trained inside a learned world model and run in the physics simulator.<br>In the second row, the model replaces the simulator. In the last two blocks, planners search on a learned model.</sub></p>

In the first row, [two G1s dance hand in hand](tasks/g1_partner_dance.md), [a Wuji Hand 2 turns a cube](tasks/wuji_reorientation.md)
and [two ALOHA arms pass a cube](tasks/aloha.md). [See the runs behind the clips](teaser.md).

The second row is [PMM's real-time locomotion](tasks/pmm_locomotion.md), steered by held keys with its learned world model
in place of the simulator. Its three tiles follow one 20 s route from the start and sprint, through the cuts and a reversal, to
the final sprint and stop.

<sub>The row renders PMM's networks, trained on LAFAN1-resolved (LAFAN1, © 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0), for
non-commercial illustration only. Like the figure's other third-party clips, it is not covered by this repository's MIT
license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub>

NDM Gym trains controllers of physical agents through neural world models.

Algorithms share one pipeline within each task: LAFAN1 motion tracking, two G1s on a two-person clip or dancing, HDMI's
human-object interaction (Isaac Lab 3 with MuJoCo-Warp, the Unitree G1 with 29 DoF), MuscleVAE's muscle-actuated
character (Newton with MuJoCo-Warp), hand-object tracking with the XHand, the Allegro hand and the Inspire hand, a
racing quadrotor tracking flown trajectories, a Unitree Go2 tracking a dog's motion capture, two Wuji hands playing the
piano, a fixed Wuji Hand 2 turning a cube,
Franka Panda arms tracking robomimic's human demonstrations, ALOHA's two arms tracking the demonstrations of
ACT's scripted policies, MIMIC-MJX's stick insect tracking its recorded kinematics and a Unitree H1 tracking LAFAN1 (all
nine MuJoCo-Warp), and the Adroit hand tracking DAPG's door, pen, hammer and relocate demonstrations (MuJoCo on the
CPU).

The neural dynamics models (NDMs) also serve as simulators, for instance in RoboKit's MPC planner and mbrl-lib's CEM
planner. On the G1 they step 16-17x faster than Steel's fastest passing setting and 40-42x faster than MuJoCo Warp at
4,096 worlds on an A100 ([results](../benchmarks/steel/results.md)). Steel can also be LAFAN1's training simulator
([results](../benchmarks/steel/results.md#training-on-steel)).

We also benchmark the [Robotic World Model (RWM)](tasks/lafan1.md#rwm-beside-supertrack-and-supermimic).
It uses imagined transitions to train a policy without differentiating through the model.
The [timing tool](../ndm_gym/wmbench/speed_rwm.py) is available here. The LAFAN1 training adapter is not yet public.

## Features

- **Algorithms:** SuperTrack, SuperMimic ([official code](https://github.com/HybridRobotics/supermimic)) and BlinkMimic's recipe (`--algo blinkmimic`), with each change
  available separately; XMimic's multi-GPU layouts and learner changes as options (`--layout`,
  [details](algorithms/xmimic.md)).
- **World models:** acceleration (SuperTrack) and increment (SuperMimic) models, each with an MLP backbone or a
  [Transformer-based network structure](rigidformer_backbone.md) (i.e., RigidFormer,
  [Dou et al., 2026](https://arxiv.org/abs/2605.09196)), and BlinkMimic's semi-implicit MLP; world models of MuJoCo
  models in generalized coordinates (`ndm_gym/worldmodels/mjcf.py`).
- **Tasks:** motion tracking on LAFAN1 (G1); two G1s in one scene tracking a two-person clip, or dancing hand in hand;
  HDMI's 13 human-object interaction tasks (G1, contact forces predicted by the world model);
  MuscleVAE's character with 284 Hill-type muscles and
  fatigue; a floating XHand, Allegro hand or Inspire hand tracking human hand-object demonstrations; a racing quadrotor tracking
  flown trajectories of up to 21.7 m/s; the Adroit hand opening a door, turning a pen, hammering a nail and relocating a ball, each from one demonstration; a Unitree Go2 tracking a Labrador's walks, runs, jumps and play; two
  Wuji hands playing Eden's *Ode to Joy* with no fingering given; a fixed Wuji Hand 2 turning a cube to successive targets; one or two Panda arms tracking robomimic's
  human demonstrations of lifting, nut assembly and a two-arm hand-over; ALOHA's two arms tracking demonstrations of ACT's
  simulated cube hand-over and peg insertion; MIMIC-MJX's stick insect tracking its recorded
  kinematics; a Unitree H1 tracking 34 LAFAN1 clips on MuJoCo-Warp; RoboKit's G1 box carrying,
  G1 climbing and Go2 jumping, and PETS' cart-pole and
  pusher, planned on world models.
- **NDMs as simulators:** throughput and open-loop accuracy against physics on HDMI's scenes, with fused Triton inference
  kernels; the G1's step and rollout gradient against differentiable simulators ([results](../benchmarks/ndm_speed/results.md));
  the G1's world models beside Steel and MuJoCo Warp, on one and four GPUs, and Steel as LAFAN1's training simulator
  ([results](../benchmarks/steel/results.md));
  world models inside RoboKit's and mbrl-lib's planners ([RoboKit](../benchmarks/robokit_ndm/results.md),
  [mbrl-lib](../benchmarks/mbrl_lib/results.md)), including [planning times and returns for three models](tasks/mbrl.md#planning-with-a-state-adapter) in mbrl-lib.
- **Evaluation:** tracking errors on every clip, push robustness, held-out clips (`--clips`), side-by-side videos and an
  offline world-model benchmark.
- **Benchmarks:** on LAFAN1, tuning rounds with one budget and rule for both algorithms, and confidence intervals
  ([details](../benchmarks/g1_lafan1_tracking/results.md#how-the-numbers-were-obtained)).

## The pages

- [Speed](speed.md): how much faster the neural dynamics models run than physics simulators in simulation, gradients and
  planning, each number with its hardware and timing scope.
- [Leaderboard](leaderboard.md): each task's fastest and most accurate configuration, and the named configurations ([all study reports](benchmarks.md)).
- [Simulators](simulators.md): physics engines and neural solvers — Isaac Lab, MuJoCo-Warp, Newton (`SolverVBD`), Steel,
  [NeDO](nedo.md) on soft bodies and high-resolution cloth, [libuipc](libuipc.md), and NablaEngine.
- [World models](world_models.md): acceleration and increment models, MLP and [Transformer](rigidformer_backbone.md)
  backbones, geodesic cloth patches, inference copies, and [policy ranking](ranking.md).
- [Algorithms](algorithms.md): SuperTrack, SuperMimic and BlinkMimic's recipe (`--algo blinkmimic`);
  [XMimic](algorithms/xmimic.md)'s techniques as options; [NablaMimic](algorithms/nablamimic.md) and
  [NablaPO](algorithms/nablapo.md) differentiable-physics baselines.
- [Tasks](tasks.md): LAFAN1 tracking, two G1s, [two G1s dancing hand in hand](tasks/g1_partner_dance.md),
  HDMI's 13 human-object interaction tasks, MuscleVAE's character,
  hand-object tracking, [quadrotor trajectory tracking](tasks/quadrotor.md), [quadruped motion
  tracking](tasks/quadruped.md), [Wuji Hand 2 cube reorientation](tasks/wuji_reorientation.md),
  [Wuji Hand piano playing](tasks/wuji_piano.md), [manipulation demonstration
  tracking](tasks/robomimic.md), [bimanual demonstration tracking](tasks/aloha.md), [animal motion
  tracking](tasks/animals.md), [humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md) (a Unitree H1), the Adroit
  [door](tasks/adroit_door.md) and [pen, hammer and relocate](tasks/adroit_suite.md), and [RoboKit's](tasks/robokit.md)
  and [mbrl-lib's](tasks/mbrl.md) planners on a world model.

    [PMM's real-time locomotion](tasks/pmm_locomotion.md) runs from its own code on the CPU. [Multi-body
    contact](multibody_contact.md) tests whether a model trained on six blocks can plan pushes among ten and fourteen.

- [Evaluation](quickstart.md): tracking errors, push robustness, held-out clips, videos and offline world-model fits.
- [Coverage](coverage.md): every method, simulator, dataset and robot model the library covers, with its link.

## Install

**Linux · Python 3.12+** · [Library](installation.md) · Runs on CPU.

```bash
python -m pip install https://github.com/Frank-ZY-Dou/ndm-gym/archive/refs/heads/main.zip
```

```python
import ndm_gym
model = ndm_gym.make_world_model("supertrack")  # or "supermimic"
```

For training with the simulator and motion data, use Linux with an NVIDIA GPU.

```bash
git clone --recursive https://github.com/Frank-ZY-Dou/ndm-gym.git && cd ndm-gym
bash scripts/setup.sh   # everything: Isaac Lab 3, the data
```

See [installation options](installation.md) and the [Quickstart](quickstart.md) for training, evaluation and Python usage.

## Layout

| Path | What |
|---|---|
| `ndm_gym/core/` | rotations, differentiable articulation FK, MLPs, running normalizers, Muon |
| `ndm_gym/robots/` | Unitree G1 29-DoF spec (`g1.py`); MuscleVAE's character and muscles (`musclevae_char.py`, `muscles.py`); dexterous hands on a floating palm (`hands.py`); objects (`objects.py`); a racing quadrotor (`quadrotor.py`); the Unitree Go2 (`go2.py`); robomimic's scenes with the Panda arms as servos (`robomimic_scenes.py`); ACT's ALOHA scenes (`aloha_scenes.py`); MIMIC-MJX's animals (`animals.py`); humanoids on MuJoCo-Warp, the Unitree H1 (`humanoid.py`) |
| `ndm_gym/motion/` | motion library (50 Hz goals) and loaders (`sources/lafan1.py`, `hoi.py`, `musclevae.py`, `interhuman.py`, `spider.py`, `drone_racing.py`, `lifelike.py`, `robomimic.py`, `mimic_mjx.py`, `aloha.py`) |
| `ndm_gym/sim/` | Isaac Lab 3 + MuJoCo-Warp tracking simulator, one or two G1s (`rigid/isaaclab_mjwarp.py`); HDMI's scenes (`rigid/hdmi_sim.py`); MuscleVAE on Newton (`rigid/muscle_sim.py`); a hand and an object on MuJoCo-Warp (`rigid/hand_sim.py`); a quadrotor on MuJoCo-Warp (`rigid/quadrotor_sim.py`); the Go2 and the H1 on MuJoCo-Warp (`rigid/quadruped_sim.py`, `rigid/humanoid_sim.py`); robomimic's and ACT's ALOHA scenes on MuJoCo-Warp (`rigid/robomimic_sim.py`); MIMIC-MJX's animals on MuJoCo-Warp (`rigid/animal_sim.py`); the cube reorientation on MuJoCo-Warp (`wuji_reorientation.py`); Isaac Lab's launcher; RoboKit's simulator on a world model and its recordings (`robokit_ndm.py`, `robokit_rec.py`); mbrl-lib's environments on a world model (`mbrl_envs.py`, `mbrl_ndm.py`) |
| `ndm_gym/tasks/` | `tracking.py` (SuperMimic's setup), `contact.py`; `hdmi.py`, `hdmi_tasks.py` (HDMI's 13 tasks); `muscle_tracking.py`; `hand_tracking.py`; `quadrotor_tracking.py`; `quadruped_tracking.py`; `robomimic_tracking.py`; `animal_tracking.py`; `humanoid_tracking.py`; `wuji_reorientation.py` |
| `ndm_gym/worldmodels/` | `accel.py` (SuperTrack), `increment.py` (SuperMimic), `semi_implicit.py` (BlinkMimic), `rigidformer.py` (backbone), `hoi.py`, `muscle.py`, `hand.py`, `quadrotor.py`, `animal.py`, `wuji_reorientation.py`, `mjcf.py` (MuJoCo models in generalized coordinates); inference copies (`g1_infer.py`) |
| `ndm_gym/kernels/` | fused Triton kernels: Transformer blocks (inference, training), muscle geometry |
| `ndm_gym/policies/` | tracking policy and critic; HOI, muscle, hand, quadrotor, quadruped and manipulation policies; MuscleVAE's released policy (`musclevae_pretrained.py`) |
| `ndm_gym/algos/` | `common.py` (world-model fitting, imagination starts), `supertrack.py`, `supermimic.py`, `blinkmimic.py`, `eprobe.py`, `xmimic.py`, `layouts.py`, `hoi_algos.py`, `muscle_algos.py`, `hand_algos.py`, `quadrotor_algos.py`, `quadruped_algos.py`, `robomimic_algos.py`, `animal_algos.py`, `humanoid_algos.py`, `wuji_reorientation_algos.py`, `wuji_reorientation_learner.py`, `ppo_hoi.py` |
| `ndm_gym/wmbench/` | offline world-model benchmark; HOI and muscle datasets and fits; NDM throughput against physics (`speed_hoi.py`, `speed_muscles.py`, `speed_pair.py`, `speed_quadrotor.py`); RoboKit's and mbrl-lib's recordings, fits, timing and plans (`collect_robokit.py`, `fit_mjcf.py`, `speed_mjcf.py`, `plan_robokit.py`, `collect_mbrl.py`, `plan_mbrl.py`, `speed_mbrl.py`) |
| `ndm_gym/train.py`, `ndm_gym/evaluate.py` | `ndm-train`, `ndm-eval`; for the other tasks `train_hoi.py`, `train_ppo_hoi.py`, `evaluate_hoi.py`; `train_muscles.py`; `train_hand.py`, `evaluate_hand.py`; `train_quadrotor.py`, `evaluate_quadrotor.py`; `train_quadruped.py`, `evaluate_quadruped.py`; `train_robomimic.py`, `evaluate_robomimic.py`; `train_animal.py`, `evaluate_animal.py`; `train_humanoid.py`, `evaluate_humanoid.py`; `train_wuji_reorientation.py`, `evaluate_wuji_reorientation.py` |
| `scripts/`, `tools/` | install and launch scripts; data download and conversion, rendering, plots, ablation tables, diagnostics |
| `benchmarks/` | studies run with the library: results, ablations, speed |
| `docs/` | guides, the API reference and the design documents (`mkdocs.yml`) |
| `tests/` | equivalence tests against the upstream code, component tests |
| `third_party/supermimic` | upstream checkout (submodule) for the equivalence tests |
| `third_party/pmm` | PMM's code and released networks (submodule) for `benchmarks/pmm_locomotion`; left out of `git clone --recursive`, checked out by `benchmarks/pmm_locomotion/download.sh` |

The [Leaderboard](leaderboard.md) has every configuration with its result and says [how the numbers were
made](leaderboard.md#how-the-numbers-were-made). Each task's results and clips are on its [page](tasks.md), [ablations](ablations.md) have
their own page, and trained weights are on [Hugging Face](https://huggingface.co/frankzydou/ndm-gym).

## Contributors

{{ readme "🤝 Contributors" }}

## Citation

```bibtex
@misc{ndmgym2026,
  title        = {NDM Gym: Neural Dynamics Modeling Gym},
  author       = {{NDM Gym Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Frank-ZY-Dou/ndm-gym}}
}
```

MIT license. The LAFAN1 motions, HDMI's and MuscleVAE's files and SPIDER's hand clips are downloaded by the scripts in
`tools/`, InterHuman's clips are converted from the user's own copy, and none of them is redistributed; see the
[README](../README.md#-license-and-acknowledgments).
The papers, data, robot models and code it builds on are cited in the README's
[Papers and repositories](../README.md#-papers-and-repositories).
