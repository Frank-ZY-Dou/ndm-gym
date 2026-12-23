<div align="center">
<h1>NDM Gym</h1>

<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
<img src="https://img.shields.io/badge/Python-3.12-3776ab" alt="Python 3.12">
<a href="https://github.com/isaac-sim/IsaacLab"><img src="https://img.shields.io/badge/Isaac_Lab-3.0-76b900" alt="Isaac Lab 3.0"></a>
<a href="https://github.com/google-deepmind/mujoco_warp"><img src="https://img.shields.io/badge/MuJoCo_Warp-GPU-0b6fae" alt="MuJoCo Warp"></a>
<a href="https://huggingface.co/frankzydou/ndm-gym"><img src="https://img.shields.io/badge/Weights-Hugging_Face-ffd21e" alt="Weights on Hugging Face"></a>
<a href="https://frank-zy-dou.github.io/ndm-gym/"><img src="https://img.shields.io/badge/Docs-online-2f7d32" alt="Documentation"></a>

**Neural Dynamics Modeling Gym** · World models for controlling physical agents

<a href="#-speed">Speedups</a> · <a href="#-leaderboard">Leaderboard</a> · <a href="#gallery">Gallery</a> · <a href="#-results">Results</a> ·
<a href="#key-findings">Key findings</a> · <a href="#-news">News</a><br>
<a href="#-installation">Installation</a> · <a href="#-getting-started">Getting started</a> ·
<a href="https://frank-zy-dou.github.io/ndm-gym/">Docs</a> · <a href="#-contributors">Contributors</a> · <a href="#-citation">Citation</a>
</div>

NDM Gym trains neural dynamics models (NDMs) on transitions from physics simulators. SuperTrack and SuperMimic learn
policies by backpropagating through model rollouts. For planning, an NDM can [simulate many candidate trajectories in
parallel](#-speed) on a GPU.

<details>
<summary><b>Browse tasks</b></summary>

Where both algorithms are available, SuperTrack and SuperMimic share the training pipeline for that task.

- **Unitree G1** (29 DoF; Isaac Lab 3 with MuJoCo-Warp): [LAFAN1 motion tracking](#lafan1-motion-tracking), [two G1s on a two-person clip](#two-g1s-one-two-person-clip), HDMI's
  [human-object interaction](#human-object-interaction-hdmis-tasks).
- **Muscles:** MuscleVAE's [muscle-actuated character](#muscle-actuated-character) (Newton with MuJoCo-Warp).
- **Hands:** [hand-object tracking](#hand-object-tracking) with the XHand, the Allegro hand and the Inspire hand (MuJoCo-Warp).
- **Quadrotor:** a racing quadrotor [tracking flown trajectories](#quadrotor-trajectory-tracking), autonomous and piloted (MuJoCo-Warp).
- **Adroit hand:** [Door](#adroit-door-tracking), [Pen, Hammer and Relocate](#adroit-pen-hammer-and-relocate-tracking) tracking of DAPG demonstrations, with each task's native actuators
  (MuJoCo CPU physics and CUDA learning).
- **Quadruped:** a Unitree Go2 [tracking a Labrador's motion capture](#quadruped-motion-tracking), one clip or all 65 (MuJoCo-Warp).
- **Piano:** two floating Wuji Hand 2 hands [playing Eden's *Ode to Joy*](#wuji-hand-piano-playing) on 88 passive keys, with no fingering given
  (MuJoCo-Warp).
- **Manipulation:** one or two Franka Pandas [tracking robomimic's human demonstrations](#manipulation-demonstration-tracking) of Lift, Square and Transport, the
  objects with them (MuJoCo-Warp).
- **Bimanual manipulation:** ALOHA's two arms tracking demonstrations of ACT's simulated Transfer Cube and Insertion, the
  objects with them (MuJoCo-Warp).
- **Animals:** MIMIC-MJX's stick insect [tracking its recorded kinematics](#animal-motion-tracking) (MuJoCo-Warp); its rat and fruit fly in progress.
- **Unitree H1** (19 DoF): [one policy tracking 34 LAFAN1 clips](#humanoid-motion-tracking-on-mujoco-warp-h1) (MuJoCo-Warp, without Isaac Lab).
- **Deformable interaction:** soft-body and cloth grasping, 4,225–10,201-vertex stiff and two-layer cloth drapes, and
  standalone garment folding and stair climbing (Newton and standalone NeDO; [results](docs/nedo.md)).
- **[Multiphysics IPC](#multiphysics-ipc-libuipc):** elastic rods, rigid-soft cube stacks, a 17-link robot hand grasping a free apple, and cloth
  draping over a rigid bunny (`libuipc`; [results](docs/libuipc.md)).
- **Multi-body contact:** toppling dominoes, a mixed rigid pile and pushing a block among clutter with CEM MPC.
  One token per object lets one model run on more objects than it saw in training (MuJoCo; [results](docs/multibody_contact.md)).
- **CPU real-time control:** PMM's released locomotion controller [steered by a joystick](#pmm-real-time-locomotion), in
  MuJoCo or in its own world model (ONNX Runtime on the CPU).

World models also stand in for the physics inside planners: RoboKit's sampling MPC (G1 box carrying, G1 climbing, Go2
jumping) and mbrl-lib's CEM controller (PETS' cart-pole and pusher) score their candidates on a world model of the task's
MuJoCo model.
</details>

<p align="center"><img src="docs/media/teaser.webp" alt="Seventy-one tiles in twenty-four blocks show six LAFAN1 clips, a Unitree H1 running and dancing, two G1s boxing, a muscle-actuated character walking and running, a row of three windows of one real-time run of PMM's locomotion controller steering its Geno character by held keys with its learned world model in place of a simulator (start and sprint, cuts and reversal, sprint and stop, each with the skinned Geno beside its ragdoll and the held keys), twelve of HDMI's human-object interaction tasks, RoboKit's G1 box carrying, G1 climbing and Go2 jumping, the XHand, the Allegro hand and the Inspire hand lifting an apple, a spray bottle, a can, a mustard bottle and a mug, the XHand holding a tube, two of each hand making tea, the Adroit hand opening a door, turning a pen, hammering a nail and relocating a ball, two Wuji hands playing Ode to Joy (two windows of the episode), a RigidFormer trained on eight dominoes predicting a chain of 32, Panda arms lifting a cube, putting a nut on its peg and handing a hammer over, mbrl-lib's cart-pole and pusher, a racing quadrotor on the race track, the lemniscate and the ellipse and on a pilot's race track, MIMIC-MJX's stick insect walking, NeDO's soft-cube and cloth grasping, Franka T-shirt folding and two-garment stair climb, a Unitree H1 walking, the XHand lifting an apple, the racing quadrotor on a pilot's ellipse and lemniscate, and a pusher moving a block to its goal among other blocks, planned on a RigidFormer" width="100%"/></p>
<p align="center"><i>Policies are trained inside a learned world model and run in the physics simulator (57 tiles).<br>In the other tiles, a controller runs in its learned model (3), planners search on a learned model (6), and learned dynamics run without a policy (5).</i></p>
<p align="center"><sub>Renders of LAFAN1 (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0), MuscleVAE, InterHuman (CC BY-NC-SA 4.0), SPIDER's hand retargets of HRDexDB, OakInk and DexYCB and of GigaHands (CC BY-NC 4.0), HDMI and RoboKit (with an OMOMO clip), and of PMM's networks, trained on LAFAN1-resolved (LAFAN1 re-solved onto the Geno character), for non-commercial illustration only; of SPIDER's retarget of OakInk2 (CC BY-SA 4.0); and of Race Against the Machine's flights (CC BY 4.0), DAPG's door, pen, hammer and relocate demonstrations in Gymnasium-Robotics' scenes and Eden's <i>Ode to Joy</i> on RoboPianist's keyboard (Apache-2.0) with Wuji Technology's hands (MIT), of robomimic's demonstrations (MIT) in robosuite 1.5.0's scenes (MIT), of mbrl-lib's cart-pole and pusher (MIT), of MIMIC-MJX's clips (MIT) with vnl-playground's stick insect (BSD-3-Clause), and of NeDO's Newton and standalone scenes (Apache-2.0; two-layers uses D-LAYERS assets for non-commercial illustration only); not covered by this repository's MIT license (<a href="NOTICE">see NOTICE</a>).</sub></p>

<details>
<summary>The teaser's runs and errors</summary>

| block | runs | tracking error, speed-up |
|---|---|---|
| LAFAN1 tracking | SuperTrack's configuration from the tuning rounds, MLP world model, seed 2, 3 h checkpoint: dance1_subject2, fight1_subject2, jumps1_subject1, fallAndGetUp2_subject2, sprint1_subject2 and fightAndSports1_subject1, 6 s of each clip's window in its section | |
| H1 tracking | seed 9 of `h1-supertrack` on run1_subject2 and of `h1-supermimic` on dance1_subject1, one of each as the two configurations' return and success are level (contributed runs on an H200): the first 6 s of the clip's window in its section (from 59 s and 56 s), the rollout from the unperturbed start, in real time | return 0.929 ± 0.003 and 0.929 ± 0.002, MPJPE about the pelvis 16.0 ± 0.4 and 22.9 ± 0.5 mm, MPJPE in the world 64 ± 3 and 52 ± 2 mm (the configurations, seeds 9-11) |
| Two G1s | SuperTrack, MLP world model, seed 0's best checkpoint (iteration 7,000), on InterHuman clip 1566: 2-8 s of its section's animation | MPJPE 37.6 mm in the world frame and 14.2 mm root-relative in that recorded evaluation |
| Muscles | SuperTrack (MLP world model) on MuscleVAE's walk and run: seed 1, iteration 26,000, from 0.5 s | MPJPE 24.9 mm (walk) and 46.6 mm (run), root frame, over the clips' episodes |
| PMM locomotion (three blocks) | PMM's released locomotion controller (`third_party/pmm` @ ca151a7) on the CPU with no simulator, where G plans, π tracks the plan and the learned world model W predicts the body. One 20 s run of the held-key route `keys_route.json` ([its section](#pmm-real-time-locomotion)) with G's noise seed 0, shown in real time as three windows of 0.2-6.2 s (start and sprint), 6.2-12.2 s (cuts and reversal) and 13.4-19.4 s (sprint and stop) | no fall in the route's 20 s |
| Human-object interaction | twelve of HDMI's thirteen tasks, all except traverse_door. Each task has its own policy, trained in the world model and run in the simulator with evaluation seed 1. Each tile plays its section's 8 s at 1.5 times the speed | |
| RoboKit planning | G1 box carrying, G1 climbing and Go2 jumping, planned on SuperTrack's world model and executed on MuJoCo Warp; the references in blue | planning 3.0x, 1.8x and 2.1x faster than on MuJoCo Warp |
| XHand, Allegro hand, Inspire hand | per hand and object, of the two algorithms' runs in its section's grids (each within the motion check's bounds), the one whose configuration has the lower mean object error: SuperTrack's; SuperMimic's on the Allegro hand's mug (SuperTrack's run there is outside the bounds) and on the Inspire hand's mustard bottle and making tea ([the runs](benchmarks/xhand_tracking/results.md#the-readmes-animations), [the more tasks](benchmarks/xhand_tracking/results.md#more-tasks)); from the unperturbed start, at half speed, pour tube in real time and making tea at 1.25 times, last frames held | object position, the configuration's mean over its training seeds: XHand spray bottle 1.6, can 2.3, mustard bottle 1.6, mug 1.8, pour tube 2.1, making tea 2.6 mm; Allegro apple 2.6, spray bottle 1.5, can 2.6, mustard bottle 1.4, mug 3.3, making tea 21.5 mm (one of three seeds 56.5 mm, the run shown 4.1 mm); Inspire apple 2.5, spray bottle 1.4, mustard bottle 5.6, making tea 5.3 mm (apple, spray bottle and can on A100 40GB GPUs, the others on L40S) |
| Adroit door | SuperTrack's preview in its section: seed 0 of its full-budget study (20,000 iterations in 2,048 worlds on an L40S), the nominal episode from the demonstration's start; at half speed, its last frame held | that study's SuperTrack: return 9.023 ± 0.010, every start open (seeds 0-2) |
| Adroit pen, hammer, relocate | SuperTrack's runs at 20,000 iterations in 2,048 worlds on an L40S: pen seed 0, hammer seed 1, relocate seed 0, each the lowest tracking error of its task's six runs; the nominal episode at half speed (the hammer from 1 s), last frames held | normalized tracking RMSE 0.049, 0.022 and 0.048; 251, 256 and 256 of 256 native final successes |
| Wuji piano | `supertrack --horizon 3 --st-reg 0.01`, training seed 0, 20 rounds on an A100 40GB SXM4: its section's animation from the nominal start, the episode's 1-7 s and 5.5-11.5 s, in real time | that start: Eden F1 0.921, 19 of 19 notes; the configuration: Eden F1 0.903 ± 0.015 on 256 starts (seeds 0-2, A100 40GB) |
| Multi-body contact | `MultiBodyRigidFormer` trained on 8 dominoes, seed 3 (the median 32-frame error at 32 dominoes among seeds 0-4), open loop on 32 dominoes with no further training: the first 32-frame window of the first test episode, from the true state, at half speed, played three times | 32-frame position RMSE on the 24 test episodes at 32 dominoes: 29.268 mm (that seed), 28.728 ± 3.600 mm (seeds 0-4, A100 40GB SXM4; [results](docs/multibody_contact.md#more-objects-than-in-training)) |
| Manipulation | per task the run with the lowest object error among both algorithms' runs whose own unperturbed rollout passes the success test and the motion check, each at its result checkpoint, on an A100 40GB SXM4: `robomimic-supertrack` Lift seed 11, Square seed 10 and Transport seed 12; from the unperturbed start, Lift in real time, Square at 1.5 times the speed, Transport at four times over 12-36 s of its demonstration | object 0.24, 0.75 and 1.90 mm at a success of 100, 100 and 100 % (each run's 256 perturbed starts) |
| mbrl-lib planning | its CEM controller planning on SuperTrack's acceleration model, each plan executed in MuJoCo: the cart-pole (planner seed 10) and the pusher (seed 17), recorded again on a CPU in fp32 with the A100 runs' fits; half speed | returns 175.96 and -65.89 (175.77 and -62.53 in the A100 runs) |
| Racing quadrotor | `quadrotor-supertrack-accurate`, seed 0, 6,000 iterations, trained on an A100 40GB SXM4; from the unperturbed start, in real time: the race track, the lemniscate and the ellipse flown autonomously (its task page's animations) and the piloted race track (its section's grid) | position 1.98, 1.89, 3.06 and 2.75 mm (the configuration's mean of seeds 0-2 on A100 40GB SXM4 GPUs, over 256 perturbed starts) |
| Stick insect tracking | `stick-supertrack`, seed 14, stopped by the benchmark's rule at 3,500 iterations on an A100 40GB SXM4: clip 3 from its first frame, in real time, its last frame held | bodies 0.255 mm on clips 0-9 (that run; the configuration's mean of seeds 13-15 0.256 mm) |
| Deformable interaction | NeDO† on Newton's `grasp_soft` and `grasp_cloth` (passing repeat 0 at 5 × 10, 0.67× speed) and standalone `zhojyu/nedo` `infer.py` (`2026-12-05.pt`, 5 iterations, dt 1/300 s) on `franka` (5.7× speed) and `two-layers` (2.25× speed) on an A100 40GB ([results](docs/nedo.md)) | lowest 4/4 passing ms/frame: NeDO† 3.27 and 5.53 (2 × 5); standalone 2.31× and 0.91× real time |
| H1 walking | seed 9 of `h1-supermimic` on walk2_subject3 (a contributed run on an H200): the first 6 s of the clip's window in its section (from 16 s), the rollout from the unperturbed start, in real time | return 0.929 ± 0.002, MPJPE 22.9 ± 0.5 mm about the pelvis and 52 ± 2 mm in the world (the configuration, seeds 9-11) |
| XHand and apple | SuperMimic's `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, training seed 2, as none of the three runs of SuperTrack's configuration is within the motion check's bounds ([the runs](benchmarks/xhand_tracking/results.md#the-readmes-animations)); from the unperturbed start, at half speed, its last frame held | object position 3.6 mm, the configuration's mean over training seeds 0-2 (SuperTrack's configuration 2.9 mm; A100 40GB) |
| Piloted flights | `quadrotor-supertrack-accurate`, seed 0, on the piloted ellipse and lemniscate (its section's grid), from the unperturbed start, in real time | position 1.11 and 0.99 mm (the configuration's mean of seeds 0-2 on A100 40GB SXM4 GPUs, over 256 perturbed starts) |
| Block pushing, planned | CEM planning on `MultiBodyRigidFormer` trained on 10 blocks, each plan executed in MuJoCo: the first planning episode at 10 blocks, at the seed with the median 32-frame error among seeds 0-4 (its page's grid); at half speed, its last frame held | success in 66.67 ± 6.12 % of 60 episodes (seeds 0-4, A100 40GB SXM4), 98.33 % with CEM on MuJoCo ([results](docs/multibody_contact.md)) |

</details>

<a name="gallery"></a>
<table>
<tr>
<td align="center" width="33%"><a href="#lafan1-motion-tracking"><img src="docs/media/final/dance1_subject2.webp" width="100%" alt="A G1 tracking LAFAN1's dance1_subject2"></a><br><sub><b>G1</b> · LAFAN1 dance</sub></td>
<td align="center" width="33%"><a href="#animal-motion-tracking"><img src="docs/media/animals/stick_st.webp" width="100%" alt="A stick insect tracking its recorded kinematics"></a><br><sub><b>Stick insect</b> · recorded kinematics</sub></td>
<td align="center" width="33%"><a href="#hand-object-tracking"><img src="docs/media/hand/allegro_supertrack_apple.webp" width="100%" alt="An Allegro hand tracking an apple's motion"></a><br><sub><b>Allegro hand</b> · apple</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="#wuji-hand-piano-playing"><img src="docs/media/wuji_piano/ode.webp" width="100%" alt="Two Wuji hands playing Ode to Joy on a simulated keyboard"></a><br><sub><b>Two Wuji hands</b> · <i>Ode to Joy</i></sub></td>
<td align="center" width="33%"><a href="#ndms-in-robokits-planner"><img src="docs/media/robokit/g1_carry.webp" width="100%" alt="A G1 carrying a box, planned on the world model"></a><br><sub><b>Planning</b> · G1 box carrying on a world model</sub></td>
<td align="center" width="33%"><a href="docs/nedo.md"><img src="docs/media/nedo/grasp_soft_nedo.webp" width="100%" alt="NeDO on Newton's grasp_soft"></a><br><sub><b>Soft body</b> · NeDO's grasp</sub></td>
</tr>
</table>
<p align="center"><sub>Click a clip for its results. Credits and licenses as under the teaser.</sub></p>

## ⚡ Speed

[Jump to the speedup tables](#speedup-tables)

<p align="center"><img src="docs/media/speedups.webp" alt="Speedups of the neural dynamics models against physics simulators, and of RoboKit's and mbrl-lib's planning on them" width="760"/></p>
<p align="center"><sub>Bars: time per step on the same task, the baseline's at full width, at 4,096 parallel worlds (the Adroit door's: 16,384); the planners' rows: planning time. Made by <code>tools/make_speedup_chart.py</code>.</sub></p>

<a name="speedup-tables"></a>Each pair is SuperTrack's world model, then SuperMimic's: an acceleration model, then an increment
model (on the G1, SuperMimic's model is semi-implicit).

**Simulation, one step** at 4,096 parallel worlds (the Adroit door: 16,384) on one A100 40GB SXM4:

| task | speedup | against |
|---|---|---|
| [G1, LAFAN1 windows](benchmarks/steel/results.md) | 16.9× / 16.1× | Steel's fastest setting that passes the accuracy criteria |
| [Adroit door](benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator) | 69.7× / 64.3× | MuJoCo Warp |
| [racing quadrotor](benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator) | 22.8× / 22.6× | MuJoCo Warp |
| [stick insect](benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator), not engineered | 46.0× / 46.1× | MuJoCo Warp |
| [robomimic's Transport](benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator), not engineered | 765× / 757× | MuJoCo Warp |

Single values:

- [Wuji piano](benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator): 1,523-1,530× MuJoCo Warp, its
  four seed-0 models (both algorithms, both horizons). A model steps the policy's observed state of 192 numbers. MuJoCo Warp
  steps the full scene.
- [HDMI's scenes](benchmarks/ndm_speed/results.md): 45.3× Isaac Lab with MuJoCo-Warp. The MLP world model, on one H100.
- [Two G1s](benchmarks/g1_boxing/results.md#speed): 27.0× Isaac Lab with MuJoCo-Warp. The MLP world model, 4,096 pairs on
  one A100 80GB.

**Gradients** of SuperTrack's MLP world model on the G1, 4,096 worlds, one A100 40GB, each simulator in its faster setting
([details](benchmarks/ndm_speed/results.md)):

| | NablaEngine | MuJoCo Warp² | MJX³ |
|---|---|---|---|
| forward step | 6.2× | 23.2× | 98× |
| gradient of a 32-step rollout | 3.42× | 32.0× | 183× |

² Its gradient with the adjoint of MuJoCo Warp's pull request #1535. ³ Its gradient with MJX's solver as a fixed scan.

**Planning**, not engineered, against the same planner on MuJoCo Warp. RoboKit: the planning time per plan, on one A100
40GB SXM4. mbrl-lib: the time per executed step, on one A100 80GB SXM4.

| planner and task | speedup |
|---|---|
| [RoboKit](benchmarks/robokit_ndm/results.md): G1 box carrying | 3.0× / 3.0× |
| RoboKit: G1 climbing | 1.8× / 1.8× |
| RoboKit: Go2 jumping | 2.1× / 2.2× |
| [mbrl-lib](benchmarks/mbrl_lib/results.md): cart-pole | 20.8× / 20.9× |
| mbrl-lib: pusher | 9.9× / 10.5× |

**Why a world model steps faster than a rigid-body solver** (the G1 at 4,096 worlds on one A100 40GB SXM4,
[results](benchmarks/steel/results.md)):

- A world model's step is one network pass over the batch. The network is 80 % of its kernel time, and the step takes
  0.28 and 0.29 ms (SuperTrack's and SuperMimic's MLP world models).
- A solver's step is the robot's dynamics and contacts. [Steel](https://www.skild.ai/blogs/steel) (Skild AI), at its
  fastest setting that passes the accuracy criteria, spends 47.5 % of its kernel time on articulation dynamics, 25.9 % on
  collision and 20.3 % on contact rows: 4.68 ms a step.
- So the world models step 16.9x and 16.1x faster than Steel there, and 42.4x and 40.2x faster than MuJoCo Warp in Isaac
  Lab. After 32 steps their body errors are 19.6 and 22.8 mm, Steel's 30.2 mm, against the task's simulator, which the world
  models learned from.

**Training on a faster solver** (LAFAN1, `lafan1-supertrack-fast` and `lafan1-supermimic-fast`, means of seeds 0-2, one
A100 40GB PCIe; time to the target, not engineered; [results](benchmarks/steel/results.md#training-on-steel)):

| training simulator | minutes to return 0.82 | MPJPE-local there | iterations per second |
|---|---|---|---|
| Steel, fastest passing setting | 3.9 and 3.7 | 20.6 and 25.7 mm | 8.04 and 8.50 |
| MuJoCo Warp in Isaac Lab | 4.8 and 4.1 | 20.5 and 25.9 mm | 6.72 and 6.99 |
| Steel at the task's physics | 5.0 and 4.5 | 19.7 and 25.4 mm | 5.94 and 6.18 |

Steel's fastest passing setting steps the G1 2.5x as fast as MuJoCo Warp (4,096 worlds, A100 40GB SXM4). The training
iteration runs 1.2x as fast: its world-model and policy updates stay the same. SuperMimic's configuration is sooner at the
target, SuperTrack's has the lower error there.

<details>
<summary>The chart's rows</summary>

| rows | measure | GPU |
|---|---|---|
| NDM simulation: HDMI's scenes ([details](benchmarks/ndm_speed/results.md)), two G1s ([details](benchmarks/g1_boxing/results.md#speed)); the RigidFormer on HDMI's scenes | time per step at 4,096 worlds (two G1s: 4,096 pairs), the MLP world model's bf16 copy and the RigidFormer with fused Triton blocks; HDMI's scenes: the median of three tasks | HDMI's scenes: one H100; two G1s: one A100 80GB |
| NDM simulation: the G1 on LAFAN1's replay windows, beside Steel ([details](benchmarks/steel/results.md)) | control steps per second at 4,096 worlds: SuperTrack's acceleration MLP (`lafan1-supertrack-accurate`) and SuperMimic's semi-implicit MLP (`lafan1-supermimic-accurate`) as bf16 copies with the fused step, 14.80 M and 14.06 M, beside Steel's fastest setting that passes the accuracy criteria, 0.875 M (16.9x, 16.1x); MuJoCo Warp in Isaac Lab 0.349 M (42.4x, 40.2x). On four GPUs 89.2 M and 87.1 M, Steel's 4.13 M. The network is 80 % of the world model's kernel time; articulation dynamics and collision are 73 % of Steel's | one A100 40GB SXM4 (four for the four-GPU numbers) |
| NDM simulation: the Adroit door ([details](benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)) | world-steps per second at 16,384 worlds: SuperTrack's acceleration model as a bf16 copy, 27.62 M against MuJoCo Warp's 0.396 M (69.7x); SuperMimic's increment model 27.14 M against 0.422 M (64.3x); 1,629x / 1,600x the contributed native MuJoCo collector on eight CPU cores (16,962 world-steps/s). The bf16 step is 64 % / 66 % matrix products, the rest compiled elementwise kernels | one A100 40GB SXM4 |
| NDM simulation: the racing quadrotor ([details](benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)) | world-steps per second at 4,096 worlds, the fused step in fp32 (TF32 products) with the network as one kernel: SuperTrack's acceleration model 74.3 M against MuJoCo Warp's 3.26 M (22.8x); SuperMimic's increment model 73.7 M against 3.27 M (22.6x); with the network compiled layer by layer 19.6x / 19.0x. The network is 85 % of the step | one A100 40GB SXM4 |
| NDM simulation: the Wuji piano ([details](benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator)) | world-steps per second at 4,096 worlds: the horizon-3 SuperTrack run's `PianoDynamics` with its networks in bf16 (compiled, one CUDA graph), 46.24 M against MuJoCo Warp's 30,213 for a control step of the full scene (1,530x; the four seed-0 models, both algorithms at both horizons, 1,523-1,530x). The model steps the policy's 192-number observed state; its due-key error is 0.15 / 0.19 / 0.26 of a key's travel at 1 / 3 / 10 steps, the horizon-3 SuperMimic model's 0.16 / 0.19 / 0.32 | one A100 40GB SXM4 |
| NDM simulation: robomimic's Transport ([details](benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator)) | world-steps per second at 4,096 worlds, not engineered: the world models of the configurations' seed-0 runs without the smoothness term (the same network) as bf16 copies (compiled, one CUDA graph), SuperTrack's acceleration model 11.63 M against MuJoCo Warp's 15,196 for a control step of the training's scene (765x), SuperMimic's increment model 11.06 M against 14,614 (757x); Lift 256x / 256x and Square 725x / 736x | one A100 40GB SXM4 |
| NDM simulation: MIMIC-MJX's stick insect ([details](benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)) | world-steps per second at 4,096 worlds, not engineered: the world models of the configurations' seed-13 runs as bf16 copies (compiled, one CUDA graph), SuperTrack's acceleration model 15.46 M against MuJoCo Warp's 336,357 for a control step of the training's body (46.0x), SuperMimic's increment model 15.48 M against 336,223 (46.1x) | one A100 40GB SXM4 |
| the G1's forward step and the gradient of a 32-step rollout ([details](benchmarks/ndm_speed/results.md)) | SuperTrack's MLP world model against NablaEngine, MuJoCo Warp with the adjoint of its pull request #1535 and MJX, each in its faster setting | one A100 40GB |
| RoboKit planning ([details](benchmarks/robokit_ndm/results.md)) | the example's whole planning time at the planner's own worlds on the acceleration and on the increment model, the median over twenty plans (planner seeds 0-9, twice; the acceleration model's G1 box carrying over ten, seeds 0-9 once); the simulation step's speedup beside the task | one A100 40GB SXM4 |
| mbrl-lib planning ([details](benchmarks/mbrl_lib/results.md)) | the planner's time per executed step on the acceleration and on the increment model, timed in one session, the median over three planner seeds; the step's speedup at 4,096 worlds beside the task | one A100 80GB SXM4 |

The Adroit door: MuJoCo Warp without no-slip and without multi-contact or native CCD, which it refuses with this model's
margins; the CPU collector and the world models' training data keep no-slip.

</details>

## 🏆 Leaderboard

For each task, the fastest and the most accurate configuration in this repository (LAFAN1: by pose error and by return);
each task's section has its settings table and its results. Hands: apple / spray bottle / can; the target is a success
of 0.99 with the object within 10 mm. Quadrotor: ellipse / lemniscate / race track; the target is a success of 0.99 with
the position within 20 mm. Adroit Pen, Hammer
and Relocate: native final success and normalized tracking RMSE over 256 starts, from contributed runs on an L40S, not
re-verified on an A100. Manipulation: Lift / Square / Transport; the target is the hand task's, a success of 0.99
(robosuite's test at the last frame, a tracking proxy) with the object within 10 mm. Bimanual manipulation: Transfer
Cube / Insertion; the same target, with success as ACT's reward of 4 read off the simulator's contacts; each run trains
until it has settled (its last five checkpoints agree; from 12,000 iterations on, the cap 48,000): eleven of the twelve
runs settled and one of SuperMimic's on Transfer Cube had not at the cap, so no comparison between the algorithms is
drawn there.
Commands:
[Recommended settings](#-recommended-settings), [Results](#-results).

| Task | Goal | Configuration | Result |
|---|---|---|---|
| **[LAFAN1 tracking](#lafan1-motion-tracking)**, 40 clips, MLP world model | 🚀 fastest, one GPU | `lafan1-supertrack-fast` and `lafan1-supermimic-fast` ([BlinkMimic's recipe](#blinkmimics-options), both with the lean options) | return 0.82 after **4.13 ± 0.18** and **3.52 ± 0.30 min**, MPJPE-local there **22.4 ± 0.7** and **27.0 ± 1.0 mm**, on an A100 40GB SXM4 (seeds 0-2) |
|  | 🎯 lowest pose error | `lafan1-supertrack-accurate`, 3 h on an A100 40GB SXM4 | MPJPE-local **10.8 ± 0.2 mm**, joint angle **2.10 ± 0.07°**, return 0.899 ± 0.003 (seeds 12-14); `lafan1-supermimic-accurate` **16.4 ± 0.3 mm**, **2.93 ± 0.04°** |
|  | 📈 highest return | `lafan1-supermimic-accurate`, 3 h on an A100 40GB SXM4 | return **0.913 ± 0.002**, MPJPE-local 16.4 ± 0.3 mm (seeds 12-14); `lafan1-supertrack-accurate` **0.899 ± 0.003** |
| **LAFAN1 tracking**, 40 clips, MLP world model, four GPUs | 🚀 fastest | `lafan1-supertrack-fast-4gpu` and `lafan1-supermimic-fast-4gpu` ([XMimic](docs/algorithms/xmimic.md)'s layout AWL: actor, world model, policy and probe sweeps on a GPU each; the kinematics as fused kernels) | return 0.82 after **1.47 ± 0.05** and **1.42 ± 0.09 min**, MPJPE-local there **21.9 ± 0.5** and **26.9 ± 0.4 mm**, on four A100 40GB SXM4 (seeds 3-5); XMimic's own code, run here on the same GPUs with its evaluator: 1.81 ± 0.13 min (not ranked) |
| **LAFAN1 tracking**, RigidFormer world model | 🎯 lowest pose error | `lafan1-supertrack-rf-accurate` (the small RigidFormer: one token per anatomical joint, width 128, 2 blocks), 3 h on an A100 40GB SXM4 | MPJPE-local **11.4 ± 0.1 mm**, joint angle **2.09 ± 0.03°**, return 0.890 ± 0.003 (seeds 12-14); `lafan1-supermimic-rf-accurate` **17.4 ± 0.3 mm**, **3.19 ± 0.01°** |
|  | 📈 highest return | `lafan1-supermimic-rf-accurate`, 3 h on an A100 40GB SXM4 | return **0.904 ± 0.002**, MPJPE-local 17.4 ± 0.3 mm (seeds 12-14); `lafan1-supertrack-rf-accurate` **0.890 ± 0.003** |
| **[LAFAN1 tracking, trained on Steel](#ndms-beside-steel-the-g1)**, 40 clips, MLP world model, one GPU | ⏱ time to the target, not engineered | `lafan1-supertrack-fast` and `lafan1-supermimic-fast` on Steel's fastest passing setting, merged inertia corrected, without the options Steel's training simulator lacks ([which](benchmarks/steel/results.md#training-on-steel)) | return 0.82 on the task's simulator after **3.9 (3.7-4.0)** and **3.7 (3.4-4.0) min**, MPJPE-local there **20.6 (20.2-21.0)** and **25.7 (25.2-26.5) mm**; trained on MuJoCo Warp 4.8 (4.6-4.9) and 4.1 (3.7-4.6) min, 20.5 and 25.9 mm; at Steel's task physics 5.0 (4.9-5.2) and 4.5 (4.3-4.6) min, 19.7 and 25.4 mm (an A100 40GB PCIe, seeds 0-2) |
| **[Two G1s](#two-g1s-one-two-person-clip)**, one two-person clip | 🚀 fastest, one GPU | `two-g1-supertrack` and `two-g1-supermimic` (each algorithm's [fused kernels](#two-g1s-one-two-person-clip) and a halved policy batch) | return 0.88 after **3.48 ± 0.49** and **2.70 ± 0.27 min**, root-relative MPJPE there **16.8 ± 0.9** and **20.5 ± 0.4 mm**, on an A100 40GB SXM4 (MLP world model, seeds 0-3) |
|  | 🚀 fastest, three GPUs | `two-g1-supertrack-3gpu` and `two-g1-supermimic-3gpu` (the same with layout AWL: actor, world model and policy on a GPU each) | return 0.88 after **1.63 ± 0.15** and **1.48 ± 0.16 min**, level within the seeds' spread; root-relative MPJPE there **16.1 ± 0.3** and **20.6 ± 0.5 mm**, on three A100 40GB SXM4 (seeds 0-2) |
|  | 🎯 lowest pose error (root-relative) | `two-g1-supertrack` | root-relative MPJPE **14.1 ± 0.2 mm** (MLP world model, seeds 0-2, 9,396 iterations) |
|  | 📈 highest return | `two-g1-supermimic` | return **0.9055 ± 0.0011** (MLP world model, seeds 0-2, 9,396 iterations) |
| **[Human-object interaction](#human-object-interaction-hdmis-tasks)**, HDMI's 13 tasks | 🎯 most accurate | `hoi-supertrack`, with `--task` ([two tasks take more options](benchmarks/hdmi_hoi/results.md#configurations)) | keypoint error **26.8-87.0 mm** over the 13 tasks, the lower on every task, at a mean success of **0.9984** on the twelve that can succeed (seeds 6-8, H100 80GB); `hoi-supermimic` **67.5-152.1 mm** at **0.9977**, success level |
| **[Hand-object tracking](#hand-object-tracking)**, Inspire hand, three clips, smooth targets (`--target_rate_w 12.5`) | 🚀 fastest, one GPU | `hand-supertrack-fast --st_cost_mean --noise_free_frac 0.25` with the [speed options](#hand-object-tracking) | **0.9 / 0.8 / 1.5 min**, every run, mean 1.04 min, object 2.5 mm (an A100 40GB, seeds 0-2; the fastest of four candidates timed per algorithm); `hand-supermimic-accurate` with HOI's optimizer options, `--noise_free_frac 0.25 --bptt_decay 0.95 --ckpt_every 200` 2.09 min, 3.9 mm |
|  | 🚀 fastest, three GPUs | `hand-supertrack-fast --st_cost_mean --noise_free_frac 0.25` with the speed options and `--layout AWL` | **0.7 / 0.5 / 0.8 min**, every run, mean 0.68 min, object 2.5 mm (three A100 40GB, seeds 0-2; the fastest of four candidates timed per algorithm); `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --noise_free_frac 0.25 --bptt_decay 1` 1.40 min, 3.7 mm |
|  | 🎯 most accurate | `hand-supertrack-fast --st_imag_noise 0.1 --st_cost_mean --noise_free_frac 0.25 --iterations 20000` | object position **2.5 / 1.4 / 2.8 mm** at a success of 99.9-100 % (seeds 20-22, A100 40GB); `hand-supermimic-accurate` with [HOI's optimizer options](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty) and `--noise_free_frac 0.25` **4.9 / 2.9 / 3.6 mm** at 100 % |
| **Hand-object tracking**, Allegro hand, three clips, smooth targets (`--target_rate_w 4`) | 🚀 fastest, one GPU | `hand-supermimic-fast --action_noise 0.2` with the [speed options](#hand-object-tracking) | **1.0 / 0.9 / 1.2 min**, every run, mean 1.02 min, object 3.3 mm (an A100 40GB, seeds 32-34; the fastest of four candidates timed per algorithm); `hand-supertrack-fast --st_fail_w 5 --st_cost_mean` mean 1.72 min with the lower object error, 2.0 mm |
|  | 🚀 fastest, three GPUs | `hand-supermimic-fast --action_noise 0.2` with the speed options and `--layout AWL` | **0.7 / 0.7 / 0.9 min**, every run, mean 0.76 min, object 3.2 mm (three A100 40GB, seeds 32-34; the fastest of four candidates timed per algorithm); `hand-supertrack-fast --st_fail_w 5 --st_cost_mean` 0.91 min with the lower object error, 2.1 mm |
|  | 🎯 most accurate | `hand-supertrack-fast --st_fail_w 5 --st_cost_mean --iterations 20000` | object position **2.6 / 1.5 / 2.6 mm** at a success of 99.6-100 % (seeds 0-2 and 17-19, A100 40GB); `hand-supermimic-fast --action_noise 0.2 --iterations 20000` **3.7 / 3.3 / 3.7 mm** at 99.7-100 % |
| **Hand-object tracking**, XHand, three clips, smooth targets (`--target_rate_w 4`) | 🚀 fastest, one GPU | `hand-supermimic-fast --wm_batches 2` with the [speed options](#hand-object-tracking) | **0.8 / 0.8 / 1.0 min**, every run, mean 0.86 min, object 3.5 mm (an A100 40GB, seeds 0-2); `hand-supertrack-fast --st_cost_mean` mean 0.93 min, 2.5 mm, outside the [motion check](#hand-object-tracking) (its targets' change 2.01 times the reference's) |
|  | 🚀 fastest, three GPUs | `hand-supermimic-fast --wm_batches 2` with the speed options and `--layout AWL` | **0.6 / 0.7 / 0.8 min**, every run, mean 0.69 min, object 3.4 mm (three A100 40GB, seeds 0-2); `hand-supertrack-fast --st_cost_mean` 0.62 min, 2.2 mm, outside the motion check (2.03 times) |
|  | 🎯 most accurate | `hand-supertrack-fast --st_cost_mean --iterations 20000` | object position **2.9 / 1.6 / 2.3 mm** at a success of 100 % (seeds 0-2, A100 40GB); `hand-supermimic-fast --action_noise 0.2 --iterations 20000` **3.6 / 2.2 / 3.8 mm** |
| **[Quadrotor trajectory tracking](#quadrotor-trajectory-tracking)**, a racing quadrotor, three tracks | ⏱ time to the target, not engineered | `quadrotor-supertrack-fast` | **0.38 / 0.32 / 0.36 min** on the autonomous flights, every run (an A100 40GB SXM4, mean of seeds 0-2); `quadrotor-supermimic-fast` **0.71 / 0.69 / 0.67 min** |
|  | 🎯 most accurate | `quadrotor-supertrack-accurate` | position **3.06 / 1.89 / 1.98 mm** on the autonomous flights, **1.11 / 0.99 / 2.75 mm** on the piloted ones, at a success of 100 % (seeds 0-2, A100 40GB SXM4); `quadrotor-supermimic-accurate` **5.71 / 3.95 / 4.08 mm** and **4.48 / 4.00 / 6.63 mm** |
| **[Adroit Door tracking](#adroit-door-tracking)**, door and latch started up to 0.3 rad open | 🎯 most accurate | `train_door_full --door-latch-offset 0.3` with `--method supertrack --residual-scale 0.2` and with `--method supermimic`, openings level | the door open on **99.3 ± 0.8 %** and **99.5 ± 0.9 %** of 256 starts (the demonstration's controls: 65.2 %); return **8.165 ± 0.054** and **7.927 ± 0.066**, door RMSE 0.1403 ± 0.0054 and 0.1320 ± 0.0060 rad (seeds 0-2, A100 40GB) |
|  | ⏱ time to the target, not engineered | `train_door_full --door-latch-offset 0.3` with `--method supertrack --lr 8e-4` and `--method supermimic` | 99 % open after **35.5 ± 13.6** and **13.1 ± 7.9 min** of training, ending at 91.1 ± 6.4 % and 99.5 ± 0.9 % open (seeds 0–2, A100 40GB) |
| **[Adroit Pen, Hammer and Relocate tracking](#adroit-pen-hammer-and-relocate-tracking)**, one demonstration each; contributed runs on an L40S, not re-verified on an A100 | 🎯 most accurate, Pen | `train_adroit --method supertrack` | native final success **96.7 ± 1.2 %**, normalized tracking RMSE **0.0519 ± 0.0043**; `--method supermimic` **79.4 ± 28.5 %**, **0.2380 ± 0.1386**; the demonstration's controls alone 58.6 %, 0.4024 (seeds 0-2, L40S) |
|  | 🎯 most accurate, Hammer | `train_adroit --method supertrack` | **100.0 ± 0.0 %**, **0.0485 ± 0.0231**; `--method supermimic --nail-tracking-std .001` **73.0 ± 45.0 %**, **0.0762 ± 0.0155**; the demonstration's controls alone 51.2 %, 0.0389 (seeds 0-2, L40S) |
|  | 🎯 most accurate, Relocate | `train_adroit --method supertrack` | **100.0 ± 0.0 %**, **0.0508 ± 0.0027**; `--method supermimic` **100.0 ± 0.0 %**, **0.2059 ± 0.0255**; the demonstration's controls alone 100.0 %, 0.0316 (seeds 0-2, L40S) |
| **[Wuji Hand piano](#wuji-hand-piano-playing)**, two hands, Eden's *Ode to Joy* | 🎯 most accurate | `run.sh supertrack --horizon 3 --st-reg 0.01` | Eden F1 **0.903 ± 0.015** on 256 held-out starts, SuperMimic's `--horizon 3 --gamma 0.95 --bptt-decay 0.95` **0.833 ± 0.079** (seeds 0-2, A100 40GB); in an earlier set of finals with the same configurations, seeds and GPU type, 0.804 ± 0.140 and 0.708 ± 0.115, with SuperTrack's horizon-8 configuration the most accurate (0.888 ± 0.092) |
| **[Manipulation demonstration tracking](#manipulation-demonstration-tracking)**, one or two Pandas, robomimic's Lift / Square / Transport | ⏱ time to the target, not engineered | `robomimic-supertrack` | **1.03 / 2.12 / 7.90 min** on Lift / Square / Transport, every run, at an object error of 0.58 / 5.02 / 4.69 mm there (seeds 10-12, A100 40GB SXM4; `robomimic-supermimic` 1.11 / 4.53 / 21.93 min at 2.68 / 5.34 / 2.73 mm) |
|  | 🎯 most accurate | `robomimic-supertrack` | object position **0.25 / 0.86 / 2.05 mm** at a success of 100 / 100 / 100 % (seeds 10-12, A100 40GB SXM4; `robomimic-supermimic` 0.58 / 1.97 / 2.68 mm at 100 / 100 / 99.9 %) |
| **[Bimanual demonstration tracking](#bimanual-demonstration-tracking)**, ALOHA's two arms, ACT's Transfer Cube / Insertion | ⏱ time to the target, not engineered | `aloha-supertrack`, `aloha-supermimic` | 10.0 min / not reached, and 32.1 min (2 of 3 runs) / not reached, each run trained until it has settled (seeds 0-2, each run alone on an A100 80GB SXM4) |
|  | 🎯 most accurate | `aloha-supertrack`, `aloha-supermimic` | object position 1.54 / 5.42 mm and 9.02 / 10.4 mm at a success of 100 / 0 % and 67.3 / 0.4 % (seeds 0 / 1 / 2: 100 / 100 / 100 and 0 / 0 / 0 %; 98.8 / 100 / 3.1 and 0 / 1.2 / 0 %; on Insertion 100 / 100 / 100 and 100 / 39.5 / 0 % of the rollouts reach the reward of 3, the peg on the socket; eleven of the twelve runs settled, SuperMimic's seed 2 on Transfer Cube had not at the cap of 48,000 iterations; the demonstration's recorded targets alone: 100 / 100 %; each run at the checkpoint it stops at, A100 80GB SXM4) |
| **[Animal motion tracking](#animal-motion-tracking)**, MIMIC-MJX's stick insect, ten clips, smooth targets | 🎯 most accurate | `stick-supertrack` | bodies **0.256 mm** with no episode ended, held-out clips 0.552 mm with none ended (seeds 13-15, A100 40GB SXM4); `stick-supermimic` **0.283 mm**, held-out 0.644 mm with 3.3 % ended |
|  | ⏱ time to the target | not measured | |
| **[Humanoid motion tracking on MuJoCo-Warp](#humanoid-motion-tracking-on-mujoco-warp-h1)**, a Unitree H1, one policy on 34 LAFAN1 clips; contributed runs on an H200, not re-verified on an A100 | 🎯 most accurate | `h1-supertrack` and `h1-supermimic` | return **0.929 ± 0.003** / **0.929 ± 0.002**, success 0.969 ± 0.022 / 0.975 ± 0.023, MPJPE about the pelvis 16.0 ± 0.4 / 22.9 ± 0.5 mm (SuperTrack / SuperMimic, seeds 9-11, 16,000 iterations, 42.8 / 47.8 min on an H200) |
| **[Muscles](#muscle-actuated-character)**, MuscleVAE's character | 🎯 most accurate | `muscles-supertrack-rf` (the body-token RigidFormer, width 128, 2 blocks), 3 h on an A100 40GB PCIe | MPJPE **34.9 ± 0.7 mm** in the root frame, episodes ended 0.0004 ± 0.0008 (seeds 1-3); `muscles-supermimic-rf` **60.2 ± 2.0 mm** (heading frame: 35.1 ± 0.7 and 38.5 ± 3.4 mm), with the lower joint error, 8.7 ± 0.4 against 10.1 ± 0.3 deg; with the MLP, `muscles-supertrack` 38.1 ± 1.0 mm and `muscles-supermimic` 65.6 ± 8.1 mm, joint error 10.6 ± 1.1 and 9.7 ± 0.4 deg (four tuning rounds to the RigidFormer's nine) |
|  | 🚀 fastest | not compared yet | |
| **[NDM in RoboKit's planner](#ndms-in-robokits-planner)**, G1 box carrying / climbing, Go2 jumping, one A100 40GB | ⏱ planning time, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level | planning **3.0x / 1.8x / 2.1x** and **3.0x / 1.8x / 2.2x** faster than on MuJoCo Warp (9 → 3 / 3, 7 → 4 / 4, 65 → 31 / 30 s); **20 of 20** plans pass on each task for each, MuJoCo Warp's 10 of 10 ([results](benchmarks/robokit_ndm/results.md)) |
| **[NDM in mbrl-lib's planner](#ndms-in-mbrl-libs-planner)**, PETS' cart-pole / pusher, one A100 80GB | ⏱ planning time, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level | planning **20.8x / 9.9x** and **20.9x / 10.5x** faster than on MuJoCo Warp (0.314 → 0.0151 / 0.0150 s, 0.300 → 0.0303 / 0.0286 s a step), 103.8x / 31.3x and 104.3x / 33.2x faster than mbrl-lib's CPU pool; 30 of 30 / 28 of 30 plans at the bar for each ([results](benchmarks/mbrl_lib/results.md)) |
| **[NDM as the simulator](#adroit-door-tracking)**, the Adroit door, 16,384 worlds on an A100 40GB SXM4 | 🚀 fastest | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level | **27.62 M** and **27.14 M world-steps/s**, 69.7x and 64.3x MuJoCo Warp, which was timed beside each model on that model's states (0.396 M and 0.422 M), 1,629x and 1,600x the contributed collector on eight CPU cores; at 4,096 worlds 20.85 M and 21.55 M ([results](benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)) |
| **[NDM as the simulator](#quadrotor-trajectory-tracking)**, the racing quadrotor, 4,096 worlds on an A100 40GB SXM4 | ⏱ throughput, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs, the fused step in fp32, the network as one kernel | **74.3 M** and **73.7 M world-steps/s**, 22.8x and 22.6x MuJoCo Warp's 3.26 M / 3.27 M; 34.2x / 34.1x at 1,024 worlds, 11.5x at 65,536 ([results](benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)) |
| **[NDM as the simulator](#wuji-hand-piano-playing)**, the Wuji piano, 4,096 worlds on an A100 40GB SXM4 | ⏱ throughput, not engineered | the task's `PianoDynamics`, its networks in bf16 (both algorithms' models within 1 %) | **46.2 M world-steps/s**, 1,530x MuJoCo Warp's 30,213 for a control step of the full scene; the model steps only the policy's 192-number observed state, a due key's depth off by 0.15 / 0.19 / 0.26 of its travel at 1 / 3 / 10 steps (SuperTrack's horizon-3 model; SuperMimic's 0.16 / 0.19 / 0.32; the lowest of the four seed-0 models, SuperMimic's horizon-8 one, 0.09 / 0.10 / 0.13) ([results](benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator)) |
| **[NDM as the simulator](#manipulation-demonstration-tracking)**, robomimic's Transport, 4,096 worlds on an A100 40GB SXM4 | ⏱ throughput, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies | **11.63 M** and **11.06 M world-steps/s**, 765x and 757x MuJoCo Warp's 15,196 and 14,614 for a control step of the scene (25 physics steps); Lift 256x / 256x, Square 725x / 736x ([results](benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator)) |
| **[NDM as the simulator](#animal-motion-tracking)**, MIMIC-MJX's stick insect, 4,096 worlds on an A100 40GB SXM4 | ⏱ throughput, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies | **15.46 M** and **15.48 M world-steps/s**, 46.0x and 46.1x MuJoCo Warp's 336,357 and 336,223 for a control step of the body (5 physics steps) ([results](benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)) |
| **[NDM as the simulator](#ndms-beside-steel-the-g1)**, the G1 on LAFAN1's replay windows, 4,096 worlds on an A100 40GB SXM4 | 🚀 fastest | SuperTrack's acceleration model and SuperMimic's semi-implicit model (`lafan1-supertrack-accurate`, `lafan1-supermimic-accurate`), MLPs as bf16 copies with the fused step | **14.80 M** and **14.06 M control steps/s**, 16.9x and 16.1x Steel's fastest setting that passes the accuracy criteria (0.875 M), 42.4x and 40.2x MuJoCo Warp in Isaac Lab (0.349 M); body error after 32 steps 19.6 and 22.8 mm, Steel's 30.2 mm; on four GPUs 89.2 M and 87.1 M, Steel's 4.13 M ([results](benchmarks/steel/results.md)) |
| **[NDM as the simulator](#ndms-as-simulators-hdmis-scenes)**, HDMI's move_suitcase, 4096 worlds on an H100 | ⏱ throughput, not engineered | the MLP world model (acceleration parameterization) as a bf16 copy | **16.28 M env-steps/s**, 45.9x the physics engine's 0.35 M; RigidFormer 2.30 M, 6.5x; the increment parameterization was not timed ([results](benchmarks/ndm_speed/results.md)) |
| **[Deformable interaction](docs/nedo.md)**, a learned inner-update optimizer (NeDO†) beside Newton's block-descent solver (VBD) on four base and four high-resolution Newton scenes (a fifth not measured), and NeDO alone on two standalone cloth scenes, one A100 40GB | ⏱ time to the target, not engineered | lowest 4/4 passing (substeps × iterations) cell per solver: NeDO† 2×5 / 2×5 / 2×5 / 5×8, VBD 5×6 / – / 2×5 / 2×5; standalone `zhojyu/nedo` `infer.py` (`2026-12-05.pt`) | lowest passing ms/frame (`grasp_soft` / `grasp_cloth` / `cloth_on_boxes` / `box_on_soft`; passing cells differ in dt): NeDO† **3.27 / 5.53 / 5.39 / 11.14**, VBD **5.47 / none / 5.58 / 1.30**; at equal settings VBD is lower in 18 of 24 cells; standalone `franka` **2.31×** and `two-layers` **0.91×** real time ([results](docs/nedo.md)) |
|  | ⏱ time to the target, not engineered (4,225–10,201-vertex stiff & two-layer cloth drapes) | lowest 4/4 passing cell on the 7-cell grid per solver: NeDO `2×5` / `2×10` / `2×5`, VBD `5×10` / `5×20` / `5×10` (1× A100 40GB) | lowest passing ms/frame (`cloth_drape_4k_stiff` / `cloth_drape_10k_stiff` / `multilayer_cloth_5k`, not engineered): NeDO **4.76 / 13.85 / 6.17**, VBD **11.40 / 30.33 / 19.15** (VBD/NeDO 2.40× / 2.19× / 3.11× on this grid). At equal settings VBD takes 0.57–0.91× NeDO's time; `grasp_cloth_4k_stiff` 0/4 both; `soft_beam_4k_stiff` not measured (NeDO's TF32 check at `64911417` stops it; VBD not run; [results](docs/nedo.md#high-resolution-high-stiffness-and-multi-layer-newton-scenes-422510201-vertices)) |
| **[Multiphysics IPC](#multiphysics-ipc-libuipc)**, four `libuipc` scenes (five arms: rods, ABD+FEM stack base and floor channel, robot hand grasping apple, cloth draping on bunny), one A100 40GB PCIe | 🎯 most accurate | token-level `RigidFormer` (`UipcWorldModel` and Patch-NDM `BunnyClothWorldModel`, 0.62–1.41M params) beside flattened `MLP` (0.85–6.10M params), each run at its own stop | 32-frame open-loop RMSE (`rods` / `stack base` / `stack floor` / `hand+apple` / `bunny_cloth`, seeds 10–15): RigidFormer **3.78 / 39.04 / 38.73 / 61.94 / 37.97 mm** beside MLP 29.03 / 71.59 / 69.56 / 65.55 / 66.71 mm (8-frame **0.79 / 6.10 / 6.08 / 5.57 / 14.00** beside 5.79 / 13.46 / 13.49 / 6.47 / 16.60 mm; RigidFormer lower on all 30 seed pairs with 1.4–4.3× fewer parameters; [results](docs/libuipc.md)) |
|  | ⏱ time to the target, not engineered | both networks, trained with `--no-sync --fused-adamw --amp bf16 --compile --cuda-graph` | training time to the weaker network's best validation error (the same arms and seeds): MLP **4.1 / 14.2 / 12.9 / 1.3 / 16.8 s**, RigidFormer **3.0 / 30.5 / 25.4 / 2.2 / 2.8 s**. At equal training time the RigidFormer's 32-frame error is 75.2% lower on the rods, 21.4 / 15.5% higher on the two stacks, 5.9% lower on the hand and 43.0% lower on the cloth ([results](docs/libuipc.md#equal-training-time)) |
| **[Multi-body contact & CEM MPC](docs/multibody_contact.md)**, dominoes / a pile / clutter (8 / 8 / 6 objects, fixed order) | 🎯 most accurate | `MultiBodyRigidFormer` (0.55 m contact cutoff); both models train until their validation error stops falling, seeds 0–4, 1× A100 40GB SXM4 | 32-frame position RMSE **28.517 ± 2.150 / 59.932 ± 28.459 / 50.586 ± 7.528 mm**, `MultiBodyMLP` 76.989 ± 3.825 / 75.853 ± 2.027 / 118.650 ± 5.535 mm. On the pile 2 of 5 seeds are above the MLP. 4.50 / 4.37 / 4.41× the MLP's time per training step; the MLP reaches its own final validation error before the RigidFormer does on 12 of 15 seeds (time to the target, not engineered). |
| | 🎯 most accurate, planning success | CEM MPC on `MultiBodyRigidFormer` trained and tested on 10 blocks, 60 episodes, seeds 0–4, 1× A100 40GB SXM4 | **66.67 ± 6.12 %**, `MultiBodyMLP` 0.33 ± 0.75 %. Trained on 6 blocks, the RigidFormer reaches 46.33 ± 10.63 % at 10 and 36.00 ± 6.93 % at 14 blocks. On the same episodes CEM on MuJoCo reaches 98.33 % and the CPU heuristic 20.00 % (10 blocks). |

*† NeDO's rigid bodies use upstream's experimental learned rigid optimizer.*

[NablaMimic](docs/algorithms/nablamimic.md) (∇Mimic) trains through a differentiable simulator, without a world model.
Its authors' code, unmodified, with its own evaluation (seeds 0-2), first reaches return 0.82 after 14.48 ± 4.31 min
with its published configuration on an A100 80GB SXM4, and after 18.48 ± 1.72 min with a reduced-memory one on an A100
40GB SXM4. Not ranked with the table: the evaluators differ ([details](#training-speed)).

## 🧭 Recommended settings

Each training task's best settings, as measured here, are named configurations (on the hands, and on two human-object interaction
tasks each, with options beside them); both methods are on offer for every task.

- `ndm-train --config NAME` runs one; `train_hoi`, `train_hand`, `train_muscles`, `train_quadrotor`, `train_quadruped`,
  `train_robomimic`, `train_animal` and `train_humanoid` take `--config` too;
  `train_door_full` and `train_adroit` take the options as given in their rows.
- Options given beside it take precedence.
- `--config list` prints the names with what each measured.

| Task | Goal | SuperTrack | SuperMimic |
|---|---|---|---|
| **LAFAN1**, MLP world model | lowest pose error, highest return | `lafan1-supertrack-accurate`: MPJPE-local 10.8 mm, joint angle 2.10°, return 0.899 (3 h, A100 40GB SXM4, seeds 12-14) | `lafan1-supermimic-accurate`: 16.4 mm, 2.93°, return 0.913 (the same) |
| | fastest, one GPU | `lafan1-supertrack-fast`: return 0.82 in 4.13 min, MPJPE-local there 22.4 mm (A100 40GB SXM4) | `lafan1-supermimic-fast`: 3.52 min, 27.0 mm |
| | fastest, four GPUs | `lafan1-supertrack-fast-4gpu`: 1.47 min, 21.9 mm (four A100 40GB SXM4) | `lafan1-supermimic-fast-4gpu`: 1.42 min, 26.9 mm |
| **LAFAN1**, RigidFormer | lowest pose error, highest return | `lafan1-supertrack-rf-accurate`: MPJPE-local 11.4 mm, joint angle 2.09°, return 0.890 (3 h, A100 40GB SXM4, seeds 12-14) | `lafan1-supermimic-rf-accurate`: 17.4 mm, 3.19°, return 0.904 (the same) |
| **Two G1s**, MLP world model (add `--motion_dir`) | lowest pose error, highest return | `two-g1-supertrack`: MPJPE 46.2 / 14.1 mm, return 0.8925 (seeds 0-2, 9,396 iterations) | `two-g1-supermimic`: 45.3 / 16.0 mm, return 0.9055 (the same) |
| | fastest, one GPU | `two-g1-supertrack`: return 0.88 in 3.48 ± 0.49 min, root-relative MPJPE there 16.8 mm (seeds 0-3, A100 40GB SXM4) | `two-g1-supermimic`: 2.70 ± 0.27 min, 20.5 mm |
| | fastest, three GPUs (`--layout AWL`) | `two-g1-supertrack-3gpu`: 1.63 ± 0.15 min, 16.1 mm (seeds 0-2, three A100 40GB SXM4) | `two-g1-supermimic-3gpu`: 1.48 ± 0.16 min, 20.6 mm |
| **Two G1s**, RigidFormer | | `two-g1-supertrack-rf`: 0.894 ± 0.002, 47.2 / 14.7 mm (0.5 h, 4,373 iterations) | `two-g1-supermimic-rf`: 0.904 ± 0.001, 45.8 / 17.0 mm (0.5 h, 5,718 iterations) |
| **Human-object interaction**, HDMI's 13 tasks (`train_hoi`, add `--task`; two tasks each take [more options](benchmarks/hdmi_hoi/results.md#configurations)) | most accurate | `hoi-supertrack`: keypoint error 26.8-87.0 mm, mean success 0.9984 on the twelve tasks that can succeed (seeds 6-8, H100 80GB) | `hoi-supermimic`: 67.5-152.1 mm, 0.9977 (the same) |
| **Inspire hand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 20000`: object 2.5 / 1.4 / 2.8 mm | `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25`: 4.9 / 2.9 / 3.6 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --st_no_imag_r`: the target in 0.9 / 0.8 / 1.5 min (mean 1.04, 18.4 it/s), object 2.5 mm | `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 0.95 --iterations 6000 --ckpt_every 200 --sm_reuse_input`: 1.5 / 1.1 / 3.6 min (mean 2.09, 15.5 it/s), 3.9 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --st_no_imag_r`: the target in 0.7 / 0.5 / 0.8 min (mean 0.68, 39.8 it/s), object 2.5 mm | `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 1 --sm_reuse_input`: 0.9 / 0.7 / 2.2 min (8 of 9 runs, mean 1.40, 31.1 it/s), 3.7 mm |
| **Allegro hand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000`: object 2.6 / 1.5 / 2.6 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`: 3.7 / 3.3 / 3.7 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 1.0 / 1.0 / 3.2 min (mean 1.72, 17.8 it/s), object 2.0 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --sm_reuse_input`: 1.0 / 0.9 / 1.2 min (mean 1.02, 15.2 it/s), 3.3 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.6 / 0.6 / 1.5 min (mean 0.91, 39.6 it/s), object 2.1 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --sm_reuse_input`: 0.7 / 0.7 / 0.9 min (mean 0.76, 29.6 it/s), 3.2 mm |
| **XHand**, smooth targets (`train_hand`, add `--clip`) | most accurate | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000`: object 2.9 / 1.6 / 2.3 mm | `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`: 3.6 / 2.2 / 3.8 mm |
| | fastest, one GPU, with the speed options | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.7 / 0.8 / 1.3 min (mean 0.93, 18.4 it/s), object 2.5 mm; outside the motion check (its targets' change 2.01 times the reference's) | `hand-supermimic-fast --wm_batches 2 --target_rate_w 4 --sm_reuse_input`: 0.8 / 0.8 / 1.0 min (mean 0.86, 19.5 it/s), 3.5 mm |
| | fastest, three GPUs (`--layout AWL`), with the speed options | `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --st_no_imag_r`: the target in 0.5 / 0.6 / 0.8 min (mean 0.62, 39.4 it/s), object 2.2 mm; outside the motion check (2.03 times) | `hand-supermimic-fast --wm_batches 2 --target_rate_w 4 --sm_reuse_input`: 0.6 / 0.7 / 0.8 min (mean 0.69, 30.4 it/s), 3.4 mm |
| **Muscles**, MLP world model (`train_muscles`) | | `muscles-supertrack`: MPJPE 38.1 mm | `muscles-supermimic`: 65.6 mm |
| **Muscles**, RigidFormer | | `muscles-supertrack-rf`: MPJPE 34.9 mm | `muscles-supermimic-rf`: 60.2 mm |
| **Quadrotor** (`train_quadrotor`, add `--flight`) | most accurate | `quadrotor-supertrack-accurate`: position 3.06 / 1.89 / 1.98 mm (A100 40GB SXM4) | `quadrotor-supermimic-accurate`: 5.71 / 3.95 / 4.08 mm |
| | time to the target, not engineered | `quadrotor-supertrack-fast`: the target in 0.38 / 0.32 / 0.36 min (A100 40GB SXM4) | `quadrotor-supermimic-fast`: 0.71 / 0.69 / 0.67 min |
| **Adroit door**, door and latch up to 0.3 rad open (`train_door_full --door-latch-offset 0.3`) | most accurate | `--method supertrack --residual-scale 0.2`: opened 99.3 %, return 8.165 | `--method supermimic`: 99.5 %, 7.927 |
| | time to the target, not engineered | `--method supertrack --lr 8e-4`: 99 % open in 35.5 min, the runs ending at 91.1 % | `--method supermimic`: 13.1 min, ending at 99.5 % |
| **Adroit Pen, Hammer, Relocate** (`train_adroit`; contributed runs on an L40S, not re-verified on an A100) | most accurate, Pen | `--method supertrack`: native final success 96.7 %, normalized tracking RMSE 0.0519 | `--method supermimic`: 79.4 %, 0.2380 |
| | most accurate, Hammer | `--method supertrack`: 100.0 %, 0.0485 | `--method supermimic --nail-tracking-std .001`: 73.0 %, 0.0762 |
| | most accurate, Relocate | `--method supertrack`: 100.0 %, 0.0508 | `--method supermimic`: 100.0 %, 0.2059 |
| **Manipulation**, smooth targets, one demonstration (`train_robomimic`, add `--task`) | most accurate, and time to the target | `robomimic-supertrack`: object 0.25 / 0.86 / 2.05 mm at a success of 100 / 100 / 100 % (Lift / Square / Transport); the target in 1.03 / 2.12 / 7.90 min (A100 40GB SXM4) | `robomimic-supermimic`: 0.58 / 1.97 / 2.68 mm at 100 / 100 / 99.9 %; 1.11 / 4.53 / 21.93 min |
| **Bimanual manipulation**, one demonstration (`train_robomimic`, add `--task aloha_transfer_cube` or `aloha_insertion`) | most accurate, trained until settled (12,000 iterations and on, the cap 48,000) | `aloha-supertrack`: object 1.54 / 5.42 mm at a success of 100 / 0 % (Transfer Cube / Insertion; seeds 0-2, A100 80GB SXM4; 3 and 3 of 3 runs settled) | `aloha-supermimic`: 9.02 / 10.4 mm at 67.3 / 0.4 % (2 and 3 of 3 runs settled) |
| **Stick insect**, smooth targets, clips 0-9 (`train_animal`) | most accurate | `stick-supertrack`: bodies 0.256 mm, held-out clips 0.552 mm, no episode ended (seeds 13-15, A100 40GB SXM4) | `stick-supermimic`: 0.283 mm, held-out 0.644 mm with 3.3 % ended |
| **Wuji piano** (`benchmarks/wuji_piano/run.sh`) | most accurate, horizon 3 | `supertrack --horizon 3 --st-reg 0.01`: Eden F1 0.903 (A100 40GB) | `supermimic --horizon 3 --gamma 0.95 --bptt-decay 0.95`: 0.833 |
| | horizon 8 | `supertrack --horizon 8 --st-imag-noise 0.1 --st-reg 0.01`: 0.801 | `supermimic --horizon 8 --gamma 0.95 --bptt-decay 0.95 --critic-epochs 10`: 0.820 |
| **H1**, 34 LAFAN1 clips (`train_humanoid`; contributed runs on an H200, not re-verified on an A100) | 16,000 iterations | `h1-supertrack`: return 0.929, success 0.969, MPJPE about the pelvis 16.0 mm; 42.8 min (H200) | `h1-supermimic`: 0.929, 0.975, 22.9 mm; 47.8 min |

What the experiments showed (details under [Ablations](#-ablations) and [Training speed](#training-speed)):

| | more accurate or robust (LAFAN1) | shorter time to return 0.82 |
|---|---|---|
| **SuperTrack** | the failure penalty with the balance weights, the task penalties and the world-space root terms: return 0.53 → 0.83, MPJPE 96 → 20 mm | a failure-penalty weight of 1 instead of 5, a world-model learning rate of 2e-3, a policy batch of 2048, the goal table |
| **SuperMimic** | narrower reward kernels (×0.7): lower MPJPE; simulator action noise 0.3 and imagination kicks: fewer clips failed under pushes; without the critic, all 40 clips fail | imagination kicks of 0.15, a policy average of 0.99, a world-model learning rate of 1.5e-3, a foot-contact reward of 0.15, the goal table, one policy update of half the batch, the goals encoded once per rollout with the lean options |
| **Both** | offline, world models without LayerNorm: 16-17 % lower open-loop error | BlinkMimic's recipe (Muon, the policy average, the learning-rate ramp) and the systems options (CUDA-graphed collection and updates; on a CPU, the default updates bit for bit) |

## 🔥 News

- **[2026-12] Corrections:** the manipulation tracking reads each run at its best checkpoint up to its stop, the same for both
  algorithms, since a stop can fall on a dip of the run's evaluations
  ([what moved](benchmarks/robomimic_manipulation_tracking/results.md#results)). On Transport the success is 100.0 and 99.9 %
  (SuperTrack / SuperMimic; it was 99.9 and 89.2 %), and both algorithms' runs reach the target.
  Multi-body contact: both models now train until their validation error stops falling, under one rule and on five seeds.
  The [new numbers](docs/multibody_contact.md) are for the fixed object order and replace those at a fixed 2,000 updates.
  The rows with shuffled object order are no longer listed.
- **[2026-12] Tasks:** [human-object interaction](#human-object-interaction-hdmis-tasks): results on HDMI's 13 tasks, both
  algorithms with three training seeds each ([every seed](benchmarks/hdmi_hoi/results.md)). Success is level, 0.9984 and 0.9977
  (SuperTrack / SuperMimic). SuperTrack's configuration has the lower keypoint error on all 13 tasks, SuperMimic's reaches the
  target in fewer iterations on two. [LAFAN1 tracking](#lafan1-motion-tracking): the four accurate configurations on fresh
  seeds 12-14 ([every seed](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)). In the
  same 3 h, each RigidFormer configuration scores 0.009 below its MLP in return. Under 2 m/s pushes SuperTrack-RF fails fewer
  clips than SuperTrack's MLP (14.7 against 21.7 of 40) and is level with SuperMimic-RF. On clips not seen in training, MLP
  and RigidFormer show no significant difference for either algorithm (3 h, seeds 7-9;
  [every seed](benchmarks/g1_lafan1_tracking/results.md#unseen-motions-the-four-accurate-configurations-at-3-h)).
  [Humanoid motion tracking on MuJoCo-Warp](#humanoid-motion-tracking-on-mujoco-warp-h1): one policy on a Unitree H1 tracks
  34 LAFAN1 clips. Return and success are level, 0.929 and 0.929, 0.969 and 0.975 (SuperTrack / SuperMimic, seeds 9-11, H200).
  [Deformable interaction](docs/nedo.md): a learned inner-update optimizer (NeDO; its rigid bodies use upstream's
  experimental learned rigid optimizer) beside Newton's block-descent solver (VBD) on four base Newton scenes, and NeDO alone
  on two standalone cloth scenes (1× A100 40GB); neither solver is cheaper everywhere (passing cells differ in dt; VBD is lower
  in 18 of 24 equal-setting cells).
  On three 4,225–10,201-vertex stiff and two-layer drapes (1× A100 40GB), the lowest passing ms/frame is NeDO's
  (4.76, 13.85, 6.17 beside VBD's 11.40, 30.33, 19.15; not engineered); at equal settings VBD takes 0.57–0.91× NeDO's time.
  Neither passes the stiff 4K grasp; the stiff soft beam was not measured.
  [Multiphysics IPC](docs/libuipc.md): RigidFormer beside an MLP on four `libuipc` scenes, five arms in all (seeds 10-15,
  1× A100 40GB PCIe). At equal steps its open-loop error is lower on all five. At equal training time it is lower on the
  rods, the hand and the cloth. On the two 128-cube stacks the MLP is ahead for the first 10-20 s of training.
  [Multi-body contact & CEM MPC](docs/multibody_contact.md): RigidFormer beside a flat MLP on three MuJoCo scenes, both
  trained until their validation error stops falling (5 seeds, 1× A100 40GB SXM4). Its 32-frame error is 0.37–0.79× the
  MLP's on the 8 / 8 / 6 object scenes; on the pile 2 of 5 seeds are above the MLP. Each training step takes 4.37–4.50 times
  as long (time to the target, not engineered). Its CEM success is 36.00–66.67% (MLP 0.33–3.00%, heuristic 5.00–20.00%,
  CEM on MuJoCo 95.00–98.33%).
- **[2026-12] Speed:** [training on Steel](#ndms-beside-steel-the-g1) in MuJoCo Warp's place on LAFAN1. On its fastest
  passing setting the fast configurations reach return 0.82 after 3.9 and 3.7 min with 20.6 and 25.7 mm of error, on
  MuJoCo Warp after 4.8 and 4.1 min with 20.5 and 25.9 mm (SuperTrack / SuperMimic, seeds 0-2, A100 40GB PCIe; time to the
  target, not engineered).
- **[2026-12] Contributed** by [Dechen Gao](https://github.com/gaodechen): [NablaPO](https://github.com/sailab-ai/NablaPO)'s
  own code timed on LAFAN1, its default recipe and five speed options on an A100 80GB SXM4
  ([results](benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed)); the hand tasks for it on NablaEngine, a
  task family its unmodified trainer loads: three hands on three tasks, seeds 0-2, on a GH200 120GB
  ([results](benchmarks/xhand_tracking/results.md#nablapo-on-nablaengine)).
- **[2026-12] Contributed** by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)).
  A Panda [opens a drawer and folds a three-panel door](#drawer-and-folding-door-checks) by the handle.
  The same handle position can leave two different clearances for a probe.
- **[2026-12] Contributed** by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).
  PMM's released controller [steered by a joystick in real time on the CPU](#pmm-real-time-locomotion), in MuJoCo or in
  its own world model. No run fell.
<details>
<summary>October and November 2026</summary>

- **[2026-11] Corrections:** three fixes to the motion checks and the hand evaluation, each with a test ([what
  moved](benchmarks/xhand_tracking/results.md#corrections)). On the XHand, SuperTrack's timed configurations now exceed the
  motion check's bound on the targets' change, so SuperMimic's rows are the fastest that pass on one GPU and on three; four
  shares of the manipulation tracking move ([results](benchmarks/robomimic_manipulation_tracking/results.md#smooth-motion)).
- **[2026-11] Tasks:** [human-object interaction](#human-object-interaction-hdmis-tasks) (HDMI's 13 tasks, policies on
  12), a [muscle-actuated character](#muscle-actuated-character) (MuscleVAE's), [two G1s](#two-g1s-one-two-person-clip)
  on a two-person clip ([three training seeds](benchmarks/g1_boxing/results.md#training-seeds-0-2)),
  [hand-object tracking](#hand-object-tracking) on the XHand, the Allegro hand and the Inspire hand (with smooth position
  targets, the finger motion checked against the reference),
  [quadrotor trajectory tracking](#quadrotor-trajectory-tracking) on Race Against the Machine's flights, autonomous and piloted,
  [Adroit Door tracking](#adroit-door-tracking) and
  [Adroit Pen, Hammer and Relocate tracking](#adroit-pen-hammer-and-relocate-tracking), each from one of DAPG's demonstrations,
  [quadruped motion tracking](#quadruped-motion-tracking): a Go2 on the Labrador motion capture of Lifelike agility and play,
  [Wuji Hand piano playing](#wuji-hand-piano-playing): two hands play Eden's *Ode to Joy* with no fingering given,
  [manipulation demonstration tracking](#manipulation-demonstration-tracking): Panda arms on robomimic's human demonstrations
  (with smooth position targets, the arms' motion checked against the demonstrations),
  [animal motion tracking](#animal-motion-tracking): MIMIC-MJX's stick insect (with smooth targets; the rat and the fruit
  fly in progress).
- **[2026-11] World models:** the small RigidFormer's configurations on LAFAN1, SuperTrack-RF and SuperMimic-RF on seeds
  7-9 ([results](#-results)), with its read-out's and input features' kernels; a body-token RigidFormer on the muscle-actuated
  character, its most accurate configuration ([results](#muscle-actuated-character)); world models of MuJoCo models in
  generalized coordinates (`ndm_gym/worldmodels/mjcf.py`).
- **[2026-11] NDMs as simulators:** [throughput against physics](benchmarks/ndm_speed/results.md); SuperTrack's MLP world
  model of the G1 [against differentiable simulators](benchmarks/ndm_speed/results.md#differentiable-simulators-and-the-g1-world-models),
  its forward step 3.5-116x and its rollout gradient 2.4-183x faster (1,024-16,384 worlds, A100 40GB); the G1's world
  models [beside Steel](#ndms-beside-steel-the-g1), 16.9x and 16.1x its fastest passing setting at 4,096 worlds on an
  A100 40GB (SuperTrack's and SuperMimic's MLPs). Whether they [rank policies like the physics](#-do-learned-simulators-rank-policies-like-the-physics):
  yes without contact, and with contact only for policies close to their own training data.
- **[2026-11] NDMs in planners:** a world model scores the planner's candidates in place of the physics steps. On an
  A100, three of [RoboKit's](#ndms-in-robokits-planner) examples (G1 box carrying, G1 climbing, Go2 jumping) plan
  1.8-3.0x faster than on MuJoCo Warp, every plan passing, and [mbrl-lib's](#ndms-in-mbrl-libs-planner) cart-pole and
  pusher (PETS' settings) 20.8-20.9x and 9.9-10.5x faster, on either world model.
- **[2026-11] Training speed:** what makes training fast, measured and offered as options: a recipe and systems options
  ([BlinkMimic's](#blinkmimics-options)), multi-GPU layouts ([XMimic's](docs/algorithms/xmimic.md)) with four-GPU
  configurations of both algorithms; [time to return 0.82](#training-speed) on one and four GPUs, with
  [NablaMimic](docs/algorithms/nablamimic.md)'s own code timed beside; the hands' [speed options](#hand-object-tracking),
  1.6-1.7x the iterations per second on the Allegro hand's apple on one GPU; [two G1s](#two-g1s-one-two-person-clip) with each
  algorithm's fused kernels and a halved policy batch, return 0.88 in 3.48 and 2.70 min on one GPU and 1.63 and 1.48 min on
  three, at root-relative MPJPE 16.8 and 20.5, 16.1 and 20.6 mm (SuperTrack, SuperMimic); the
  [quadrotor's](#quadrotor-trajectory-tracking) configurations on an A100 40GB SXM4, the target in 0.32-0.38 and 0.67-0.71 min,
  position 1.89-3.06 and 3.95-5.71 mm on the autonomous flights (SuperTrack, SuperMimic).
- **[2026-11] Contributed** by [Dechen Gao](https://github.com/gaodechen): the hand-object task with SuperMimic on it;
  the Allegro and the Inspire hand, each read from its scene with no code of its own; by
  [Zhengming Yu](https://github.com/Yzmblog): quadrotor trajectory tracking on Race Against the Machine's flights; by
  [Yifan Kang](https://github.com/YIFANK): Adroit Door, Pen, Hammer and Relocate tracking with SuperTrack and SuperMimic; by
  [Jionghao Wang](https://github.com/shanemankiw): quadruped motion tracking of a Go2 on a Labrador's motion capture; by
  [Anna Mei](https://github.com/annamei1): two Wuji hands playing Eden's *Ode to Joy*; by
  [Jingdong Zhang](https://github.com/Evergreen0929): manipulation demonstration tracking on robomimic's demonstrations.
- **[2026-11] Using it:** a [leaderboard](#-leaderboard), [named configurations](#-recommended-settings) (`--config`),
  trained weights of the G1 / LAFAN1 runs on [Hugging Face](https://huggingface.co/frankzydou/ndm-gym), a library-only
  `pip` installation ([details](docs/installation.md)), a [documentation site](https://frank-zy-dou.github.io/ndm-gym/).
- **[2026-10] First release:** a benchmark covering SuperTrack and SuperMimic on G1 / LAFAN1 ([results](#-results),
  [ablations](benchmarks/g1_lafan1_tracking/ablations.md)), equivalence-tested against an unofficial SuperMimic
  reproduction; the [RigidFormer](https://frank-zy-dou.github.io/projects/RigidFormer/) world-model backbone
  (`--wm_backbone rigidformer`). SuperMimic's authors have since released their code:
  [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic).

</details>

## ✨ Features

- **Algorithms:** SuperTrack, SuperMimic ([official code](https://github.com/HybridRobotics/supermimic)) and BlinkMimic's recipe (`--algo blinkmimic`), with each change
  available separately; XMimic's multi-GPU layouts and learner changes as options (`--layout`,
  [details](docs/algorithms/xmimic.md)).
- **World models:** acceleration (SuperTrack) and increment (SuperMimic) models, each with an MLP or a
  [RigidFormer](docs/rigidformer_backbone.md) backbone, and BlinkMimic's semi-implicit MLP; world models of MuJoCo models
  in generalized coordinates (`ndm_gym/worldmodels/mjcf.py`).
- **Tasks:** motion tracking on LAFAN1 (G1); two G1s in one scene tracking a two-person clip; HDMI's 13 human-object
  interaction tasks (G1, contact forces predicted by the world model); MuscleVAE's character with 284 Hill-type muscles and
  fatigue; a floating XHand, Allegro hand or Inspire hand tracking human hand-object demonstrations; a racing quadrotor tracking
  flown trajectories of up to 21.7 m/s; the Adroit hand opening a door, turning a pen, hammering a nail and relocating a ball, each from one demonstration; a Unitree Go2 tracking a Labrador's walks, runs, jumps and play; two
  Wuji hands playing Eden's *Ode to Joy* with no fingering given; one or two Panda arms tracking robomimic's
  human demonstrations of lifting, nut assembly and a two-arm hand-over; ALOHA's two arms tracking demonstrations of ACT's
  simulated cube hand-over and peg insertion; MIMIC-MJX's stick insect tracking its recorded
  kinematics; a Unitree H1 tracking 34 LAFAN1 clips on MuJoCo-Warp; RoboKit's G1 box carrying,
  G1 climbing and Go2 jumping, and PETS' cart-pole and
  pusher, planned on world models.
- **NDMs as simulators:** throughput and open-loop accuracy against physics on HDMI's scenes, with fused Triton inference
  kernels; the G1's step and rollout gradient against differentiable simulators ([results](benchmarks/ndm_speed/results.md));
  the G1's world models beside Steel and MuJoCo Warp, on one and four GPUs, and Steel as LAFAN1's training simulator
  ([results](benchmarks/steel/results.md));
  world models inside RoboKit's and mbrl-lib's planners ([RoboKit](benchmarks/robokit_ndm/results.md),
  [mbrl-lib](benchmarks/mbrl_lib/results.md)).
- **Evaluation:** tracking errors on every clip, push robustness, held-out clips (`--clips`), side-by-side videos and an
  offline world-model benchmark.
- **Benchmarks:** on LAFAN1, tuning rounds with one budget and rule for both algorithms, and confidence intervals
  ([details](benchmarks/g1_lafan1_tracking/results.md#how-the-numbers-were-obtained)).

| | MLP world model (default) | RigidFormer world model |
|---|---|---|
| **SuperTrack** | `--algo supertrack` | **SuperTrack-RF**: `--algo supertrack --wm_backbone rigidformer` |
| **SuperMimic** | `--algo supermimic` | **SuperMimic-RF**: `--algo supermimic --wm_backbone rigidformer` |
| world-model parameters | 8.75 M (SuperTrack), 8.82 M (SuperMimic) | 0.88 M |

**How the methods relate.** All three backpropagate through the world model's imagined rollouts; the objectives differ:

- **SuperTrack:** supervised L1 tracking; no reward, no critic.
- **SuperMimic:** the imagined reward, with a critic beyond the horizon.
- **BlinkMimic** (`--algo blinkmimic`): SuperMimic's objective with InstantTrack's and its own training changes
  ([details](docs/blinkmimic.md)).

## 🔧 Installation

Linux with an NVIDIA GPU.

```bash
git clone --recursive https://github.com/Frank-ZY-Dou/ndm-gym.git && cd ndm-gym
bash scripts/setup.sh                 # Isaac Lab 3 and locked dependencies into ~/ndm_gym/venv, motions and G1 into data/
source ~/ndm_gym/venv/bin/activate    # ndm-train and ndm-eval on PATH
```

The library alone (world models, policies, algorithms; no simulator, no training):
`pip install "ndm_gym @ git+https://github.com/Frank-ZY-Dou/ndm-gym"` ([details](docs/installation.md)).

## 🚀 Getting Started

```bash
# train (scripts/run_train.sh adds a memory cap, CPU pinning and a GPU lock)
ndm-train --config lafan1-supertrack-accurate --log_dir logs/st    # 3 h; --config list: every named configuration
ndm-train --config lafan1-supermimic-accurate --log_dir logs/sm

# evaluate every checkpoint as it is written; push robustness of one checkpoint
ndm-eval --run_dir logs/st --watch
ndm-eval --run_dir logs/st --ckpt logs/st/ckpt_012000.pt --push_mag 0 1 2 --out_json push.json

# compare: curves, then side-by-side videos of recorded evaluations
python tools/plot.py logs/st logs/sm --labels SuperTrack SuperMimic --out compare.png
ndm-eval --run_dir logs/st --ckpt <ckpt> --record st.npz      # and the same for sm.npz
MUJOCO_GL=egl python tools/compare_videos.py st.npz sm.npz --labels SuperTrack SuperMimic --out videos/

# world models offline: a training and a test set from one policy, then a fit
python -m ndm_gym.wmbench.collect --ckpt logs/st/ckpt_006000.pt --out wm_train.pt --seed 0
python -m ndm_gym.wmbench.collect --ckpt logs/st/ckpt_006000.pt --out wm_test.pt --seed 1
python -m ndm_gym.wmbench.fit --algo supertrack --train wm_train.pt --test st=wm_test.pt --out wm_st.csv
```

<details>
<summary><b>Two G1s, one two-person clip</b></summary>

```bash
# InterHuman's clip retargeted to two G1s (see the tool's docstring; HoloMotion's HoloRetarget and a licensed SMPL model)
python tools/convert_interhuman.py --pkl <InterHuman>/motions/1566.pkl --smpl_model <SMPL_NEUTRAL.pkl> \
    --robot_mjcf data/g1_description/g1_29dof.xml --out data/interhuman/interhuman_1566.npz

ndm-train --algo supertrack --st_fail_w 5 --st_balance_w 4 --motions interhuman --paired \
    --motion_dir data/interhuman/interhuman_1566.npz --max_hours 3 --log_dir logs/box_st
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.3 --motions interhuman --paired \
    --motion_dir data/interhuman/interhuman_1566.npz --max_hours 3 --log_dir logs/box_sm
ndm-eval --run_dir logs/box_st --ckpt <ckpt> --motions interhuman --paired --motion_dir data/interhuman/interhuman_1566.npz --record box.npz
MUJOCO_GL=egl python tools/render.py box.npz box.mp4 --pair --seconds 11

# throughput of the two-robot scene: physics, and a RigidFormer checkpoint's world model with its inference path
python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz --mode physics --num_envs 4096 --out speed.csv
python -m ndm_gym.wmbench.speed_pair --pair data/interhuman/interhuman_1566.npz --mode ndm --wm_ckpt <ckpt> \
    --inference_copy amp --fused --rf_kernels whole --num_envs 4096 --out speed.csv
```

</details>

<details>
<summary><b>Human-object interaction (HDMI's tasks)</b></summary>

```bash
bash tools/download_hdmi.sh && python tools/convert_hdmi.py    # HDMI's clips and objects into data/hdmi/ (not redistributed)
MUJOCO_GL=egl python tools/render_hoi.py suitcase.mp4 --task move_suitcase    # a reference clip in HDMI's look; --states: a recorded rollout

# one task (13 in ndm_gym/tasks/hdmi_tasks.py) with each algorithm's configuration (two tasks each take more options:
# benchmarks/hdmi_hoi/results.md#configurations); HDMI's PPO teacher as the model-free baseline
python -m ndm_gym.train_hoi --config hoi-supertrack --task move_suitcase --log_dir logs/hoi_st
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m ndm_gym.train_hoi --config hoi-supermimic --task move_suitcase --log_dir logs/hoi_sm
python -m ndm_gym.train_ppo_hoi --task move_suitcase --max_hours 3 --log_dir logs/hoi_ppo
# every checkpoint as it is written (the reported runs stopped at the first checkpoint with success 0.995, at most 9,000 iterations); --ckpt for one
python -m ndm_gym.evaluate_hoi --run_dir logs/hoi_st --watch

# the NDM as a simulator: transitions, an offline fit with its open-loop errors, throughput against physics
python -m ndm_gym.wmbench.collect_hoi --task move_suitcase --seed 0 --out hoi_s0.pt
python -m ndm_gym.wmbench.collect_hoi --task move_suitcase --seed 1 --out hoi_s1.pt
python -m ndm_gym.wmbench.fit_hoi --task move_suitcase --kind accel --backbone rigidformer --train hoi_s0.pt --test held=hoi_s1.pt --out fit.csv
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode physics --num_envs 4096 --out speed.csv
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode ndm --backbone mlp --kind accel --compile reduce-overhead \
    --inference_copy bf16 --fused --num_envs 4096 --out speed.csv      # the MLP's bf16 copy
python -m ndm_gym.wmbench.speed_hoi --task move_suitcase --mode ndm --backbone rigidformer --kind accel --compile reduce-overhead \
    --inference_copy amp --rf_attention token --fused --rf_kernels blocks --num_envs 4096 --out speed.csv   # the RigidFormer, fused blocks
```

</details>

<details>
<summary><b>MuscleVAE</b></summary>

```bash
bash tools/download_musclevae.sh && python tools/convert_musclevae.py   # character, muscles, motions (not redistributed)
bash tools/download_mass_meshes.sh                                      # MASS's bone meshes, for rendering

# their released tracking policy in our simulator (Newton, 120 Hz, muscle forces every substep), then a render in their look
bash tools/download_musclevae_pretrained.sh
python tools/replay_musclevae.py --out_dir replay
MUJOCO_GL=egl python tools/render_musclevae.py walk.mp4 --states replay/states_lafan_walk_0.npz --ref

# SuperTrack and SuperMimic on the character: the commands are under Results. Evaluation of a checkpoint
python tools/evaluate_muscles.py --ckpt logs/<run>/last.pt

# transitions for a muscle NDM, and the simulator's throughput
python -m ndm_gym.wmbench.collect_muscles --out mvae/data
python -m ndm_gym.wmbench.speed_muscles --mode physics --ball_joints euler --joint_damping ode --out speed_muscles.csv
```

</details>

<details>
<summary><b>Hand-object tracking</b></summary>

```bash
pip install -e '.[hand]'                               # MuJoCo-Warp
python tools/download_hand_clips.py                    # benchmark clips into data/spider

# one clip: train (SuperTrack, then SuperMimic), evaluate beside the reference targets, render the rollout over the reference
CLIP=data/spider/processed/hrdexdb_24f/xhand/right/apple-0/0
python -m ndm_gym.train_hand --clip $CLIP --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights \
       --log_dir logs/apple_st
python -m ndm_gym.train_hand --clip $CLIP --log_dir logs/apple_sm
python -m ndm_gym.evaluate_hand --ckpt logs/apple_st/last.pt --out logs/apple_st/evaluation
python tools/render_hand.py --clip $CLIP --rollout logs/apple_st/evaluation/rollout.npz --out apple_st.mp4

# a task and seed of the benchmark (benchmarks/xhand_tracking/tasks.json): SuperTrack, then SuperMimic's defaults
benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/xhand_st --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights
benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/xhand_sm
# another hand of the task list (allegro, inspire): each algorithm's time configuration on the Allegro hand, smooth targets
ROBOT=allegro benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/allegro_st --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean
ROBOT=allegro benchmarks/xhand_tracking/run.sh apple 0 data/spider logs/allegro_sm --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4
```

</details>

<details>
<summary><b>Wuji Hand piano playing</b></summary>

```bash
pip install -e '.[hand,contacts,render]'               # MuJoCo-Warp; the render extra for the video
python benchmarks/wuji_piano/download_assets.py          # the Wuji hands and the keyboard at pinned revisions into data/wuji_piano

# seeds 0-2 of each algorithm (benchmarks/wuji_piano/run.sh passes the trainer's options), then replay seed 0 and render it
benchmarks/wuji_piano/run.sh supertrack logs/piano_st --horizon 3 --st-reg 0.01
benchmarks/wuji_piano/run.sh supermimic logs/piano_sm --horizon 3 --gamma 0.95 --bptt-decay 0.95
benchmarks/wuji_piano/run.sh replay logs/piano_replay logs/piano_st/seed0/last.pt --eval-starts 32
HANDS=data/wuji_piano/wuji-description-c2cd7f8d1ef8b6dc8cb907c17daa5a88b4442d95/hand2/hand2_beta2/body/mjcf
MUJOCO_GL=egl python benchmarks/wuji_piano/render_fur_elise.py --song ode_to_joy --background light --hand-dir $HANDS \
       --keyboard data/wuji_piano/keyboard/piano.xml --rollout logs/piano_replay/seed0/rollout.npz --out piano.mp4
```

</details>

<details>
<summary><b>Quadrotor trajectory tracking</b></summary>

```bash
pip install -e '.[hand]'                               # MuJoCo-Warp
python tools/download_drone_racing.py --set both       # Race Against the Machine's 18 autonomous and 18 piloted flights into data/drone_racing

# one flight: train (SuperTrack, then SuperMimic), evaluate beside the reference's command flown open loop, render
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supertrack-accurate --log_dir logs/ellipse_st
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supermimic-accurate --log_dir logs/ellipse_sm
python -m ndm_gym.evaluate_quadrotor --ckpt logs/ellipse_st/last.pt --out logs/ellipse_st/evaluation
MUJOCO_GL=egl python tools/render_quadrotor.py --rollout logs/ellipse_st/evaluation/rollout_flight-01a-ellipse.npz --out ellipse_st.mp4

# a task and seed of the benchmark (benchmarks/quadrotor_racing_tracking/tasks.json: ellipse, lemniscate, race_track, all)
benchmarks/quadrotor_racing_tracking/run.sh ellipse 0 logs/quad_st --config quadrotor-supertrack-accurate
# the time to the target: a fast configuration, then its checkpoints in order, the target held for 500 iterations
benchmarks/quadrotor_racing_tracking/run.sh ellipse 0 logs/quad_st_fast --config quadrotor-supertrack-fast
benchmarks/quadrotor_racing_tracking/time_to.sh logs/quad_st_fast/ellipse/seed_0 1500 500
```

</details>

<details>
<summary><b>Quadruped motion tracking</b></summary>

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
tools/download_lifelike.sh                           # the Labrador's motion capture and the Go2, at pinned commits, into data/
git clone https://github.com/Houserz/supermimic-quadruped data/third_party/supermimic-quadruped
git -C data/third_party/supermimic-quadruped checkout 46a81c2
python tools/convert_lifelike.py --quadmotion data/third_party/supermimic-quadruped/src   # 65 clips into data/lifelike_go2

# all clips: train (SuperTrack, then SuperMimic), evaluate beside the reference's targets with pushes, render a clip
python -m ndm_gym.train_quadruped --config go2-supertrack --log_dir logs/go2_st
python -m ndm_gym.train_quadruped --config go2-supermimic --log_dir logs/go2_sm
python -m ndm_gym.evaluate_quadruped --ckpt logs/go2_st/last.pt --out logs/go2_st/evaluation --push 1 2 --save_rollout
MUJOCO_GL=egl python tools/render_quadruped.py --rollout logs/go2_st/evaluation/rollout.npz --clip dog_play_002_0 --out play.webp

# a task and seed of the benchmark (benchmarks/go2_lifelike_tracking/tasks.json: all, walk, run, play)
benchmarks/go2_lifelike_tracking/run.sh all 0 logs/go2_st --config go2-supertrack
```

</details>

<details>
<summary><b>Manipulation demonstration tracking</b></summary>

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp, h5py
python tools/download_robomimic.py                   # robomimic's demonstrations and robosuite 1.5.0's assets, pinned and checked

# one demonstration: train (SuperTrack, then SuperMimic), the result checkpoint by the benchmark's rules, evaluated from
# perturbed starts beside the reference's targets, rendered
python -m ndm_gym.train_robomimic --config robomimic-supertrack --task square --log_dir logs/square_st
python -m ndm_gym.train_robomimic --config robomimic-supermimic --task square --log_dir logs/square_sm
python benchmarks/robomimic_manipulation_tracking/stop_rule.py logs/square_st     # its result_ckpt in logs/square_st/stop.json
python -m ndm_gym.evaluate_robomimic --ckpt logs/square_st/ckpt_<result>.pt --out logs/square_st/eval
MUJOCO_GL=egl python tools/render_robomimic.py --rollout logs/square_st/eval/rollout_0.npz --out square.webp --title SuperTrack

# the benchmark's runs (three tasks, both algorithms, seeds 10-12)
benchmarks/robomimic_manipulation_tracking/run_formal.sh
```

</details>

<details>
<summary><b>Bimanual demonstration tracking</b></summary>

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
# the demonstrations: ACT's scenes and its scripted policies, in an environment of its own with MuJoCo 2.3.7
python -m venv /tmp/act-mujoco && /tmp/act-mujoco/bin/pip install mujoco==2.3.7 numpy
/tmp/act-mujoco/bin/python tools/make_aloha_demos.py   # into data/aloha: 10 demonstrations per task, pinned

# one demonstration: train (SuperTrack, then SuperMimic), evaluate from perturbed starts beside the open-loop targets, render
python -m ndm_gym.train_robomimic --config aloha-supertrack --task aloha_insertion --demo 4 --log_dir logs/insertion_st
python -m ndm_gym.train_robomimic --config aloha-supermimic --task aloha_insertion --demo 4 --log_dir logs/insertion_sm
python -m ndm_gym.evaluate_robomimic --ckpt logs/insertion_st/last.pt --out logs/insertion_st/eval
MUJOCO_GL=egl python tools/render_robomimic.py --rollout logs/insertion_st/eval/rollout_4.npz --out insertion.webp --title SuperTrack

# the benchmark's runs (two tasks, both algorithms, seeds 0-2; each trained to the cap, its stop found afterwards)
benchmarks/aloha_bimanual_tracking/run_formal.sh
```

</details>

<details>
<summary><b>Animal motion tracking</b></summary>

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
python tools/download_mimic_mjx.py                   # MIMIC-MJX's clips and vnl-playground's bodies, pinned, into data/mimic_mjx

# the stick insect on clips 0-9: train to the benchmark's stop rule and read the stop checkpoint on them and on held-out
# clips (SuperTrack, then SuperMimic), check the motion against the reference, render a clip over the reference
benchmarks/mimic_mjx_animal_tracking/run.sh stick supertrack 13 logs/animals
benchmarks/mimic_mjx_animal_tracking/run.sh stick supermimic 13 logs/animals
python benchmarks/mimic_mjx_animal_tracking/motion.py logs/animals/stick_supertrack_s13
MUJOCO_GL=egl python tools/render_animal.py --rollout logs/animals/stick_supertrack_s13/final/train/rollout.npz --world 3 --out stick.webp

# the results' table from the runs of seeds 13-15
python benchmarks/mimic_mjx_animal_tracking/summarize.py logs/animals --seeds 13 14 15
```

</details>

<details>
<summary><b>Humanoid motion tracking on MuJoCo-Warp (H1)</b></summary>

```bash
pip install -e '.[hand]'                             # MuJoCo-Warp
tools/download_h1.sh                                 # LAFAN1 on the H1 and the H1's description, pinned and hash-checked, into data/

# one policy on 34 LAFAN1 clips: train (SuperTrack, then SuperMimic), evaluate with pushes, render a clip
python -m ndm_gym.train_humanoid --config h1-supertrack --log_dir logs/h1_st
python -m ndm_gym.train_humanoid --config h1-supermimic --log_dir logs/h1_sm
python -m ndm_gym.evaluate_humanoid --ckpt logs/h1_sm/last.pt --out logs/h1_sm/evaluation --num_envs 64 --push 1 2 --save_rollout
MUJOCO_GL=egl python tools/render_humanoid.py --robot h1 --rollout logs/h1_sm/evaluation/rollout.npz --clip run1_subject2 --start 59 --seconds 8 --out run.webp

# a task and seed of the benchmark (selected: the 34 clips; train: subjects 1 to 4, subject 5 held out; all: 40 clips)
benchmarks/h1_lafan1_tracking/run.sh selected 0 logs/h1_sm --config h1-supermimic
```

</details>

### Drawer and folding door checks

A fixed-base Panda pulls a passive drawer and opens and closes a guided three-panel door in MuJoCo.
Contributed by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)).

| goal | configuration | result |
| --- | --- | --- |
| hold the drawer open | scripted pull on CPU, at least 18 cm for 0.5 s | 19.50 cm at 2.26 s |
| open the door and close it again | scripted 8 s cycle on CPU | 34.08 cm peak clearance, 0.10 mm return error |

With the fingers open, both fixtures stay closed. [Reproduce the checks and measure clearance](benchmarks/folding_doors/README.md).

### PMM real-time locomotion

[PMM](https://github.com/physicalizing/PMM)'s released interactive-locomotion model steered by a joystick on the CPU, from PMM's
own code (the submodule `third_party/pmm`): its generator plans from the stick every 0.1 s, its tracking policy executes the
plan on the Geno ragdoll in MuJoCo or in its learned world model.
Contributed by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).

| goal | configuration | result |
| --- | --- | --- |
| follow the paper's three benchmark routes | PMM's ONNX export in ONNX Runtime 1.32.0 with MuJoCo 3.15.0, both on the CPU; G's noise seeds 0-2, one character per route and seed | no fall; Deliv. 85.0 %, Cover. 96.8 %, Path 19.5 cm in physics; 85.1 %, 96.7 %, 19.3 cm in the world model |
| PMM's eight joystick scripts | physics and world model, seeds 0-2 | no fall in 48 runs |

<p align="center"><img src="docs/media/pmm/realtime_hud.webp" alt="PMM's Geno character steered by held keys with its learned world model in place of a simulator: the skinned Geno beside its ragdoll, the held keys, the modules' rates and times per call, the ground force of each foot from inverse dynamics of the predicted motion" width="800"/></p>

<p align="center"><sub>The motion in the video comes from PMM's own learned world model, with no simulator. Renders of PMM's released model driving its Geno character, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

No run fell. [Commands, keyboard control, every cell and the parity with PMM's browser demo](benchmarks/pmm_locomotion/README.md);
more on its [task page](docs/tasks/pmm_locomotion.md).

```bash
pip install -e '.[pmm]' && bash benchmarks/pmm_locomotion/download.sh  # onnxruntime; third_party/pmm (not in --recursive), pinned and hash-checked
python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz
python -m benchmarks.pmm_locomotion.interactive --mode physics       # arrows steer, Page Up / Page Down change the gait
```

## 📊 Results

SuperTrack and SuperMimic share each task's simulator, data, networks and evaluation.

- **Selection:** LAFAN1's tuning rounds gave both algorithms the same budget and rule (12 runs each); its named
  configurations come from its rounds for speed. Where the two algorithms' rounds, options or trials differ, these
  sections say so: [training speed](#training-speed), [two G1s](#two-g1s-one-two-person-clip),
  [muscles](#muscle-actuated-character), [quadrotor](#quadrotor-trajectory-tracking), [Adroit door](#adroit-door-tracking),
  [Adroit pen, hammer and relocate](#adroit-pen-hammer-and-relocate-tracking), [Wuji piano](#wuji-hand-piano-playing),
  [human-object interaction](#human-object-interaction-hdmis-tasks), [NDMs as simulators](#ndms-as-simulators-hdmis-scenes),
  [RoboKit](#ndms-in-robokits-planner) and [mbrl-lib](#ndms-in-mbrl-libs-planner). The
  [fastest configurations](#training-speed) come from rounds of single changes.
- **SuperMimic** here is this library's re-implementation, written before its
  [official code](https://github.com/HybridRobotics/supermimic) was released; its numbers may differ from the authors' code.
- **World models:** MLP for tracking and training speed, apart from the RigidFormer's tracking results on LAFAN1, the two
  G1s and the muscles.
- **Not reported here:** tracking on the Go2, and the RigidFormer's time to a target return.
- **Return:** the evaluation's undiscounted reward sum over its maximum. ↑: higher is better; ↓: lower is better.

Each task below opens with its settings table and a one-line conclusion; the results follow.

### LAFAN1 motion tracking

One policy on the G1 tracks all 40 LAFAN1 clips, retargeted to the robot; training and evaluation use all 40.

| goal | configuration | result |
|---|---|---|
| lowest pose error | `--config lafan1-supertrack-accurate` | MPJPE-local 10.8 ± 0.2 mm, joint angle 2.10 ± 0.07°, return 0.899 ± 0.003 (3 h, A100 40GB SXM4, seeds 12-14); `lafan1-supermimic-accurate` 16.4 ± 0.3 mm, 2.93 ± 0.04° |
| highest return | `--config lafan1-supermimic-accurate` | return 0.913 ± 0.002, MPJPE-local 16.4 ± 0.3 mm (3 h, A100 40GB SXM4, seeds 12-14); `lafan1-supertrack-accurate` 0.899 ± 0.003 |
| lowest pose error, RigidFormer world model | `--config lafan1-supertrack-rf-accurate` | MPJPE-local 11.4 ± 0.1 mm, joint angle 2.09 ± 0.03°, return 0.890 ± 0.003 (3 h, A100 40GB SXM4, seeds 12-14); `lafan1-supermimic-rf-accurate` 17.4 ± 0.3 mm, 3.19 ± 0.01° |
| highest return, RigidFormer world model | `--config lafan1-supermimic-rf-accurate` | return 0.904 ± 0.002, MPJPE-local 17.4 ± 0.3 mm (3 h, A100 40GB SXM4, seeds 12-14); `lafan1-supertrack-rf-accurate` 0.890 ± 0.003 |
| fewest failed clips under pushes, RigidFormer world model | `--config lafan1-supermimic-rf-accurate` | 3.0 / 12.3 of 40 clips under 1 / 2 m/s pushes (3 h, A100 40GB SXM4, seeds 12-14); `lafan1-supertrack-rf-accurate` 3.3 / 14.7, level within the seeds' spread |
| fastest, one GPU | `--config lafan1-supertrack-fast` or `--config lafan1-supermimic-fast` | return 0.82 after 4.13 ± 0.18 and 3.52 ± 0.30 min on an A100 40GB SXM4, MPJPE-local there 22.4 ± 0.7 and 27.0 ± 1.0 mm (seeds 0-2) |
| fastest, four GPUs | `--config lafan1-supertrack-fast-4gpu` or `--config lafan1-supermimic-fast-4gpu`, with four GPUs visible | return 0.82 after 1.47 ± 0.05 and 1.42 ± 0.09 min on four A100 40GB SXM4, MPJPE-local there 21.9 ± 0.5 and 26.9 ± 0.4 mm (seeds 3-5) |

**In short:** SuperTrack has the lower pose error (10.8 against 16.4 mm) and SuperMimic the higher return (0.913 against
0.899), both with the MLP. With the RigidFormer the order is the same (11.4 against 17.4 mm, 0.904 against 0.890); in the
same 3 h it runs 70 and 39 % of the MLP's iterations and scores 0.009 below it in return (the table below). Under 2 m/s
pushes SuperTrack-RF fails fewer clips than SuperTrack's MLP (14.7 against 21.7 of 40) and is level with SuperMimic-RF. For
speed, the fast configurations: 4.13 and 3.52 min on one GPU, 1.47 and 1.42 min on four; where return 0.82 is first
reached, SuperTrack's MPJPE-local is lower (22.4 against 27.0 mm on one GPU, 21.9 against 26.9 mm on four).

<!-- videos:begin -->
<p align="center"><img src="docs/media/final/grid.webp" alt="SuperTrack tracking six LAFAN1 clips, with the MLP world model and with the RigidFormer" width="773"/></p>
<p align="center"><i>SuperTrack: MLP, the tuning rounds' configuration, seed 2; RigidFormer, every speed option, seed 8 (12,677 iterations).<br>3 h checkpoints on an A100; one clip per motion category, its 10 s with the most motion. Blue ghost: the reference.</i></p>
<!-- videos:end -->
<p align="center"><sub>Renders of LAFAN1 motions (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0; <a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">https://github.com/ubisoft/ubisoft-laforge-animation-dataset</a>), retargeted to the G1 (LAFAN1 Retargeting Dataset), resampled, cut to 10 s and rendered. For non-commercial illustration only; not covered by this repository's MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

The most accurate configurations with the MLP world model: seeds 12-14, 3 h on one A100 40GB SXM4 each. Each is its algorithm's configuration for the
time to return 0.82 (SuperMimic's MLP with action noise 0.1), trained 3 h with the learning rate's cosine over the 3 h
([how they were chosen](benchmarks/g1_lafan1_tracking/results.md#the-most-accurate-configurations); every seed:
[results](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)). Welch 95% intervals of
the difference, bold where they exclude 0.

| MLP world model | SuperTrack | SuperMimic | SuperTrack - SuperMimic |
|---|---|---|---|
| normalized return | 0.899 ± 0.003 | 0.913 ± 0.002 | **-0.015 [-0.020, -0.009]** |
| failed clips (of 40) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| MPJPE, root-relative (mm) | 10.8 ± 0.2 | 16.4 ± 0.3 | **-5.6 [-6.2, -5.0]** |
| joint-angle error (deg) | 2.10 ± 0.07 | 2.93 ± 0.04 | **-0.83 [-0.96, -0.70]** |
| failed clips under root pushes of 1 m/s every 2 s | 2.7 ± 0.6 | 3.0 ± 1.0 | -0.3 [-2.4, +1.7] |
| failed clips under root pushes of 2 m/s every 2 s | 21.7 ± 0.6 | 11.7 ± 1.5 | **+10.0 [+6.7, +13.3]** |
| iterations in 3 h | 63,284-63,381 | 66,912-66,946 | |

Checkpoints of these configurations' runs on seeds 7-9: [Hugging Face](https://huggingface.co/frankzydou/ndm-gym)
(`g1_lafan1_tracking/supertrack-mlp-accurate/`, `supermimic-mlp-accurate/`; non-commercial use, as LAFAN1).

The table below: the configurations selected by the tuning rounds (SuperMimic's with action noise 0.3), seeds 1-3, 3 h
on one A100 without the speed options; mean ± std over seeds, each seed the average of three standard evaluations (push
rows: one push test). H100 results and diagnostics:
[`results.md`](benchmarks/g1_lafan1_tracking/results.md). Checkpoints: [Hugging Face](https://huggingface.co/frankzydou/ndm-gym)
(`g1_lafan1_tracking/`; non-commercial use, as LAFAN1).

<!-- results:begin -->
| | SuperTrack | SuperMimic |
|---|---|---|
| normalized return | 0.832 ± 0.009 | 0.824 ± 0.013 |
| failed clips (of 40) | 0.9 ± 0.8 | 1.2 ± 1.2 |
| MPJPE, root-relative (mm) | 20.0 ± 0.7 | 28.4 ± 0.5 |
| joint-angle error (deg) | 2.32 ± 0.06 | 4.89 ± 0.03 |
| root-orientation error (rad) | 0.059 ± 0.003 | 0.051 ± 0.004 |
| body-velocity error (m/s) | 0.224 ± 0.006 | 0.203 ± 0.003 |
| failed clips under root pushes of 1 m/s every 2 s | 7.7 ± 2.3 | 1.7 ± 0.6 |
| failed clips under root pushes of 2 m/s every 2 s | 24.7 ± 1.2 | 9.3 ± 1.2 |
| iterations in 3 h | 12,670 | 13,540 |
<!-- results:end -->

RigidFormer: the small RigidFormer's configurations, 3 h each on one A100 40GB SXM4, seeds 12-14, beside the MLP's; the four
ran at once on one node ([how they were chosen](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).

| 3 h, seeds 12-14 | SuperTrack, MLP | SuperMimic, MLP | SuperTrack-RF | SuperMimic-RF |
|---|---|---|---|---|
| normalized return | 0.899 ± 0.003 | 0.913 ± 0.002 | 0.890 ± 0.003 | 0.904 ± 0.002 |
| failed clips (of 40) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| MPJPE, root-relative (mm) | 10.8 ± 0.2 | 16.4 ± 0.3 | 11.4 ± 0.1 | 17.4 ± 0.3 |
| joint-angle error (deg) | 2.10 ± 0.07 | 2.93 ± 0.04 | 2.09 ± 0.03 | 3.19 ± 0.01 |
| failed clips under root pushes of 1 m/s every 2 s | 2.7 ± 0.6 | 3.0 ± 1.0 | 3.3 ± 2.1 | 3.0 ± 1.0 |
| failed clips under root pushes of 2 m/s every 2 s | 21.7 ± 0.6 | 11.7 ± 1.5 | 14.7 ± 2.3 | 12.3 ± 2.9 |
| iterations in 3 h | 63,284-63,381 | 66,912-66,946 | 44,142-44,346 | 26,168-26,282 |

RigidFormer minus MLP (Welch 95% intervals): return -0.009 [-0.016, -0.002] (SuperTrack) and -0.009 [-0.014, -0.004]
(SuperMimic); MPJPE +0.6 mm [+0.2, +0.9] and +1.0 mm [+0.4, +1.6]. SuperTrack-RF's joint angle is level with its MLP's
(-0.01° [-0.15, +0.13]). Under 2 m/s pushes SuperTrack-RF fails fewer clips than SuperTrack's MLP: -7.0 [-12.3, -1.7] of 40.
SuperTrack-RF minus SuperMimic-RF: return -0.014 [-0.021, -0.008], MPJPE -6.0 mm [-6.6, -5.5], 2 m/s pushes +2.3 clips
[-3.7, +8.4] (level).

```bash
# the most accurate configurations: each fastest configuration (Training speed, below) trained 3 h with the learning
# rate's cosine over the 3 h; SuperMimic's MLP with action noise 0.1 in place of 0.3 (with 0.3 its return falls late)
H3="--max_hours 3 --iterations 1000000 --ckpt_every 2000 --lr_decay_hours 3"
ndm-train --config lafan1-supertrack-fast $H3                      # --config lafan1-supertrack-accurate, about 63,320 iterations in 3 h
ndm-train --config lafan1-supermimic-fast --action_noise 0.1 $H3   # --config lafan1-supermimic-accurate, about 66,930
# the RigidFormer world model: the small RigidFormer's configurations, 3 h with the cosine over the 3 h (ndm-train --config list prints them)
ndm-train --config lafan1-supertrack-rf-accurate                  # about 44,260 iterations in 3 h
ndm-train --config lafan1-supermimic-rf-accurate                  # about 26,230
```

### Training speed

Minutes to return 0.82 on LAFAN1: each algorithm's fastest configuration, MLP world model, BlinkMimic's recipe and
systems options, one run at a time on A100 40GB SXM4 GPUs, seeds 0-2 on one GPU and 3-5 on four
([per seed and phase](benchmarks/g1_lafan1_tracking/results.md#training-speed)).

- **Clock:** from iteration 50, after compilation and graph capture, to the first checkpoint whose four evaluations on
  all 40 clips average 0.82.
- **Evaluation:** every checkpoint, one per 100 iterations, after training.
- **Another training simulator:** Steel in MuJoCo Warp's place, [beside Steel](#ndms-beside-steel-the-g1).

| minutes to return 0.82 (MPJPE-local there) | SuperTrack | SuperMimic |
|---|---|---|
| one GPU (`lafan1-*-fast`) | 4.13 ± 0.18 (22.4 ± 0.7 mm) | 3.52 ± 0.30 (27.0 ± 1.0 mm) |
| four GPUs (`lafan1-*-fast-4gpu`) | 1.47 ± 0.05 (21.9 ± 0.5 mm) | 1.42 ± 0.09 (26.9 ± 0.4 mm) |

- **Error at that point:** SuperTrack's MPJPE-local is lower on one and on four GPUs (22.4 against 27.0 mm, 21.9 against
  26.9 mm); the times to 0.82 are level within the seeds' spread on both (one GPU: +0.61 [-0.01, 1.24] min, Welch 95 %).

- **One GPU:** an iteration runs collection, the world-model updates and the policy update one after another, so it
  takes their sum: 124.4 ms (SuperTrack) and 116.3 ms (SuperMimic).
- **Adopting an option that keeps the computation:** every run with it is faster per iteration than every run without,
  by more than the two arms' standard deviations together, over iterations 200-1000 and over 1000-1500.
- **Options on one GPU:** both configurations run with the lean options (`$LEAN` below). SuperTrack's took them by that
  rule in the one-GPU block of the table, which timed it with and without them beside SuperMimic's: 2.9 and 18.0 ms faster,
  against 0.2 and 6.2 ms; its time to 0.82 was level (4.13 ± 0.18 against 3.96 ± 0.03 min). In an earlier session (seeds 0-2) its iteration took
  124.5 instead of 127.4 ms with them and its time to 0.82 was 4.04 ± 0.30 against 4.30 ± 0.01 min; SuperMimic's time
  went from 4.22 ± 0.42 to 3.43 ± 0.18 min, that arm also adding the goals encoded once
  ([both blocks](benchmarks/g1_lafan1_tracking/results.md#training-speed)).
- **Four GPUs:** the three run at once on separate GPUs, each on the others' results of the previous iteration, so an
  iteration takes about as long as the slowest, the policy update: 51.0 and 51.6 ms. The forward kinematics run as two
  fused kernels there (`--fk_fused`), which meets the rule for both algorithms (0.4-0.9 ms off every iteration). On one GPU
  it meets it over iterations 200-1000 and not over 1000-1500, where the probe sweeps spread the seeds' times, so the
  one-GPU configurations do without it.

```bash
RECIPE="--pi_ema 0.995 --lr 4e-4 --wm_batches 5 --wm_mirror 0.5 --pi_opt muon --wm_opt muon --wm_only_iters 0 --pi_batch 2048 \
        --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400 --wm_hidden 1024 1024 1024"   # BlinkMimic's recipe
RESETS="--fail_reset 0.3 --bin_fix --eprobe_share 0.15 --eprobe_graph --eprobe_async 20 --eprobe_start 1000 --eprobe_every 125 \
        --eprobe_decay 0.7"   # its failure-focused and evaluation-guided resets
SYSTEMS="--fused_adam --elementwise_3x3 --combo_kernels --compile_eager --no_sync --update_graphs --graph_early --collect_graph \
         --reset_masked --ckpt_light"   # --fused_adam and --elementwise_3x3 change results, --combo_kernels and --compile_eager by rounding
LEAN="--eprobe_lean --imag_hoist --wm_presample --muon_batched --gc_freeze"   # leaner probe sweeps and the learner's options
TIMED="--iterations 6000 --ckpt_every 100"   # a checkpoint every 100 iterations
ndm-train --algo supertrack --st_fail_w 1 --st_balance_w 2 $RECIPE --st_quad_w 0.5 --wm_lr 2e-3 --goal_table --pi_encode_once \
          $RESETS $SYSTEMS $TIMED $LEAN --log_dir logs/st_fast                # --config lafan1-supertrack-fast
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.15 $RECIPE --pi_ema 0.99 \
          --pi_batch 1024 --pi_lr_mult 2 --pi_updates 1 --wm_lr 1.5e-3 --goal_table --contact_reward 0.15 --ref_contact_fix \
          --sm_residual --wm_structured $RESETS $SYSTEMS $TIMED --pi_encode_once $LEAN --log_dir logs/sm_fast   # --config lafan1-supermimic-fast
ndm-eval --run_dir logs/st_fast --group 18 --repeats 4 --graph   # after training, every checkpoint; the same for logs/sm_fast
# four GPUs, layout AWL and the fused kinematics (four GPUs visible): --config lafan1-supertrack-fast-4gpu, --config lafan1-supermimic-fast-4gpu
```

**Training through an exact simulator.** [NablaMimic](https://github.com/sailab-ai/NablaMimic) (∇Mimic) backpropagates
through a differentiable simulator, without a world model. Its authors' code, run unmodified and scored by its own
evaluation (seeds 0-2; minutes from update 50), first reaches return 0.82 after:

- 14.48 ± 4.31 min with its published configuration, on an A100 80GB SXM4;
- 18.48 ± 1.72 min with a reduced-memory configuration, on an A100 40GB SXM4, which the published one does not fit.

Its authors report 8 min on an RTX PRO 6000. On the A100 40GB SXM4 it needs about as many updates as this library's recipe (`--algo blinkmimic`; 1,500-1,750 against
1,400-1,600), but an update through the exact simulator takes 0.72 s, one through the world model 0.16 s
([why](docs/algorithms/nablamimic.md#4-its-evaluation-beside-this-librarys)). These numbers stand beside the table and
are not ranked with it: the evaluators, their simulators and the checkpoint intervals differ
([details](benchmarks/g1_lafan1_tracking/results.md#nablamimics-own-code-timed), [running it](docs/algorithms/nablamimic.md)).

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO), the same authors' library that replaces NablaMimic, runs the same
way: its authors' code unmodified, its default LAFAN1 recipe, its own evaluation. On an A100 80GB SXM4 (seeds 0-2; the
first checkpoint at the return or above, one every 250 updates) it reaches return 0.82 after 4.56 ± 1.05 min from update
50 (500-750 updates at 0.433 s), 0.866 after 8.04 ± 1.06 min on its clock (1,000-1,250 updates), and returns
0.921 ± 0.004 after the hour, no clip ending in a fall. Read as its authors read theirs (interpolated between
evaluations, on its clock), 0.866 comes after 7.37 ± 0.14 min here; they report 4.4 min (three seeds) on an RTX PRO 6000 at about
0.25 s per update. Its speed options, each alone with the same seeds and hour, reach no return level sooner than the
default beyond the seeds' spread; `learner.window.remat=true` takes 9.2 instead of 20.5 GB, its times within the seeds'
spread. These numbers stand beside the table in the same way
([details](benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed), [running it](docs/algorithms/nablapo.md)).

<details>
<summary><b>What changed the time</b></summary>

Single changes, one run each (seed 0), each against the configuration it was tried on: compare times within a row
only. ✅ shorter · ❌ longer · ➖ level. The RTX 3090 rows are development runs.

| | | change | GPU | minutes to return 0.82 |
|---|---|---|---|---|
| ✅ | SuperTrack | lower failure-penalty weight, 5 → 3 → 2 → 1 | RTX 3090 | -7% (5 → 3), 9.71 → 8.53 (3 → 2), 8.54 → 7.94 (2 → 1, with the quadratic term; 8.53 → 9.05 without it) |
| ➖ | SuperTrack | quadratic error term (`--st_quad_w 0.5`) | RTX 3090 | 8.53 → 8.54 |
| ✅ | SuperTrack | policy batch 4096 instead of 2048, in the first round (2048 again later, below) | A100 40GB | 10.44 → 8.14, to return 0.83 (the base an earlier development run) |
| ✅ | SuperTrack | balance weight 2 instead of 4 | A100 40GB SXM4 | 6.88 → 6.07 |
| ✅ | SuperTrack | world-model learning rate 1.6e-3 instead of the policy's 4e-4 | RTX 3090 | 7.94 → 7.43 |
| ✅ | SuperTrack | policy batch 2048 instead of 4096 | RTX 3090 | 7.94 → 7.59 |
| ❌ | SuperTrack | 2 or 3 policy updates per iteration | RTX 3090 | 9.71 → 11.95 and 14.14 |
| ❌ | SuperTrack | 3 world-model batches instead of 5; evaluation-guided reset sweeps every 250 iterations instead of 125 | RTX 3090 | 7.94 → 9.19; 7.94 → 8.88 |
| ❌ | SuperTrack | policy average 0.99 instead of 0.995 | A100 40GB SXM4 | 6.07 → 6.48 |
| ❌ | SuperTrack | imagination kicks of 0.15, its configuration having none | RTX 3090 | 8.53 → 10.87 |
| ✅ | SuperTrack | world-model learning rate 2.4e-3 instead of 1.6e-3 | A100 40GB PCIe | 4.97 → 4.24 |
| ✅ | SuperTrack | `--goal_table --pi_encode_once` with policy batch 2048 | A100 40GB PCIe | 4.24 → 4.05 |
| ✅ | SuperTrack | world-model learning rate 2e-3 instead of 2.4e-3 | A100 40GB PCIe | 4.05 → 3.69 |
| ❌ | SuperTrack | world-model learning rate 3e-3; policy learning rate 5e-4 | A100 40GB PCIe | 4.24 → 4.94; 4.24 → 5.05 |
| ❌ | SuperTrack | world-model learning rate 2.5e-3; 1.5e-3; policy batch 1024 | A100 40GB PCIe | 4.05 → 4.80; 3.69 → above 4.61 (both) |
| ✅ | SuperMimic | policy learning-rate multiplier 2 instead of 4 | A100 40GB SXM4 | 5.14 → 4.72 |
| ✅ | SuperMimic | imagination kicks of 0.15 instead of 0.3 | A100 40GB SXM4 | 4.72 → 4.31 |
| ❌ | SuperMimic | imagination kicks of 0.5 instead of 0.3; of 0.1 or 0.2 instead of 0.15 | A100 40GB SXM4; RTX 3090; A100 80GB | 4.72 → 5.14; 5.81 → 6.36; 4.18 → 4.93 |
| ➖ | SuperMimic | simulator action noise 0.5 instead of 0.3 | A100 40GB SXM4 | 4.72 → 4.74 |
| ❌ | SuperMimic | simulator action noise 0.2, 0.25 or 0.35 instead of 0.3 | A100 40GB SXM4; RTX 3090; RTX 3090 | 4.72 → 5.18; 5.81 → 6.32; 5.22 → 5.76 |
| ✅ | SuperMimic | policy average 0.99 instead of 0.995 | RTX 3090 | 7.13 → 6.18 |
| ✅ | SuperMimic | in the same round, not kept (the policy average was shorter): imagination kicks of 0.05 instead of 0.15; reward kernels ×0.6 instead of ×0.7 | RTX 3090 | 7.13 → 6.68; 7.13 → 6.64 |
| ❌ | SuperMimic | policy average 0.98 instead of 0.99; reward kernels ×0.6 instead of ×0.7 on the later configuration | RTX 3090 | 6.18 → 6.69; 5.22 → 6.35 |
| ➖ | SuperMimic | reward kernels ×0.8 instead of ×0.7 | A100 80GB | 4.18 → 4.18 |
| ✅ | SuperMimic | 2 policy updates of half the batch | RTX 3090 | 6.18 → 5.81 |
| ❌ | SuperMimic | 2 or 3 policy updates of the full batch | RTX 3090 | 6.18 → 8.21 and 9.28 |
| ✅ | SuperMimic | foot-contact reward 0.15 instead of 0.25 | RTX 3090 | 5.81 → 5.22 |
| ✅ | SuperMimic | world-model learning rate 1.6e-3 instead of 4e-4 | A100 80GB | 4.18 → 3.73 |
| ✅ | SuperMimic | `--goal_table` | A100 40GB PCIe | 4.34 → 3.80 |
| ✅ | SuperMimic | 1 policy update instead of 2 (half the policy samples) | A100 40GB PCIe | 3.80 → 3.69 |
| ➖ | SuperMimic | world-model learning rate 1.5e-3, policy learning rate 5e-4; world-model learning rate 2.5e-3 with 2 policy updates | A100 40GB PCIe | 3.69 → 3.62, 3.63; 3.80 → 3.81 |
| ❌ | SuperMimic | no world-model mirroring | A100 40GB PCIe | 3.69 → 4.25 |
| ❌ | SuperMimic | policy learning-rate multiplier 3; policy learning rate 5e-4; world-model learning rate 1e-3; policy batch 512 | A100 40GB PCIe | 3.62 → 4.03; 4.39; 4.51; above 4.69 |

Of the options both algorithms take, the rounds varied the simulator's action noise for SuperMimic only (four values;
SuperTrack's runs all kept 0.1), imagination kicks in five values for SuperMimic and one for SuperTrack, and the policy
average in two values and one.

</details>

**Across GPUs.** The iteration's steps (collection, world-model updates, policy update, probe sweeps) run side by side on
several GPUs (`--layout AL | AWL`, `--eprobe_gpu`; [XMimic](docs/algorithms/xmimic.md)'s layouts): 87 ms per iteration
instead of 161. With BlinkMimic's recipe, seeds 0-2, A100 40GB SXM4
([results](benchmarks/g1_lafan1_tracking/results.md#multi-gpu-layouts-and-the-learners-restructuring-timed)):

| GPUs | minutes to return 0.82 |
|---|---|
| one | 4.48 ± 0.37 |
| two | 2.89 ± 0.38 |
| three | 2.41-2.69 |
| four | 2.30-2.57; 2.30 ± 0.22 with a probe sweep every 250 iterations |

The layouts take 1.3-2.3 times the GPU-minutes. On one GPU, what carries over from XMimic's restructured learner is the
goal encoder run once per policy update, 6.6 % off an iteration.

XMimic's own code (JAX, unmodified, its evaluator; minutes from iteration 50) on the same GPUs, not ranked with this
library's times ([why it is fast](docs/algorithms/xmimic.md)):

- return 0.82 after 1.81 ± 0.13 min on four GPUs and 3.53 ± 0.15 min on one;
- its own target (no failed clip, three checkpoints in a row) after 2.44 ± 0.25 min on four, and 4.62 and 4.01 min on one
  (seeds 0 and 2; seed 1 not within its 6.2 min budget).

### Two G1s, one two-person clip

Two G1s in one scene, with robot-robot contacts, track the two sides of an InterHuman boxing clip (CC BY-NC-SA 4.0, not
redistributed). One policy controls both.

| goal | configuration | result |
|---|---|---|
| lowest pose error (root-relative) | `--config two-g1-supertrack` | root-relative MPJPE 14.1 ± 0.2 mm (MLP world model, seeds 0-2, 9,396 iterations) |
| highest return | `--config two-g1-supermimic` | return 0.9055 ± 0.0011 (MLP world model, seeds 0-2, 9,396 iterations) |
| fastest, one GPU | `--config two-g1-supertrack`, `--config two-g1-supermimic` | return 0.88 after 3.48 ± 0.49 and 2.70 ± 0.27 min; there MPJPE 80.0 / 16.8 and 96.3 / 20.5 mm, global / root-relative (MLP world model, seeds 0-3, A100 40GB SXM4) |
| fastest, three GPUs | `--config two-g1-supertrack-3gpu`, `--config two-g1-supermimic-3gpu` | return 0.88 after 1.63 ± 0.15 and 1.48 ± 0.16 min, level; there MPJPE 79.9 / 16.1 and 76.4 / 20.6 mm, global / root-relative (seeds 0-2, three A100 40GB SXM4) |

Add `--motion_dir`; GPUs below.

**In short:** SuperTrack minimizes the pose errors directly and SuperMimic maximizes the return directly; each leads on
the measure it optimizes (root-relative MPJPE 14.1 against 16.0 mm, return 0.9055 against 0.8925), and the global MPJPE is
level (46.2 against 45.3 mm). Both reach return 0.88 in about the same iterations, SuperTrack with the lower root-relative
MPJPE there (16.8 against 20.5 mm on one GPU, 16.1 against 20.6 mm on three). On one GPU SuperMimic gets there sooner (2.70
against 3.48 min): its policy update, the longest step, takes 38 against 51 ms. On three GPUs the times are level (1.63 and
1.48 min): each device's work takes about 52 ms for both ([details](benchmarks/g1_boxing/results.md#time-to-return-088)).

<p align="center"><img src="docs/media/boxing/selections_1566.webp" alt="two G1s, InterHuman clip 1566" width="800"/></p>
<p align="center"><i>SuperTrack, MLP world model, on InterHuman clip 1566: seed 0's best checkpoint (iteration 7,000); blue ghosts: the references.<br>MPJPE in this recorded evaluation: 37.6 mm in the world frame, 14.2 mm root-relative.</i><br><sub>Render of InterHuman clip 1566 (CC BY-NC-SA 4.0), retargeted to the G1; shared under that license, not the MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

- **Selection:** with the MLP, two rounds with equal run counts, from LAFAN1's tuning-round selections (SuperMimic's
  with action noise 0.3; its later 3 h configuration on LAFAN1, with 0.1, was not run on the clip). The small RigidFormer
  (SuperTrack-RF, SuperMimic-RF) in six further rounds of two runs per algorithm, from the first round's selections,
  SuperTrack-RF's with LAFAN1's SuperTrack-RF balance weight of 2 in place of the clip's 4; then three training seeds.
- **The RigidFormer pair's budget:** both train 0.5 h, in which SuperTrack-RF runs 4,373 iterations and SuperMimic-RF
  5,718: SuperMimic-RF's configuration has two world-model batches per iteration, SuperTrack-RF's five. Two batches were
  tried for SuperMimic-RF only, three for both ([each round's runs](benchmarks/g1_boxing/results.md#training-seeds-0-2)).
- **Table:** mean ± standard deviation over training seeds 0-2 of each run's best checkpoint, evaluated five times. The accuracy
  rows were measured with the policy batches of 4,096 and 2,048 and before the two configurations took the goal encoded once
  (`--goal_table --pi_encode_once`) and their fused and compiled kernels, which compute the same values up to float rounding.
  With the halved batches (2,048 and 1,024) the return at 9,396 iterations is within the seeds' spread: 0.8929 and 0.9053.
- **Speed:** SuperTrack's world-model loss runs as fused kernels (`--st_wm_fused`); SuperMimic's critic and normalizers are
  compiled and its critic step fused (`--critic_compile --compile_norms --critic_fused`). The kernels compute the same values up
  to float rounding in a shorter iteration. Each policy batch is also halved: a shorter policy update, more iterations to 0.88
  ([why each is faster](benchmarks/g1_boxing/results.md#time-to-return-088)).
- **GPUs and budgets:** with the MLP both train 9,396 iterations: SuperTrack's seed 0 on an A100 80GB (0.5 h), its seeds 1
  and 2 on an A100 40GB SXM4, SuperMimic's seeds 0-2 on an A100 40GB SXM4 (for 0.3 h, 6,264 iterations: return 0.9042).
  The RigidFormer's seed 0 on an A100 80GB for 0.5 h, seeds 1 and 2 on an A100 40GB SXM4 to seed 0's iteration counts
  ([details](benchmarks/g1_boxing/results.md)).

| | SuperTrack | SuperMimic |
|---|---|---|
| pair success, every evaluation | 5 / 5 | 5 / 5 |
| normalized return, MLP world model | 0.8925 ± 0.0011 | 0.9055 ± 0.0011 |
| normalized return, RigidFormer | 0.8938 ± 0.0016 | 0.9038 ± 0.0010 |
| MPJPE, global / root-relative (mm), MLP world model | 46.2 ± 7.5 / 14.1 ± 0.2 | 45.3 ± 3.3 / 16.0 ± 0.7 |
| MPJPE, global / root-relative (mm), RigidFormer | 47.2 ± 5.2 / 14.7 ± 0.2 | 45.8 ± 2.5 / 17.0 ± 0.7 |
| training to return 0.88 (min), MLP world model, one GPU (seeds 0-3) / three GPUs (seeds 0-2) | 3.48 ± 0.49 / 1.63 ± 0.15 | 2.70 ± 0.27 / 1.48 ± 0.16 |
| MPJPE there, global / root-relative (mm), one GPU; three GPUs | 80.0 ± 9.5 / 16.8 ± 0.9; 79.9 ± 6.4 / 16.1 ± 0.3 | 96.3 ± 1.5 / 20.5 ± 0.4; 76.4 ± 12.7 / 20.6 ± 0.5 |

With the MLP, SuperTrack minus SuperMimic (Welch 95% intervals): return -0.0129 [-0.0154, -0.0105], global MPJPE +0.8
[-15.0, +16.7] mm, root-relative MPJPE -2.0 [-3.4, -0.5] mm. To return 0.88 on one GPU: +0.78 [0.05, 1.51] min, root-relative
MPJPE there -3.7 [-5.0, -2.4] mm; on three GPUs: +0.15 [-0.20, 0.51] min, -4.5 [-5.6, -3.5] mm.

```bash
CLIP="--motions interhuman --paired --motion_dir data/interhuman/interhuman_1566.npz"   # tools/convert_interhuman.py, under Getting started
# $RECIPE and $SYSTEMS as under Training speed
ndm-train --algo supertrack --st_fail_w 5 --st_balance_w 4 --st_com $RECIPE --goal_table --pi_encode_once $SYSTEMS $CLIP --st_wm_fused \
          --iterations 9396 --ckpt_every 1000 --log_dir logs/box_st                                       # --config two-g1-supertrack
ndm-train --algo supermimic --reward_std_scale 0.7 --action_noise 0.3 --imag_start_perturb 0.3 $RECIPE --pi_batch 1024 --pi_lr_mult 2 \
          --contact_reward 0.25 --ref_contact_fix --sm_residual --wm_structured --goal_table --pi_encode_once $SYSTEMS $CLIP \
          --critic_compile --compile_norms --critic_fused --iterations 9396 --ckpt_every 1000 --log_dir logs/box_sm   # --config two-g1-supermimic
# three GPUs: the same with --layout AWL (CUDA_VISIBLE_DEVICES of three GPUs), --config two-g1-supertrack-3gpu or two-g1-supermimic-3gpu
# SuperTrack-RF and SuperMimic-RF: the named configurations (their options: ndm_gym/configs.py)
ndm-train --config two-g1-supertrack-rf --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/box_st_rf
ndm-train --config two-g1-supermimic-rf --motion_dir data/interhuman/interhuman_1566.npz --log_dir logs/box_sm_rf
```

At 4096 pairs on one A100 80GB the physics runs 0.31 M robot-steps per second; on their inference paths SuperTrack's MLP
runs 8.4 M (27.0x) and LAFAN1's SuperTrack-RF network (RF-S, not the small one of `two-g1-*-rf`) 1.9 M (6.0x).

### Muscle-actuated character

MuscleVAE's character with 284 Hill-type muscles and fatigue tracks three clips on the Newton simulator. MuscleVAE's
files and weights of policies trained on them are not redistributed.

| goal | configuration | result |
|---|---|---|
| most accurate | `--config muscles-supertrack-rf` (`train_muscles`) | MPJPE 34.9 ± 0.7 mm in the root frame, episodes ended 0.0004 ± 0.0008 |
| most accurate, MLP world model | `--config muscles-supertrack` | MPJPE 38.1 ± 1.0 mm, episodes ended 0.011 ± 0.005 |
| fastest | not compared yet | |

Seeds 1-3, at most 3 h on an A100 40GB PCIe.

**In short:** `muscles-supertrack-rf` for position tracking (`muscles-supertrack` with the MLP); `muscles-supermimic`
and `muscles-supermimic-rf` have the lower joint error (9.7 and 8.7 deg against 10.6 and 10.1).

<p align="center"><img src="docs/media/musclevae/policies/grid.webp" alt="SuperTrack on MuscleVAE's walk and run" width="804"/></p>
<p align="center"><i>SuperTrack (MLP world model) on MuscleVAE's walk and run: seed 1, iteration 26,000, its best seed; muscles red by activation.<br>The reference in blue. Root-frame MPJPE over the clips' episodes: 24.9 mm (walk), 46.6 mm (run).</i></p>
<p align="center"><sub>Renders of MuscleVAE's walk and run clips (LAFAN1 motions, © 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0), for non-commercial illustration only; not covered by this repository's MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

- **Selection:** four rounds of 1 h runs with the MLP, ranked by one rule; the selected configurations train with seeds
  1-3 for up to 3 h, stopping when the error stops falling.
- **What differs:** SuperTrack's muscle targets are offsets about the reference action, SuperMimic's are about the
  T-pose. SuperMimic's option for offsets about the reference pose (`--sm_residual`, part of its LAFAN1 MLP and two-G1
  configurations) is not implemented by `train_muscles` and was not tried here. The rounds varied the simulator's action
  noise for SuperMimic only (0.1 beside its 0.3).
- **Evaluation:** the best checkpoint with at most 10% of episodes ended, with a seed it did not train with
  ([details](benchmarks/musclevae/results.md)).

| | SuperTrack | SuperMimic |
|---|---|---|
| MPJPE, root frame (mm) | 38.1 ± 1.0 | 65.6 ± 8.1 |
| MPJPE, heading frame (mm) | 38.5 ± 1.1 | 45.7 ± 2.5 |
| episodes ended (share) | 0.011 ± 0.005 | 0.053 ± 0.014 |
| joint error (deg) | 10.6 ± 1.1 | 9.7 ± 0.4 |

How the table's configurations were reached ([tuning history](benchmarks/musclevae/results.md#tuning)):

- The second round's selections reached 74.2 ± 33.7 mm (SuperTrack) and 68.0 ± 3.5 mm (SuperMimic) in 3 h runs, with
  the default updates.
- The third round, defined after those SuperTrack runs had ended and while SuperMimic's were ending, added the systems
  options for both and selected `--wm_lr 1.6e-3` for SuperTrack.
- The fourth round selects `--wm_lr 2.5e-3` for both (at 1 h, 37.2 and 57.0 mm, against 37.6 and 60.5 mm); the table
  reports its 3 h runs.
- SuperMimic's best checkpoints come early (iterations 6,000-8,000): later ones reach 56-68 mm with 13-46% of episodes
  ended, which the rule excludes.

```bash
MUSCLE_RECIPE="--pi_ema 0.995 --lr 4e-4 --pi_opt muon --wm_opt muon --wm_only_iters 0 --pi_batch 2048 --lr_decay_len 300 \
               --lr_decay_by 1400 --wm_hidden 1024 1024 1024"   # BlinkMimic's recipe, the parts muscle training implements
MUSCLE_SYS="--no_sync --fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light"   # --fused_adam changes results
python -m ndm_gym.train_muscles --algo supertrack --st_fail_w 5 --st_balance_w 4 $MUSCLE_RECIPE $MUSCLE_SYS --wm_batches 8 --pi_lr_mult 4 \
       --wm_lr 2.5e-3 --iterations 1000000 --last_every_min 10 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_st_s1    # seeds 1-3
python -m ndm_gym.train_muscles --algo supermimic --reward_std_scale 0.5 --action_noise 0.3 --imag_start_perturb 0.3 $MUSCLE_RECIPE \
       $MUSCLE_SYS --wm_batches 5 --pi_lr_mult 2 --wm_lr 2.5e-3 --iterations 1000000 --last_every_min 10 --max_hours 3 --ckpt_every 2000 \
       --seed 1 --log_dir logs/mus_sm_s1
```

RigidFormer: a token per body, width 128, 2 blocks, 4 heads, from nine rounds of 1 h runs ranked by the same rule; seeds 1-3, up to 3 h
([details and tuning history](benchmarks/musclevae/results.md#rigidformer-world-model)).

| | SuperTrack-RF | SuperMimic-RF |
|---|---|---|
| MPJPE, root frame (mm) | 34.9 ± 0.7 | 60.2 ± 2.0 |
| MPJPE, heading frame (mm) | 35.1 ± 0.7 | 38.5 ± 3.4 |
| episodes ended (share) | 0.0004 ± 0.0008 | 0.009 ± 0.014 |
| joint error (deg) | 10.1 ± 0.3 | 8.7 ± 0.4 |

With the RigidFormer, root-frame MPJPE is 3.2 mm lower for SuperTrack (RigidFormer minus MLP, Welch 95% interval
[-5.2, -1.2]) and 5.4 mm lower for SuperMimic ([-24.1, 13.3], which includes 0). The RigidFormer runs trained to the 3 h
cap, the MLP runs stopped by their progress rule after 0.9-2.0 h, and the RigidFormer had nine tuning rounds to the MLP's
four ([details](benchmarks/musclevae/results.md#the-rigidformer-against-the-mlp)).

```bash
MUSCLE_RF="--pi_ema 0.995 --lr 4e-4 --pi_opt muon --wm_only_iters 0 --pi_batch 2048 --lr_decay_len 300 --lr_decay_by 1400 --wm_backbone rigidformer \
           --rf_muscle_tokens body --rf_dim 128 --rf_layers 2 --rf_heads 4 --rf_registers 9 --rf_fused_train --rf_fused_features"   # the recipe, the RigidFormer in place of its --wm_hidden
# $MUSCLE_SYS as above; Muon on the world model (--wm_opt muon) is SuperTrack-RF's selection, SuperMimic-RF's keeps Adam
python -m ndm_gym.train_muscles --algo supertrack --st_fail_w 5 --st_balance_w 4 $MUSCLE_RF --wm_opt muon $MUSCLE_SYS --wm_batches 5 --pi_lr_mult 4 \
       --wm_lr 5e-3 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_st_rf_s1    # seeds 1-3
python -m ndm_gym.train_muscles --algo supermimic --reward_std_scale 0.5 --action_noise 0.3 --imag_start_perturb 0.3 $MUSCLE_RF \
       $MUSCLE_SYS --wm_batches 8 --pi_lr_mult 2 --wm_lr 5e-3 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_sm_rf_s1
```

### Hand-object tracking

A floating hand tracks human grasp-and-lift demonstrations on MuJoCo-Warp: the XHand, the Allegro hand and the Inspire
hand, each on an apple, a spray bottle and a can. The reference is [SPIDER](https://github.com/facebookresearch/spider)'s
kinematic retarget of the captured hand and of the object's pose. Contributed by
[Dechen Gao](https://github.com/gaodechen) ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
[#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
[#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18), [#23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)): the task with SuperMimic, three hands and eight tasks, one of
them with two hands, the five more tasks' results, and the task for NablaPO on NablaEngine.

| hand | goal | configuration (`train_hand`, add `--clip`) | result: apple / spray bottle / can |
|---|---|---|---|
| Inspire | most accurate | `--config hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25 --iterations 20000` | object 2.5 / 1.4 / 2.8 mm at 99.9-100 %; `hand-supermimic-accurate` with [HOI's optimizer options](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty), `--target_rate_w 12.5 --noise_free_frac 0.25`, 4.9 / 2.9 / 3.6 mm at 100 % |
| | fastest, one GPU | `--config hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25` with the speed options | 0.9 / 0.8 / 1.5 min, every run, mean 1.04 min, object 2.5 mm; `hand-supermimic-accurate` with HOI's optimizer options and `--target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 0.95 --ckpt_every 200` mean 2.09 min, 3.9 mm |
| | fastest, three GPUs | `--config hand-supertrack-fast --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25` with the speed options and `--layout AWL` | 0.7 / 0.5 / 0.8 min, every run, mean 0.68 min, object 2.5 mm; `hand-supermimic-fast --lr 2e-4 --action_noise 0.2 --target_rate_w 12.5 --noise_free_frac 0.25 --bptt_decay 1` mean 1.40 min, 3.7 mm |
| Allegro | most accurate | `--config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000` | object 2.6 / 1.5 / 2.6 mm at 99.6-100 %; `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000` 3.7 / 3.3 / 3.7 mm at 99.7-100 % |
| | fastest, one GPU | `--config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4` with the speed options | 1.0 / 0.9 / 1.2 min, every run, mean 1.02 min, object 3.3 mm; `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean` mean 1.72 min with the lower object error, 2.0 mm |
| | fastest, three GPUs | `--config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4` with the speed options and `--layout AWL` | 0.7 / 0.7 / 0.9 min, every run, mean 0.76 min, object 3.2 mm; `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean` mean 0.91 min with the lower object error, 2.1 mm |
| XHand, smooth targets | most accurate | `--config hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000` | object 2.9 / 1.6 / 2.3 mm at 100 %; `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000` 3.6 / 2.2 / 3.8 mm |
| | fastest, one GPU | `--config hand-supermimic-fast --wm_batches 2 --target_rate_w 4` with the speed options | 0.8 / 0.8 / 1.0 min, every run, mean 0.86 min, object 3.5 mm; `hand-supertrack-fast --st_cost_mean --target_rate_w 4` mean 0.93 min, 2.5 mm, outside the motion check (2.01 times) |
| | fastest, three GPUs | `--config hand-supermimic-fast --wm_batches 2 --target_rate_w 4` with the speed options and `--layout AWL` | 0.6 / 0.7 / 0.8 min, every run, mean 0.69 min, object 3.4 mm; `hand-supertrack-fast --st_cost_mean --target_rate_w 4` mean 0.62 min, 2.2 mm, outside the motion check (2.03 times) |

Means over the training seeds (XHand and its time rows 0-2, Allegro 0-2 and 17-19 and its time rows 32-34, Inspire 20-22 and its
time rows 0-2) on A100 40GB GPUs, each timed run alone on its GPU or its three GPUs. Object: position error over 256 perturbed
starts once converged, at the first checkpoint from 6,000 iterations on (every 1,000) with a success of at least 0.99 and an
object error less than 3 % better than 2,000 iterations earlier, both read on 64 other starts, at most 20,000 iterations (the
runs' stops: [results](benchmarks/xhand_tracking/results.md)). Time: minutes to a success of 0.99 with the object within 10 mm,
with the speed options and a warm compile cache (a configuration's first run on a machine compiles for about 3 minutes more):
`--compile_updates --elementwise_3x3 --combo_kernels --wm_palm_fk --compile_collect --autotune_gemm`, SuperMimic also
`--sm_reuse_input`, SuperTrack also `--st_no_imag_r`; the time rows give the object error at 6,000 iterations. The table's
configuration has the lower mean over its runs among those that pass the motion check (below). On the Allegro hand and the
Inspire hand each algorithm had four candidates timed per layout, a fast configuration and its most accurate one, each with
`--bptt_decay` 1 and 0.95; its row is the fastest of the four that passes the motion check. Every row trains with smooth targets
(below). Per phase and every run: [results](benchmarks/xhand_tracking/results.md).

**In short:** SuperTrack's configurations have the lower object error on all three hands. The fingertip error is lower
with SuperTrack on four of the nine pairs of hand and clip and with SuperMimic on five; its mean rises with the penalty
for both algorithms on every hand (the smooth-targets table below). With the speed options, the lower mean time to the
target over the nine runs, among the rows that pass the motion check, is:

- XHand: SuperMimic's on one GPU and on three (0.86 and 0.69 min), the only timed rows that pass. SuperTrack's took 0.93
  and 0.62 min; its targets' change is 2.01 and 2.03 times the reference's, over the bound of 2.
- Inspire hand: SuperTrack's on one GPU (1.04 against 2.09 min) and on three (0.68 against 1.40 min).
- Allegro hand: SuperMimic's on one GPU (1.02 against 1.72 min) and on three (0.76 against 0.91 min); SuperTrack's object
  error is the lower there (2.0 against 3.3 mm and 2.1 against 3.2 mm).

<p align="center"><img src="docs/media/hand/grid.webp" alt="The XHand, the Allegro hand and the Inspire hand tracking the apple, the spray bottle and the can with SuperTrack and SuperMimic; the Inspire hand's can and SuperTrack's XHand apple are empty" width="100%"/></p>
<p align="center"><i>Three hands on the apple, the spray bottle and the can, with SuperTrack and with SuperMimic, trained with smooth targets (half speed, the reference in blue).<br>From the unperturbed start, a tile holding its last frame; the Inspire hand's can and SuperTrack's XHand apple have no animation (<a href="benchmarks/xhand_tracking/results.md#the-readmes-animations">which runs, and why</a>).</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retargets of HRDexDB, OakInk and DexYCB demonstrations, with their object meshes and SPIDER's models of the XHand, the Allegro hand and the Inspire hand, for non-commercial illustration only; not covered by this repository's MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

**Smooth targets.** A policy's action is an offset about the next reference pose. Nothing in SuperTrack's loss, and only a
weak term in SuperMimic's reward (0.05 times the actions' mean squared change), tied one step's offset to the next, so the
fingers' position targets could jump back and forth at every control step. The target-rate penalty (`--target_rate_w`) charges
each step's change of the policy's offsets, each joint's over its tracking kernel's width, squared: a jump costs, following the
reference does not. SuperTrack's loss takes the cost as its mean over the imagined window (`--st_cost_mean`), the scale of its
tracking terms, so that it weighs against them as in the reward. The weight is 4 on the XHand and on the Allegro hand and 12.5 on
the Inspire hand, whose reference moves its joints least per step (0.0075 rad against 0.0133 and 0.0135). On the Inspire hand a
quarter of the worlds collects without the exploration noise (`--noise_free_frac 0.25`), so that the states the policy reaches
without it are in the replay and among the imagined rollouts' starts.

| hand | | share of finger-joint velocity power above 5 Hz (reference), without → with | object error, without → with | fingertips, without → with |
|---|---|---|---|---|
| XHand | SuperTrack | 35.0 → 3.2 % (2.4) | 2.01 → 2.27 mm | 5.39 → 6.28 mm |
| | SuperMimic | 37.3 → 1.4 % (2.4) | 3.21 → 3.20 mm | 6.00 → 6.42 mm |
| Allegro | SuperTrack | 30.5 → 3.8 % (2.3) | 2.09 → 2.24 mm | 7.13 → 7.90 mm |
| | SuperMimic | 28.3 → 3.6 % (2.3) | 4.68 → 3.57 mm | 7.96 → 8.38 mm |
| Inspire | SuperTrack | 43.0 → 2.4 % (3.1) | 1.91 → 2.23 mm | 6.16 → 8.37 mm |
| | SuperMimic | 36.1 → 3.1 % (3.1) | 4.13 → 3.80 mm | 6.30 → 7.73 mm |

The share is the mean of the finger joints' shares (without: seed 0 of each clip; with: all the row's runs). Without: the same
configuration without the penalty (the Inspire hand's also without the noise-free worlds), nine runs, seeds 0-2, stopped by the
same rule. Every row of the table passes the motion check: the finger joints' share, their jerk and the targets' change per step
at most 2, 1.5 and 2 times the reference's (`tools/hand_motion_check.py`; on the Allegro and the Inspire hand the share weighted
by the joints' power, the mean of the joints' shares beside,
[results](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)). Of the
XHand's time rows SuperTrack's do not pass (its targets' change 2.01 and 2.03 times the reference's) and SuperMimic's do.

- **Hands:** the XHand; with the same code, the Allegro hand (16 finger joints, four fingers) and the Inspire hand
  (12 finger joints), from SPIDER's retargets to them, read from their scenes (`ndm_gym/robots/hands.py`)
  ([task](docs/tasks/hand.md)).
- **Runs:** 2,048 worlds on one A100 40GB, until converged for accuracy and 6,000 iterations for time; the checkpoint at the stop
  (the last one of the timed runs) plays 256 rollouts of the whole clip from perturbed starts.
- **XHand:** SuperTrack with `--lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights`, SuperMimic with its
  defaults, each chosen from its own tuning runs by the same rule ([results](benchmarks/xhand_tracking/results.md)). With
  smooth targets, each algorithm's configuration with the lowest object error among its candidates, the same rule for
  both, and the penalty ([with the penalty](benchmarks/xhand_tracking/results.md#the-xhand-with-the-target-rate-penalty)).
- **Allegro and Inspire:** each algorithm trained its two XHand configurations (fast and accurate) and the changes that a
  screen of four single changes of its own chose by the same rules ([more hands](benchmarks/xhand_tracking/results.md#more-hands));
  with smooth targets, each algorithm's configuration with the lowest object error among its candidates
  ([which](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)), the same rule for
  both, and the penalty (the Inspire hand's also with `--noise_free_frac 0.25`).

| hand, smooth targets | mean ± SD over the training seeds | apple | spray bottle | can |
|---|---|---|---|---|
| **XHand** (seeds 0-2) | success ↑, SuperTrack / SuperMimic | 100.0 / 100.0 % | 100.0 / 100.0 % | 100.0 / 100.0 % |
| | object position ↓, reference targets | 20.0 mm | 198.5 mm | 105.0 mm |
| | object position ↓, SuperTrack | 2.9 ± 0.0 mm | 1.6 ± 0.0 mm | 2.3 ± 0.1 mm |
| | object position ↓, SuperMimic | 3.6 ± 0.2 mm | 2.2 ± 0.1 mm | 3.8 ± 0.2 mm |
| | fingertips ↓, reference targets | 26.6 mm | 29.8 mm | 32.9 mm |
| | fingertips ↓, SuperTrack | 5.2 ± 0.4 mm | 6.0 ± 0.1 mm | 7.7 ± 1.0 mm |
| | fingertips ↓, SuperMimic | 6.3 ± 0.6 mm | 5.8 ± 0.1 mm | 7.2 ± 0.4 mm |
| **Allegro** (seeds 0-2 and 17-19) | success ↑, SuperTrack / SuperMimic | 100.0 / 100.0 % | 100.0 / 99.9 % | 99.6 / 99.7 % |
| | object position ↓, reference targets | 98.3 mm | 135.7 mm | 173.6 mm |
| | object position ↓, SuperTrack | 2.6 ± 0.1 mm | 1.5 ± 0.0 mm | 2.6 ± 0.4 mm |
| | object position ↓, SuperMimic | 3.7 ± 0.2 mm | 3.3 ± 0.3 mm | 3.7 ± 0.6 mm |
| | fingertips ↓, reference targets | 20.1 mm | 19.5 mm | 21.4 mm |
| | fingertips ↓, SuperTrack | 6.7 ± 0.3 mm | 9.4 ± 0.4 mm | 7.6 ± 0.3 mm |
| | fingertips ↓, SuperMimic | 9.0 ± 1.7 mm | 7.7 ± 0.2 mm | 8.4 ± 0.3 mm |
| **Inspire** (seeds 20-22) | success ↑, SuperTrack / SuperMimic | 100.0 / 100.0 % | 100.0 / 100.0 % | 99.9 / 100.0 % |
| | object position ↓, reference targets | 97.1 mm | 29.9 mm | 160.2 mm |
| | object position ↓, SuperTrack | 2.5 ± 0.0 mm | 1.4 ± 0.0 mm | 2.8 ± 0.2 mm |
| | object position ↓, SuperMimic | 4.9 ± 0.5 mm | 2.9 ± 0.4 mm | 3.6 ± 0.1 mm |
| | fingertips ↓, reference targets | 13.9 mm | 17.2 mm | 18.3 mm |
| | fingertips ↓, SuperTrack | 8.7 ± 0.6 mm | 6.0 ± 0.0 mm | 10.4 ± 0.9 mm |
| | fingertips ↓, SuperMimic | 10.8 ± 2.1 mm | 5.7 ± 0.4 mm | 6.7 ± 1.1 mm |

- **Reference targets:** the reference's joint positions as the position targets, from the policies' perturbed starts.
- **XHand:** SuperTrack `hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000`, SuperMimic
  `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, each run at its stop checkpoint.
- **Allegro:** SuperTrack `hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000`, SuperMimic
  `hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000`, each run at its stop checkpoint.
- **Inspire:** SuperTrack `hand-supertrack-fast --st_imag_noise 0.1 --target_rate_w 12.5 --st_cost_mean --noise_free_frac 0.25
  --iterations 20000`, SuperMimic `hand-supermimic-accurate --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_lr_mult 2 --lr_decay_ret 0.95 --lr_decay_by 1400 --lr_decay_len 300 --target_rate_w 12.5 --noise_free_frac 0.25`,
  each run at its stop checkpoint.

**Training through an exact simulator.** [NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO) has no hand task.
[`benchmarks/xhand_tracking/nablapo/`](benchmarks/xhand_tracking/nablapo/) adds one, `dexhand`, as a task family that its
unmodified trainer loads: this task written again for NablaEngine, whose analytic gradients of the step the trainer uses.

| goal | configuration | result |
|---|---|---|
| time to the target, not engineered | the learner of NablaPO's interaction demo with named changes, one configuration per hand ([`configs/`](benchmarks/xhand_tracking/nablapo/configs/)); seeds 0-2, one GH200 120GB | time to a success of 0.99 or more with the object within 10 mm over 256 perturbed starts, read at the first evaluation from which every later one stays at it (a run that never stays counts at its whole training time), mean of 3 seeds, apple / spray bottle / can: XHand 0.25 / 0.25 / 0.57 min; Allegro 0.27 / 0.48 / 13.80 min; Inspire† 0.57 / 0.47 / 5.26 min. First time at the target: 0.22-1.40 min in all 27 runs |

This is the time on the trainer's clock, from its first update with the evaluations outside it, not an engineered path. On
the can the target is reached early (mean 0.90 min on the Allegro hand, 1.20 min on the Inspire hand) but not held: the
Allegro hand's seeds hold it from 13.78 and 3.61 min and one never does (it ends at 98.8 %), and one Inspire seed from
13.14 min. †The Inspire hand's runs are outside the motion check (their targets change 1.76-3.27 times the reference's);
the XHand's and the Allegro hand's 18 runs pass it. The policies are trained in NablaEngine,
so the minutes stand beside the table and are not ranked with it; scored by `ndm_gym.evaluate_hand` itself on MuJoCo Warp,
which they never saw, all 27 last actors read a success of 99.6 % or more with the object within 4.8 mm
([details](benchmarks/xhand_tracking/results.md#nablapo-on-nablaengine), [the task beside this library's](docs/algorithms/nablapo.md#6-the-hand-tasks)).

**Why the speed options are fast.** About 90 % of an iteration is the GPU work of two update graphs, the world model's
and the policy's. Outside their matrix products, that time is the number of kernels, not their arithmetic. The speed
options:

- compile the updates' remaining eager parts and the collection step into fewer fused kernels (the collection's 1,130
  kernels become 347), and launch small independent kernels together;
- time cuBLAS against compiled matrix products per shape and keep the faster;
- give the world model the palm's kinematics alone, the only part of them it reads.

Results are equal up to rounding; each option is off by default ([options](docs/tasks/hand.md#systems-options)). Per
iteration on the Allegro hand's apple, without the penalty (one A100 40GB, ms):

| phase | SuperTrack | SuperTrack, speed options | SuperMimic | SuperMimic, speed options |
|---|---|---|---|---|
| collection | 9.0 | 7.8 | 10.8 | 8.3 |
| world model's updates | 42.7 | 24.7 | 42.9 | 25.2 |
| policy's update (SuperMimic's with the critic's) | 41.2 | 24.8 | 61.8 | 33.9 |
| iterations/s | 10.6 | 17.2 | 8.6 | 14.7 |

On this clip the iterations/s rise 1.6x (SuperTrack) and 1.7x (SuperMimic). The time rows with smooth targets use the speed
options ([every run](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty));
times before them, without the penalty: the [XHand](benchmarks/xhand_tracking/results.md#training-time) and the
[Allegro and Inspire hand](benchmarks/xhand_tracking/results.md#time-to-the-target-6000-iterations).

**Three GPUs** (`--layout AWL`): the collection with the simulator, the world model's updates and the policy's update
run at once, each on its own GPU and on the others' results of the previous iteration. An iteration then takes about as
long as its slowest step instead of their sum. Per phase on the Allegro hand's apple, without the penalty, three A100 40GB
(ms, the phases timed one after another):

| phase | SuperTrack | SuperMimic |
|---|---|---|
| collection | 12.3 | 13.2 |
| world model's updates | 24.9 | 26.8 |
| policy's update (SuperMimic's with the critic's) | 24.6 | 33.3 |
| exchange between the GPUs | 1.5 | 1.4 |
| iterations/s, the steps at once | 39.6 | 29.6 |

Reading the previous iteration's results changes the training, so a configuration's runs on three GPUs differ from its runs on
one ([the time rows](benchmarks/xhand_tracking/results.md#the-allegro-hand-and-the-inspire-hand-with-the-target-rate-penalty)
give each layout's).

```bash
HAND_SYSTEMS="--fused_adam --reset_masked --no_sync --compile_eager --collect_graph --update_graphs"
CLIP=data/spider/processed/hrdexdb_24f/xhand/right/apple-0/0
python -m ndm_gym.train_hand --clip $CLIP --algo supertrack --lr 4e-4 --st_fail_w 2 --st_imag_noise 0.2 --st_task_weights \
       $HAND_SYSTEMS --seed 0 --log_dir logs/xhand_tracking/apple_st_s0      # seeds 0-2
python -m ndm_gym.train_hand --clip $CLIP $HAND_SYSTEMS --seed 0 --log_dir logs/xhand_tracking/apple_sm_s0   # seeds 0-2
# the XHand with smooth targets, each algorithm's most accurate configuration; the reported runs stopped once converged,
# at 6,000-11,000 iterations (each run's on the results page; --iterations that many stops there)
python -m ndm_gym.train_hand --config hand-supertrack-fast --target_rate_w 4 --st_cost_mean --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/xhand_smooth/apple_st_s0   # seeds 0-2
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/xhand_smooth/apple_sm_s0   # seeds 0-2
# the motion check of a run: its evaluation with the targets, then the measures against the reference
python -m ndm_gym.evaluate_hand --ckpt logs/xhand_smooth/apple_st_s0/last.pt --out logs/xhand_smooth/apple_st_s0/evaluation --save_targets
python tools/hand_motion_check.py st=logs/xhand_smooth/apple_st_s0/evaluation
# the Allegro hand: the clip's path chooses the hand; each algorithm's most accurate configuration on it (the Inspire hand's: the table above);
# the reported runs stopped once converged, at 6,000-20,000 iterations (each run's on the results page; --iterations that many stops there)
CLIP=data/spider/processed/hrdexdb_24f/allegro/right/apple-0/0
python -m ndm_gym.train_hand --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/allegro/apple_st_s0   # seeds 0-2 and 17-19
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 --iterations 20000 --clip $CLIP \
       --seed 0 --log_dir logs/allegro/apple_sm_s0   # seeds 0-2 and 17-19
# the time configurations: the speed options, SuperMimic also --sm_reuse_input, SuperTrack also --st_no_imag_r (the XHand's:
# hand-supertrack-fast --st_cost_mean --target_rate_w 4, outside the motion check, and hand-supermimic-fast --wm_batches 2
# --target_rate_w 4; the Inspire hand's: the table above); the Allegro hand's:
HAND_SPEED="--compile_updates --elementwise_3x3 --combo_kernels --wm_palm_fk --compile_collect --autotune_gemm"
python -m ndm_gym.train_hand --config hand-supertrack-fast --st_fail_w 5 --target_rate_w 4 --st_cost_mean $HAND_SPEED --st_no_imag_r \
       --clip $CLIP --seed 32 --log_dir logs/allegro/apple_st_fast_s32   # seeds 32-34
python -m ndm_gym.train_hand --config hand-supermimic-fast --action_noise 0.2 --target_rate_w 4 $HAND_SPEED --sm_reuse_input \
       --clip $CLIP --seed 32 --log_dir logs/allegro/apple_sm_fast_s32   # seeds 32-34
# three GPUs visible: the same with --layout AWL
```

**More tasks.** The mustard bottle and the mug on the three hands, stir beaker and pour tube (OakInk2's `hold` of a tube) on
the XHand, and making tea with two of each hand in one state ([the task lists](docs/tasks/hand.md)). With `ALGO`, `run.sh`
takes an algorithm's arguments for a hand and a task from [`settings.json`](benchmarks/xhand_tracking/settings.json): on the
apple, the spray bottle and the can its one-GPU time configuration of the [recommended settings](#-recommended-settings),
without the speed options; on the five more tasks each pair's reported configuration: both algorithms from each hand's
configuration of record with the target-rate penalty and one kept single change, from a tuning round of the same size for
both (four changes of options they share, four of each one's own), read on seeds other than the reported ones
([results](benchmarks/xhand_tracking/results.md#more-tasks)).

```bash
python tools/download_hand_clips.py --tasks benchmarks/xhand_tracking/two_hand_tasks.json
ALGO=supertrack ROBOT=inspire TASKS=benchmarks/xhand_tracking/two_hand_tasks.json benchmarks/xhand_tracking/run.sh tea 0   # <task id> <seed>
ALGO=supermimic ROBOT=inspire TASKS=benchmarks/xhand_tracking/two_hand_tasks.json benchmarks/xhand_tracking/run.sh tea 0
```

| goal | configuration (`train_hand`, add `--clip`) | result: of the 11 hand-task pairs |
|---|---|---|
| every seed at a success of 0.99, a run within the motion check's bounds | SuperTrack: [`settings.json`](benchmarks/xhand_tracking/settings.json)'s `supertrack` | every seed at 0.99 or more on 7; a run within the bounds on 8 |
| | SuperMimic: [`settings.json`](benchmarks/xhand_tracking/settings.json)'s `supermimic` | every seed at 0.99 or more on 8; a run within the bounds on 9 |

Training seeds 0-2, last checkpoint, 256 perturbed starts, L40S GPUs.

<p align="center"><img src="docs/media/hand/more_tasks.webp" alt="The XHand, the Allegro hand and the Inspire hand on the mustard bottle and the mug with SuperTrack and SuperMimic" width="76%"/>
<img src="docs/media/hand/tool_use.webp" alt="The XHand stirring a beaker and holding a tube with SuperTrack and SuperMimic" width="76%"/>
<img src="docs/media/hand/tea.webp" alt="Two XHands, two Allegro hands and two Inspire hands making tea with SuperTrack and SuperMimic" width="76%"/></p>
<p align="center"><i>The five more tasks with their reported configurations (half speed, the reference in blue, from the unperturbed start): per cell the run with the lowest object error among those within the motion check's bounds, or where none is, among those that succeed. Outside the bounds, though succeeding: XHand SuperTrack stir beaker; XHand SuperMimic stir beaker; Allegro SuperTrack mug; Inspire SuperTrack mug; Inspire SuperMimic mug.</i></p>
<p align="center"><sub>Renders of policies tracking SPIDER's retargets of DexYCB, OakInk2 (CC BY-SA 4.0) and GigaHands (CC BY-NC 4.0) demonstrations, with their object meshes and SPIDER's models of the three hands; the OakInk2 renders under CC BY-SA 4.0, the others for non-commercial illustration only; not covered by this repository's MIT license (see <a href="NOTICE">NOTICE</a>).</sub></p>

### Quadrotor trajectory tracking

A racing quadrotor tracks the motion-captured flights of
[Race Against the Machine](https://github.com/tii-racing/drone-racing-dataset) on MuJoCo-Warp: one rigid body of 870 g
commanded by a collective thrust and body rates at 100 Hz, an underactuated flying base without contacts, on the dataset's
ellipse, lemniscate and seven-gate race track, each flown by its controller (the autonomous flights) and by human pilots
(the piloted flights). Contributed by [Zhengming Yu](https://github.com/Yzmblog)
([#7](https://github.com/Frank-ZY-Dou/ndm-gym/pull/7)).

| goal | configuration (`train_quadrotor`, add `--flight`) | result: ellipse / lemniscate / race track |
|---|---|---|
| most accurate | `--config quadrotor-supertrack-accurate` | position 3.06 / 1.89 / 1.98 mm on the autonomous flights, 1.11 / 0.99 / 2.75 mm on the piloted ones and 2.31 mm with one policy on all 18 autonomous flights, at a success of 100 % (seeds 0-2, A100 40GB SXM4); `quadrotor-supermimic-accurate` 5.71 / 3.95 / 4.08 mm, 4.48 / 4.00 / 6.63 mm and 4.94 mm |
| time to the target, not engineered | `--config quadrotor-supertrack-fast` | 0.38 / 0.32 / 0.36 min to a success of 0.99 within 20 mm, held for 500 iterations, every run (seeds 0-2, A100 40GB SXM4); `quadrotor-supermimic-fast` 0.71 / 0.69 / 0.67 min |

Position: the error at the last of 6,000 iterations (13.1 to 18.1 min), over 256 perturbed starts of the whole flight.
Time: the trainer's own clock at the first checkpoint (every 50 iterations, 64 perturbed starts) from which the target holds
for 500 iterations, with warm compile caches.

**In short:** SuperTrack's configurations have the lower position error on all seven tasks and the shorter time to the
target on all three flights; SuperMimic's have the lower rotation error on all seven (1.31 to 3.17 against 1.37 to 3.33 deg).

<p align="center"><img src="docs/media/quadrotor/grid.webp" alt="SuperTrack and SuperMimic on the ellipse, the lemniscate and the race track, flown by the dataset's controller and by its human pilots" width="100%"/></p>
<p align="center"><i>The three flights, autonomous and piloted (on the race track a professional pilot's, at 9 g), with SuperTrack and SuperMimic; seed 0, real time.<br>The flown reference in blue, the gates where the motion capture placed them, the drone's trail in orange (<a href="docs/tasks/quadrotor.md">single animations</a>).</i></p>
<p align="center"><sub>Renders of policies tracking flights of Race Against the Machine (TII Racing; CC BY 4.0), with a model of its drone written from the paper's specification (see <a href="NOTICE">NOTICE</a>).</sub></p>

- **Why the imagined window matters:** a body rate moves the position only through the attitude and then the
  acceleration, so a correction pays off only some time later. Within the hand task's 16 steps (0.16 s here) it costs more
  rotation and velocity error than it gains: SuperTrack, which has no critic to count what follows its window, does not
  learn the task (no rollout succeeds), while SuperMimic's critic counts it and it learns (14.5 to 16.1 mm). The fast
  configurations imagine 64 steps (0.64 s), the most accurate ones 100 (1 s): at the end of 6,000 iterations 100 steps
  lower SuperTrack's error from 2.57 to 2.51 mm and SuperMimic's from 5.66 to 5.05 mm (nine runs each), at about 1.4 times
  the training time.
- **Why no policy average when time counts:** `--pi_ema 0.995` evaluates an average of the policy's weights that trails
  the trained policy by about 200 updates, so the target is met that much later: SuperTrack holds it from iteration 650-800
  with the average and from 450-500 without (0.93 against 0.48 min, nine runs each); SuperMimic with it first meets it 200
  to 250 iterations later (seed 0). At the end of 6,000 iterations it costs nothing (the two policies within 0.01 mm on
  average), and the most accurate configurations keep it.
- **Muon:** for SuperMimic it keeps the target once met: 0 of 9 runs lose it, against 5 of 9 with Adam (held from 0.86
  against 1.55 min). SuperTrack's time changes little with Adam in Muon's place (0.87 against 0.91 min, seed 0). Muon also
  lowers both algorithms' error at the end of 6,000 iterations (seed 0).
- **Why smaller batches when time counts:** an iteration is mostly the policy update through the imagined window, whose
  cost grows with the policy's batch. With batches of 1,024 SuperTrack runs 19.4 instead of 10.4 iterations/s, and
  SuperMimic with a policy batch of 2,048 10.9 instead of 7.8, each needing about as many iterations to the target
  ([each option](benchmarks/quadrotor_racing_tracking/results.md#what-each-option-does)).
- **Selection:** both algorithms were tried with the same changes (for accuracy also two options of each algorithm's own)
  and chosen by the same rule: first on seed 0, then on seeds 0-2 of the three autonomous flights. The reported runs are
  those seeds' runs. The piloted flights and all 18 flights run the chosen configurations as they are.
- **Runs:** 2,048 worlds on one A100 40GB SXM4 per run; the last checkpoint plays 256 rollouts of the whole flight from
  perturbed starts, a rollout succeeding if the position stays within 1 m of the reference. Every rollout of every run
  succeeds; the reference's feedforward command alone, open loop, leaves the reference by 1 m after 1.3 to 1.6 s
  ([results](benchmarks/quadrotor_racing_tracking/results.md#the-named-configurations-on-an-a100-40gb-sxm4),
  [task](docs/tasks/quadrotor.md)).
- **All flights, and the pilots':** one policy on all 18 autonomous flights tracks them to 2.31 ± 0.00 mm (SuperTrack)
  and 4.94 ± 0.12 mm (SuperMimic). The pilots' flights, 8 to 14 laps with a line of their own on every one (the race
  track a professional's at up to 19.3 m/s and 9 g), are tracked with the same configurations; the policy of the 18
  autonomous flights flies them without a termination, zero-shot, at 4.7 / 4.1 / 18.1 mm (SuperTrack) and 11.0 / 10.9 /
  35.7 mm (SuperMimic) ([the tables](benchmarks/quadrotor_racing_tracking/results.md#the-most-accurate-configurations)).
- **The world model as the simulator:** at 4,096 worlds on one A100 40GB SXM4, the fused step in fp32 with the network as
  one kernel runs SuperTrack's acceleration model at 74.3 M world-steps/s, 22.8x MuJoCo Warp, and SuperMimic's increment model
  at 73.7 M, 22.6x; 34.2x / 34.1x at 1,024 worlds and 11.5x at 65,536. The kernel keeps each layer's activations on the chip;
  run layer by layer, at 65,536 worlds they outgrow the GPU's 40 MB L2 cache (6.8x)
  ([results](benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)).

| | ellipse | lemniscate | race track |
|---|---|---|---|
| seeds | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |
| top speed, length | 21.7 m/s, 17.3 s | 10.0 m/s, 26.3 s | 21.2 m/s, 41.5 s |
| success ↑, SuperTrack / SuperMimic | 100.0 / 100.0 % | 100.0 / 100.0 % | 100.0 / 100.0 % |
| reference's command, open loop | in the air for 1.5 s | 1.5 s | 1.5 s |
| position ↓, SuperTrack | 3.06 ± 0.01 mm | 1.89 ± 0.01 mm | 1.98 ± 0.01 mm |
| position ↓, SuperMimic | 5.71 ± 0.15 mm | 3.95 ± 0.09 mm | 4.08 ± 0.05 mm |
| rotation ↓, SuperTrack / SuperMimic | 2.10 / 1.94 deg | 3.25 / 3.17 deg | 1.37 / 1.31 deg |
| time to a success of 0.99 within 20 mm, held ↓, SuperTrack / SuperMimic | 0.38 / 0.71 min | 0.32 / 0.69 min | 0.36 / 0.67 min |
| **piloted flight**: top speed, length | 8.3 m/s, 102.1 s | 8.3 m/s, 103.6 s | 19.3 m/s, 42.0 s |
| success ↑, SuperTrack / SuperMimic | 100.0 / 100.0 % | 100.0 / 100.0 % | 100.0 / 100.0 % |
| position ↓, SuperTrack | 1.11 ± 0.01 mm | 0.99 ± 0.00 mm | 2.75 ± 0.03 mm |
| position ↓, SuperMimic | 4.48 ± 0.04 mm | 4.00 ± 0.05 mm | 6.63 ± 0.06 mm |
| rotation ↓, SuperTrack / SuperMimic | 2.77 / 2.62 deg | 2.40 / 2.28 deg | 3.33 / 3.00 deg |
| position ↓, the autonomous flights' policy, zero-shot, SuperTrack / SuperMimic | 4.74 / 11.05 mm | 4.08 / 10.85 mm | 18.09 / 35.73 mm |

Position and rotation: the most accurate configurations; time: the fast ones. Reference's command, open loop: the same
rollouts with the reference's feedforward thrust and body rates and no policy.

```bash
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supertrack-accurate --seed 0 --log_dir logs/quad/ellipse_st_s0  # seeds 0-2
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supermimic-accurate --seed 0 --log_dir logs/quad/ellipse_sm_s0  # seeds 0-2
# the time to the target: a fast configuration, then its checkpoints in order, the target held for 500 iterations
python -m ndm_gym.train_quadrotor --flight flight-01a-ellipse --config quadrotor-supertrack-fast --seed 0 --log_dir logs/quad/ellipse_st_fast_s0
benchmarks/quadrotor_racing_tracking/time_to.sh logs/quad/ellipse_st_fast_s0 1500 500
```

### Adroit Door tracking

The 28-actuator Adroit hand opens a door by tracking one demonstration: clip 23 of
[DAPG](https://github.com/aravindr93/hand_dapg)'s door task, replayed in MuJoCo, with the scene and hand of
[Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics). The door and its latch are passive, and the
policy adds a bounded correction to the demonstration's own control at each step. Physics runs in MuJoCo on eight CPU
cores, learning on the GPU. Two settings: the demonstration's start, and the door and latch started up to 0.3 rad open
(`--door-latch-offset 0.3`). Contributed by [Yifan Kang](https://github.com/YIFANK)
([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

| goal | configuration (`python -m ndm_gym.train_door_full`) | result |
|---|---|---|
| most accurate, door and latch up to 0.3 rad open | `--method supertrack --residual-scale 0.2 --door-latch-offset 0.3` and `--method supermimic --door-latch-offset 0.3`, openings level | the door open on 99.3 ± 0.8 % and 99.5 ± 0.9 % of 256 starts, return 8.165 ± 0.054 and 7.927 ± 0.066; the demonstration's controls alone 65.2 %, 6.102 (seeds 0-2, A100 40GB) |
| time to the target, not engineered | `train_door_full --door-latch-offset 0.3` with `--method supertrack --lr 8e-4` and `--method supermimic` | 99 % open after **35.5 ± 13.6** and **13.1 ± 7.9 min** of training, ending at 91.1 ± 6.4 % and 99.5 ± 0.9 % open (seeds 0–2, A100 40GB) |
| most accurate, the demonstration's start | `--method supertrack` | return 9.018 ± 0.013, every start open; `--method supermimic` 8.934 ± 0.044, every start open; the demonstration's controls 9.035 (seeds 0-2, A100 40GB) |

Opening: the door open at the end of the clip; 256 starts, one nominal and 255 with the hand perturbed (and, with the
offset, the door and latch raised by up to 0.3 rad each); 20,000 iterations. With the door and latch started open the two
opening rates are within their seeds' spread; SuperTrack's configuration has the higher return and the lower hand error
(0.0730 and 0.0783 rad for SuperTrack and SuperMimic). Door error is lower for SuperMimic
(SuperTrack 0.1403 rad, SuperMimic 0.1320 rad).

**In short:** from the demonstration's start its controls already open every start, and training leaves the tracking
a little below them (return 9.018 and 8.934, with 9.035 for replay); with the door and latch started open, a learned correction
raises opening from 65 % to 99 % (SuperTrack 99.3 %, return 8.165; SuperMimic 99.5 %, return 7.927; 99 % open after
35.5 min with SuperTrack's `--lr 8e-4` and 13.1 min with SuperMimic, not engineered).

<p align="center"><img src="docs/media/adroit_door/policy.webp" alt="A trained SuperTrack policy opens the Adroit door, tracking the demonstration" width="640"/></p>
<p align="center"><i>SuperTrack from the demonstration's start, seed 0, at the clip's speed.</i></p>
<p align="center"><sub>The demonstration from DAPG; the scene and hand from Gymnasium-Robotics 1.3.1 (see <a href="NOTICE">NOTICE</a>).</sub></p>

- **Why a correction on the demonstration's control:** the policy starts from controls that already open the door, so
  learning only has to fix what perturbed starts break. With the door started open, SuperTrack's correction scaled by
  0.2 instead of 0.1 opened 99.8 % of the starts in its screen instead of 87.3 %; the same change lowered SuperMimic's
  from 99.0 % to 82.2 % ([the screen](benchmarks/adroit_door/results_a100.md#the-settings-screen)).
- **Why the time is not engineered:** the contributed trainer collects with MuJoCo on the CPU (about 0.1 s an iteration)
  and learns in eager fp32 (0.24-0.33 s); the times are that implementation's.
- **Why the world model simulates faster:** one batched network step stands in for five physics steps with contacts; in
  bf16 it is mostly matrix products (64 % / 66 % of the step for SuperTrack's / SuperMimic's model), the rest compiled
  elementwise kernels. At 16,384 worlds on one A100 40GB SXM4, SuperTrack's acceleration model steps 27.62 M world-steps
  per second, 69.7x MuJoCo Warp's 0.396 M and 1,629x the contributed native collector on eight CPU cores (16,962);
  SuperMimic's increment model 27.14 M (64.3x against 0.422 M; 1,600x). The two are level: at 4,096 worlds SuperMimic's
  steps 21.55 M and SuperTrack's 20.85 M, and MuJoCo Warp was timed beside each on that model's own states. The bf16
  copies stay within 2.5 % of fp32 in open-loop error (the door at 16 steps: 0.0058 / 0.0055 rad)
  ([details](benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)). MuJoCo Warp runs without no-slip
  and without multi-contact or native CCD, which it refuses with this model's margins; the CPU collector and the world
  models' training data keep no-slip.

All seeds and the screen of each algorithm's settings: [results](benchmarks/adroit_door/results_a100.md); the
contributed study on an L40S: [full results](benchmarks/adroit_door/full_results_v1.md); preparation and commands:
[task guide](docs/tasks/adroit_door.md).

### Adroit Pen, Hammer and Relocate tracking

The Adroit hand turns a pen, hammers a nail and relocates a ball (24, 26 and 30 actuators), each by tracking one of
[DAPG](https://github.com/aravindr93/hand_dapg)'s demonstrations (pen clip 1, hammer clip 3, relocate clip 0) replayed
in MuJoCo, with the scenes and hand of [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics).
The objects and the nail are passive, and the policy adds a bounded correction to the demonstration's own control at
each step, as on the [door](#adroit-door-tracking). Physics runs in MuJoCo on eight CPU cores, learning on the GPU.
Contributed by [Yifan Kang](https://github.com/YIFANK) ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11)).

| task | goal | configuration (`python -m ndm_gym.train_adroit`) | result: native final success, normalized tracking RMSE |
|---|---|---|---|
| Pen | most accurate | `--method supertrack` | 96.7 ± 1.2 %, 0.0519 ± 0.0043; `--method supermimic` 79.4 ± 28.5 %, 0.2380 ± 0.1386 (seeds 0-2, L40S) |
| Hammer | most accurate | `--method supertrack` | 100.0 ± 0.0 %, 0.0485 ± 0.0231; `--method supermimic --nail-tracking-std .001` 73.0 ± 45.0 %, 0.0762 ± 0.0155 (seeds 0-2, L40S) |
| Relocate | most accurate | `--method supertrack` | 100.0 ± 0.0 %, 0.0508 ± 0.0027; `--method supermimic` 100.0 ± 0.0 %, 0.2059 ± 0.0255 (seeds 0-2, L40S) |

Contributed runs on one L40S each, not re-verified on an A100: 20,000 iterations in 2,048 worlds, the last checkpoint on
256 starts (one nominal, 255 with the hand perturbed), mean ± standard deviation of the three seeds' means. Success:
Gymnasium-Robotics' own success test at the clip's last frame. RMSE: the tracking error in units of the reward kernels'
default widths. Most accurate: the higher success, then the lower RMSE. SuperMimic's Hammer runs train with
`--nail-tracking-std .001`, a 1 mm reward kernel on the nail in place of the default 10 mm; every other run uses the
trainer's defaults. No time row: only the last checkpoint is evaluated, so the runs give no time to a target.

**In short:** `--method supertrack` on all three tasks: the lower mean tracking error on each and the higher success on
Pen and Hammer. On Relocate every start succeeds with either, and with the demonstration's controls alone, which track
closest there (0.0316).

<p align="center"><img src="docs/media/adroit_suite/v2/grid.webp" alt="Trained Adroit Pen, Hammer and Relocate policies" width="1000"/></p>
<p align="center"><i>SuperTrack on the pen (seed 0), the hammer (seed 1) and the relocation (seed 0) at 20,000 iterations, from the nominal start, at the clips' speed.<br>Per task the run with the lowest tracking error of its six; a shorter clip holds its last frame.</i></p>
<p align="center"><sub>DAPG references and native Gymnasium-Robotics 1.3.1 scenes/assets; see <a href="NOTICE">NOTICE</a>.</sub></p>

| | Pen | Hammer | Relocate |
|---|---|---|---|
| native final success ↑, the demonstration's controls alone | 58.6 % | 51.2 % | 100.0 % |
| native final success ↑, SuperTrack | 96.7 ± 1.2 % | 100.0 ± 0.0 % | 100.0 ± 0.0 % |
| native final success ↑, SuperMimic | 79.4 ± 28.5 % | 73.0 ± 45.0 % | 100.0 ± 0.0 % |
| native final success by training seed (0, 1, 2), SuperTrack | 98.0, 95.7, 96.5 % | 100, 100, 100 % | 100, 100, 100 % |
| native final success by training seed (0, 1, 2), SuperMimic | 99.6, 46.9, 91.8 % | 21.1, 100, 98.0 % | 100, 100, 100 % |
| normalized tracking RMSE ↓, the demonstration's controls alone | 0.4024 | 0.0389 | 0.0316 |
| normalized tracking RMSE ↓, SuperTrack | 0.0519 ± 0.0043 | 0.0485 ± 0.0231 | 0.0508 ± 0.0027 |
| normalized tracking RMSE ↓, SuperMimic | 0.2380 ± 0.1386 | 0.0762 ± 0.0155 | 0.2059 ± 0.0255 |

- **One demonstration per task:** these are online tracking results on a single reference, not D4RL offline-RL scores.
- **Hammer's nail:** SuperTrack at 10 mm and SuperMimic at 1 mm give nail errors of
  0.332 ± 0.037 and 0.206 ± 0.044 mm. SuperMimic has the lower nail error.
  SuperTrack has lower errors on the other physical measures across all three tasks
  ([physical errors](benchmarks/adroit_suite/v2/results.md#physical-tracking-errors)).
- **The kernel's width** was screened for SuperMimic only: 10, 1 and 0.5 mm at 6,000 iterations on seed 3065
  gave 6.6 %, 100 % and 43.0 % success at a normalized tracking RMSE of 0.0698, 0.0978 and 0.1476
  ([the screen](benchmarks/adroit_suite/v2/README.md)). SuperTrack's runs keep 10 mm; the option would change its
  objective too, its term weights being the reciprocals of the widths.
- **Training time:** 93.7–154.9 minutes per seed for the 20,000 iterations, on one L40S and eight physical CPU cores.

See [all seeds, physical errors and limitations](benchmarks/adroit_suite/v2/results.md), [the precision experiment](benchmarks/adroit_suite/v2/README.md), [collector timings](benchmarks/adroit_suite/preflight_v1.md), and the [reproduction guide](docs/tasks/adroit_suite.md).

### Wuji Hand piano playing

Two floating Wuji Hand 2 hands play Eden's *Ode to Joy*, the melody and a held bass (19 notes, an 11.5 s episode with a
one-second lead-in), on 88 passive keys in MuJoCo Warp: 52 independent wrist and finger controls at 20 Hz, the score's
next half second as the goal, no fingering given. Both algorithms train through the task's own world model,
`PianoDynamics`: a polynomial fit of the fingertip geometry and hand-set contact constants find the keys a fingertip can
press, and two residual networks correct the actuators' motion and the keys' depths. Contributed by
[Anna Mei](https://github.com/annamei1) ([#9](https://github.com/Frank-ZY-Dou/ndm-gym/pull/9)).

| goal | configuration (`benchmarks/wuji_piano/run.sh`) | result |
|---|---|---|
| most accurate | `supertrack --horizon 3 --st-reg 0.01` | Eden F1 0.903 ± 0.015 on 256 held-out starts, 18.5 of 19 notes reached (seeds 0-2, A100 40GB); `supermimic --horizon 3 --gamma 0.95 --bptt-decay 0.95` 0.833 ± 0.079, 17.4 of 19 |

**In short:** after the same settings screen and at the same budget, SuperTrack at horizon 3 is the most accurate, Eden F1
0.903 ± 0.015 against SuperMimic's 0.833 ± 0.079 there. At horizon 8 SuperMimic's mean is the higher, 0.820 ± 0.135
against 0.801 ± 0.027. At both horizons SuperTrack's seeds lie closer together and its runs take less time (not
engineered); an earlier set of finals differs on the order at horizon 8 and on the seeds' spread (below).

<p align="center"><img src="docs/media/wuji_piano/ode.webp" alt="Two Wuji hands playing Ode to Joy on a simulated keyboard" width="640"/></p>
<p align="center"><i>SuperTrack at horizon 3, seed 0, from the nominal start: 19 of 19 notes, F1 0.921. Green: a correct press;<br>blue: a due key up; red: an extra press.</i></p>
<p align="center"><sub>The Wuji Hand 2 models are Wuji Technology's (MIT), the keyboard RoboPianist's through Eden's assets (Apache-2.0), the score Eden's (see <a href="THIRD_PARTY_NOTICES.md#wuji-hand-piano">notices</a>).</sub></p>

- **Runs:** 20 rounds of 32 worlds × 160 control steps (102,400 transitions) per seed, each run alone on one A100 40GB
  SXM4. The last checkpoint plays the whole song from 256 starts: one nominal, 255 with every control perturbed by up to
  0.20 of its scale. A run takes 7.2 and 7.7 min for SuperTrack (horizons 3 and 8) and 8.7 and 10.4 min for SuperMimic,
  at the F1 above, in the contributed implementation, not engineered for speed
  ([every seed](benchmarks/wuji_piano/results_a100.md), [the contributed study](benchmarks/wuji_piano/README.md#results)).
- **Two sets of finals:** training on the GPU does not repeat bit for bit. An earlier set with the same configurations,
  seeds, starts and GPU type gave 0.804 ± 0.140 and 0.708 ± 0.115 at horizon 3 and 0.888 ± 0.092 and 0.815 ± 0.024 at
  horizon 8 (SuperTrack, SuperMimic): SuperTrack's mean the higher at both horizons, its horizon-8 configuration the
  most accurate, SuperMimic's seeds the closer together ([both sets](benchmarks/wuji_piano/results_a100.md#results)).
- **Selection:** each algorithm got the same screen from its starting configuration: the horizon (3 or 8) and three of
  its own settings, 16 configurations at one seed, then per horizon the two best and the starting configuration at two
  more ([the screen](benchmarks/wuji_piano/results_a100.md#the-settings-screen)). SuperMimic needed a discount of 0.95 in
  place of 0.99. A step's reward is at most 1, so a return is at most 100 at 0.99 and 20 at 0.95. In the starting
  configuration (0.99, horizon 3) the critic's estimates passed that bound on all three seeds (validation F1 0.17); at
  0.95 they stayed within it in every run (0.82 with the gradient decay 0.95).
- **What the screen did not vary:** the settings both algorithms share (the weights of the loss's and the reward's
  terms, the learning rates and their schedule, the update counts, the world model's constants) come from the
  contributed study, where a pilot run of SuperTrack preceded its runs and SuperMimic's followed them; SuperMimic took them
  with the library's default discount and critic. Of the screened settings, the gradient decay, which `ndm-train` offers
  to both algorithms, is SuperMimic's alone in this trainer and is in both of its selections; the reach term's weight,
  part of both objectives, was varied for SuperTrack only and not selected.
- **As the simulator:** at 4,096 worlds the world model steps 46.2 M world-steps/s with its networks in bf16, 1,530 times
  MuJoCo Warp's 30,213 for a control step (10 physics steps of the full scene). It steps only the policy's observed state,
  192 numbers: a due key's predicted depth is off by 0.15 / 0.19 / 0.26 of its travel after 1 / 3 / 10 steps with
  SuperTrack's horizon-3 model, 0.16 / 0.19 / 0.32 with SuperMimic's, and least with SuperMimic's horizon-8 model, 0.09 /
  0.10 / 0.13
  ([speed and errors](benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator)).

```bash
benchmarks/wuji_piano/run.sh supertrack logs/piano_st --horizon 3 --st-reg 0.01                        # seeds 0-2
benchmarks/wuji_piano/run.sh supermimic logs/piano_sm --horizon 3 --gamma 0.95 --bptt-decay 0.95
```

### Quadruped motion tracking

A Unitree Go2 tracks the motion capture of a Labrador retriever from
[Lifelike agility and play](https://github.com/Tencent-RoboticsX/lifelike-agility-and-play) on MuJoCo-Warp: 12 joint
position servos at 50 Hz, a floating base with four feet, flight phases and turns. The reference is a kinematic retarget
(supermimic-quadruped's `quadmotion`) that no physics shaped, so the policy has to find the contacts. Contributed by
[Jionghao Wang](https://github.com/shanemankiw) ([#4](https://github.com/Frank-ZY-Dou/ndm-gym/pull/4),
[#14](https://github.com/Frank-ZY-Dou/ndm-gym/pull/14)).

Tracking results on this task are not reported here.

```bash
benchmarks/go2_lifelike_tracking/run.sh all 0 logs/go2_st --config go2-supertrack        # seeds 0-2; go2-supermimic
benchmarks/go2_lifelike_tracking/run.sh walk 0 logs/go2_st --config go2-supertrack-clip  # walk, run, play; go2-supermimic-clip
```

### Manipulation demonstration tracking

One Franka Panda (two for Transport) tracks a proficient human's teleoperated demonstration from
[robomimic](https://github.com/ARISE-Initiative/robomimic) (Mandlekar et al., CoRL 2021) on MuJoCo-Warp, in the scene the
demonstration was recorded in (robosuite 1.5.0): the arms' joints, the grippers and the objects, whose trajectories are the
demonstration's own. The arms' torque actuators become joint position servos within their torque limits; contact-rich
grasps with millimetre clearances, and two arms handing a hammer over. Contributed by
[Jingdong Zhang](https://github.com/Evergreen0929) ([#10](https://github.com/Frank-ZY-Dou/ndm-gym/pull/10)).

| goal | configuration (`train_robomimic`, add `--task`) | result: Lift / Square / Transport |
|---|---|---|
| most accurate | `--config robomimic-supertrack` | object position 0.25 / 0.86 / 2.05 mm at a success of 100 / 100 / 100 % (seeds 10-12, A100 40GB SXM4) |
| time to the target, not engineered | `--config robomimic-supertrack` | 1.03 / 2.12 / 7.90 min to a success of 0.99 within 10 mm, every run, at an object error of 0.58 / 5.02 / 4.69 mm there (seeds 10-12, A100 40GB SXM4) |

The accurate configurations give object errors of 0.25 / 0.86 / 2.05 mm for SuperTrack and 0.58 / 1.97 / 2.68 mm for SuperMimic.
Times to the target are 1.03 / 2.12 / 7.90 and 1.11 / 4.53 / 21.93 min. On Transport, SuperMimic has lower error at the
target (SuperTrack 4.69 mm, SuperMimic 2.73 mm). The accurate configurations reach 100 and 99.9 ± 0.2 % success.

<p align="center"><img src="docs/media/robomimic/grid.webp" alt="SuperTrack and SuperMimic tracking robomimic's Lift, Square and Transport demonstrations with Panda arms" width="100%"/></p>
<p align="center"><i>Lift, Square and Transport (4x speed): per case the run with the lowest object error among those that pass the motion check (below), from the unperturbed start.<br>The demonstration's arms and objects are the translucent blue ghost (<a href="docs/tasks/robomimic.md">the task</a>).</i></p>
<p align="center"><sub>Renders of policies tracking robomimic's demonstrations (MIT) in robosuite 1.5.0's scenes (MIT); see <a href="NOTICE">NOTICE</a>.</sub></p>

**Smooth targets.** A policy's action is an offset about the demonstration's joint position at the next frame. Nothing in
SuperTrack's loss, and only a weak term in SuperMimic's reward (0.05 times the actions' mean squared change), tied one
step's offset to the next, so the servos' position targets could jump back and forth at every 50 ms step. Without the
term the arms' jerk was 1.8 to 14.2 times the demonstration's (seeds 3, 4 and 6, both algorithms on the three tasks) and
their share of velocity power above 5 Hz 2 to 172 times. The target-rate penalty (`--target_rate_w 64`, in both
configurations) charges each step's change of the policy's targets, each actuator's over its tracking kernel's width,
squared: a jump costs, following the demonstration does not. With it the jerk is 0.37 to 1.26 times the demonstration's,
the share 0.04 to 0.80 times and the targets' change per step 1.09 to 1.22 times
([each row](benchmarks/robomimic_manipulation_tracking/results.md#smooth-motion)). On Transport, 2 and 7 % of a run's
checkpoints from 1,750 iterations to the stop reach a success of 99 % without the term (SuperTrack / SuperMimic, seeds 3, 4
and 6; means over the seeds), 83 and 28 % with it; the runs' results succeed in 97.3 ± 2.3 and 93.4 ± 5.5 % of the
rollouts without the term, 100 and 99.9 ± 0.2 % with it.
Every row passes the motion check: the arms' jerk at most 1.5 times, their share above 5 Hz (power over power) at most 2
times and the targets' change at most 2 times the demonstration's, no arm joint at a limit that the demonstration does
not reach, a held object's slip at most 1 mm per step more than in the demonstration.

- **Runs:** demonstration 0 of each task, 2,048 worlds, the solver at 20 iterations; each run stops by one rule for both
  algorithms (the object error flat within 3 % over 1,000 iterations, the success held or flat; a cap of 6,000). Its result
  is its best checkpoint up to the stop by the evaluations the stop rule reads (the highest success, then the lowest object
  error), since a stop can fall on a dip; that checkpoint plays 256 rollouts of the whole demonstration from perturbed
  starts. A rollout succeeds if it never terminates and passes robosuite's success test at the demonstration's last frame
  ([results](benchmarks/robomimic_manipulation_tracking/results.md), [task](docs/tasks/robomimic.md)).
- **Configurations:** each algorithm's from five candidates with the same kinds of change from the hand task's accurate
  presets and one weight of the smoothness term, all chosen by the same rules on other seeds: SuperTrack's preset with
  imagination noise 0, SuperMimic's with `--bptt_decay 0.95`
  ([how](benchmarks/robomimic_manipulation_tracking/results.md#configurations)).
- **Evaluation:** MuJoCo-Warp's contact order is not deterministic; two evaluations of one checkpoint differ by about 4
  points of success on Transport.
- **The world model as the simulator:** one network evaluation stands in for the 25 physics steps of the control step it
  predicts, each with its collision detection and constraint solve. At 4,096 worlds on one A100 40GB SXM4 the bf16 copies
  run 11.63 M (SuperTrack's acceleration model) and 11.06 M (SuperMimic's increment model) world-steps per second on
  Transport, 765 and 757 times MuJoCo-Warp's control step; Lift 256x / 256x, Square 725x / 736x; not engineered
  ([every count](benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator)).

| | Lift | Square | Transport |
|---|---|---|---|
| seeds | 10, 11, 12 | 10, 11, 12 | 10, 11, 12 |
| success ↑, SuperTrack / SuperMimic | 100 / 100 % | 100 / 100 % | 100 / 99.9 % |
| reference's targets, open loop: success | 0 % | 5.9 % | 0 % |
| object position ↓, SuperTrack / SuperMimic | 0.25 / 0.58 mm | 0.86 / 1.97 mm | 2.05 / 2.68 mm |
| episodes ended ↓, SuperTrack / SuperMimic | 0 / 0 % | 0 / 0 % | 0 / 0.1 % |
| checkpoints at a success of 99 % from 1,750 iterations to the stop, SuperTrack / SuperMimic | 100 / 100 % | 100 / 100 % | 83 / 28 % |
| training to the stop, SuperTrack / SuperMimic | 7.0 / 9.1 min | 15.6 / 20.0 min | 16.2 / 27.9 min |
| to the target ↓ (object error there), SuperTrack / SuperMimic | 1.03 / 1.11 min (0.58 / 2.68 mm) | 2.12 / 4.53 min (5.02 / 5.34 mm) | 7.90 / 21.93 min (4.69 / 2.73 mm) |

Every seed (10 / 11 / 12): Lift and Square, 100 % in every run of both; Transport, SuperTrack 100 % in every run and SuperMimic
100 / 100 / 99.6 %.

### Bimanual demonstration tracking

ALOHA's two ViperX 300 arms (Zhao et al., RSS 2023) track a demonstration of [ACT](https://github.com/tonyzhaozh/act)'s two
simulated tasks on MuJoCo-Warp, in ACT's scenes: the arms' joints, the grippers and the objects. The demonstrations are
generated with ACT's scripted policies, with the simulator's whole state kept. Transfer Cube: the right arm picks a cube up
and hands it to the left arm in the air. Insertion: each arm picks up one part, and the peg goes into the socket in the air
until it touches the pin inside.

| goal | configuration (`train_robomimic`) | result |
|---|---|---|
| most accurate | `--config aloha-supertrack`, `--config aloha-supermimic` | object position 1.54 / 5.42 mm and 9.02 / 10.4 mm at a success of 100 / 0 % and 67.3 / 0.4 % on Transfer Cube / Insertion, each run at the checkpoint it stops at (seeds 0-2, 256 perturbed rollouts each, A100 80GB SXM4) |
| time to the target, not engineered | the same | a success of 0.99 with the objects within 10 mm, held up to the run's stop: 10.0 ± 1.4 min / not reached, and 32.1 ± 2.2 min (2 of 3 runs) / not reached (seeds 0-2, each run alone on an A100 80GB SXM4) |

**In short:** each run trains until it has settled (below). SuperTrack's three runs on Transfer Cube settled at 12,000
iterations with every rollout succeeding (seeds 0 / 1 / 2: 100 / 100 / 100 %) and the cube within 1.2 to 1.8 mm, and
stay there: 176 / 180 / 180 of each run's 180 later checkpoints have a success within 0.05 of the stop's. SuperMimic's
seeds 0 and 1 settled at 16,600 and 18,400 iterations with 98.8 and 100 % and do not stay there (27 of 157 and 7 of 148
later checkpoints within 0.05); its seed 2 had not settled at the cap of 48,000 (3.1 %), so no comparison between the
algorithms is drawn on Transfer Cube. On Insertion, on a demonstration whose recorded targets reach ACT's reward of 4 on
MuJoCo-Warp, the six runs settled and no stopped checkpoint touches the pin (0 / 0 / 0 % and 0 / 1.2 / 0 %). Every
SuperTrack rollout reaches the reward of 3 (the peg touches the socket) with the peg and the socket within 4.1 to 7.2
mm, and none ends early; 100 / 39.5 / 0 % of SuperMimic's reach it, within 7.8 to 13.7 mm. A checkpoint's rollouts
mostly all touch the pin or none does: 5 / 47 / 0 of a SuperTrack run's 240 checkpoints meet the target, and its seed 0
run repeated on an empty kernel cache settled at a success of 100 %.

<p align="center"><img src="docs/media/aloha/grid.webp" alt="SuperTrack and SuperMimic tracking demonstrations of ACT's Transfer Cube and Insertion with ALOHA's two arms" width="100%"/></p>
<p align="center"><i>Transfer Cube and Insertion with SuperTrack and SuperMimic from the unperturbed start, the whole demonstration (in both Insertion rollouts the peg meets the socket off the table and does not touch the pin); per case, among the seeds whose unperturbed rollout plays the whole demonstration, the one with the highest success, then the lowest object error.<br>The demonstration's arms and objects are the translucent blue ghost (<a href="docs/tasks/aloha.md">the task</a>).</i></p>
<p align="center"><sub>Renders of policies tracking demonstrations of ACT's scripted policies in ACT's scenes (MIT); see <a href="NOTICE">NOTICE</a>.</sub></p>

- **Runs:** Transfer Cube's demonstration 0 and Insertion's demonstration 4 (per task the first whose recorded targets,
  replayed open loop, reach ACT's reward of 4 on MuJoCo-Warp), 2,048 worlds, the solver at 20 iterations; 12,000
  iterations with the learning rate's cosine over them for both algorithms, then on at the learning rate it ends on
  until the run has settled. The checkpoint a run stops at plays 256 rollouts of the whole demonstration from perturbed
  starts. A rollout succeeds if it never terminates and reaches ACT's reward of 4, read off the simulator's contacts
  (the cube touches the left gripper's finger and not the table; the peg touches the pin). The rollouts track one
  demonstration: the number is not ACT's success rate of an imitation policy
  ([results](benchmarks/aloha_bimanual_tracking/results.md), [task](docs/tasks/aloha.md)).
- **Configurations:** the manipulation task's algorithm options as they were before that task's own tuning
  (`aloha-supertrack` and `aloha-supermimic` keep them), with episodes of up to 500 control steps: the choice, for both
  algorithms, of one tuning round of the same four variants on demonstration 1 of each task. The 12,000 iterations are
  the choice, for both, of a second round there (12,000 or 24,000 iterations, with or without the policy's average). A
  third round, asked for in review, tried each algorithm's own option (`--st_imag_noise 0.2`, `--bptt_decay 0.95`) and
  the exploration noise (`--action_noise 0.3`) on other demonstrations than the reported ones, and left the
  configurations as they are.
- **Stopping:** a run has settled at a checkpoint if it and the four before it (one every 200 iterations) agree: their
  successes within 0.05 and their objects' errors within 1 mm or a quarter of their mean. A run stops at the first such
  checkpoint from 12,000 iterations on, and the cap is 48,000; a run that has not settled there is reported so, and no
  comparison is drawn from its case. The earlier runs (12,000 and 6,000 iterations, the last checkpoint, demonstration 0
  of both tasks) stay on the results page.

| | Transfer Cube | Insertion |
|---|---|---|
| seeds | 0, 1, 2 | 0, 1, 2 |
| success ↑, SuperTrack / SuperMimic | 100.0 / 67.3 % | 0.0 / 0.4 % |
| success per seed, SuperTrack; SuperMimic | 100 / 100 / 100 %; 98.8 / 100 / 3.1 % | 0 / 0 / 0 %; 0 / 1.2 / 0 % |
| reached ACT's reward of 3 per seed (Insertion: the peg touches the socket), SuperTrack; SuperMimic | 100 / 100 / 100 %; 100 / 100 / 48.8 % | 100 / 100 / 100 %; 100 / 39.5 / 0 % |
| runs settled, SuperTrack / SuperMimic | 3 of 3 / 2 of 3 | 3 of 3 / 3 of 3 |
| stopped at iteration, SuperTrack; SuperMimic | 12,000 / 12,000 / 12,000; 16,600 / 18,400 / 48,000 (the cap, not settled) | 13,600 / 19,000 / 12,000; 12,000 / 13,000 / 12,000 |
| open loop, success: the reference's joint positions; the demonstration's recorded targets | 0 %; 100 % | 0 %; 100 % |
| object position ↓, SuperTrack / SuperMimic | 1.54 / 9.02 mm | 5.42 / 10.4 mm |
| episodes ended ↓, SuperTrack / SuperMimic | 0 / 32.7 % | 0 / 9.4 % |
| training to the stop (min), SuperTrack / SuperMimic, each run alone on an A100 80GB SXM4 | 19.8 / 52.5 | 28.9 / 26.9 |
| to the target ↓, SuperTrack / SuperMimic | 10.0 min / 32.1 min (2 of 3 runs) | not reached / not reached |

### Animal motion tracking

MIMIC-MJX's stick insect (Zhang, Yang et al., [arXiv:2511.20532](https://arxiv.org/abs/2511.20532)) tracks ten clips of its
recorded kinematics on MuJoCo-Warp, with its body from [vnl-playground](https://github.com/talmolab/vnl-playground) at
MIMIC-MJX's solver settings and terminations: 41 torque actuators on milligram legs, six claws on the floor, a 10 ms control
step. Ten more clips are held out. The rat and the fruit fly run with the same code; their results are in progress.
Contributed by [Jingdong Zhang](https://github.com/Evergreen0929) ([#8](https://github.com/Frank-ZY-Dou/ndm-gym/pull/8)).

| goal | configuration (`train_animal`) | result |
|---|---|---|
| most accurate | `--config stick-supertrack` | bodies' position error 0.256 mm with no episode ended; held-out clips 0.552 mm, none ended (seeds 13-15, A100 40GB SXM4) |

**In short:** SuperTrack's configuration has the lower bodies' error on the training and the held-out clips (SuperMimic's:
0.283 and 0.644 mm, 3.3 % of the held-out episodes ended); SuperMimic's has the lower joint-angle error (4.84° against 7.98°).

<p align="center"><img src="docs/media/animals/grid.webp" alt="SuperTrack and SuperMimic tracking a stick insect clip of MIMIC-MJX" width="100%"/></p>
<p align="center"><i>The stick insect on clip 3: per algorithm the run with the lowest bodies' error (every run passes the motion check), from the unperturbed start.<br>The reference is the translucent blue ghost (<a href="docs/tasks/animals.md">the task</a>).</i></p>
<p align="center"><sub>Renders of policies tracking MIMIC-MJX's clips (MIT) with vnl-playground's stick insect (BSD-3-Clause); see <a href="NOTICE">NOTICE</a>.</sub></p>

**Smooth targets.** A policy's action sets the 41 torques each control step. The task's cost on the action's change was
small (0.05 times its mean square, in SuperMimic's reward and, with `--st_rate_w 0.05`, in SuperTrack's loss), so the
torques could alternate from step to step at little cost to the tracking: the joints' jerk was 3.06 and 1.59 times the
reference's (SuperTrack / SuperMimic, seeds 13-15) and their share of velocity power above 27 Hz 4.37 and 1.97 times. The
smoothness term (`--target_rate_w 0.5`, in both configurations, in the place of that cost) charges each step's change of
each actuator's command, over half its control range, squared: a jump costs, following the reference does not. On this
body it is the same cost at ten times the weight. With it the jerk is 1.25 and 0.99 times the reference's and the share
1.13 and 0.79 times, at the same accuracy (the bodies' error 0.99 and 1.01 times the runs' without it)
([each row](benchmarks/mimic_mjx_animal_tracking/results.md#smooth-motion)). Every run passes the motion check: the joints'
jerk at most 1.5 times and their share above 27 Hz (power over power) at most 2 times the reference's, the steps at a joint
limit at most the reference's.

- **Runs:** clips 0-9, 2,048 worlds; each run stops by one rule for both algorithms (the bodies' error flat within 3 % over
  1,000 iterations, the share of episodes ended at most 1 % or flat; a cap of 8,000), and its stop checkpoint plays every
  clip from its first frame and from 19 perturbed starts, on the training clips and on held-out clips 10-19
  ([results](benchmarks/mimic_mjx_animal_tracking/results.md), [task](docs/tasks/animals.md)). The time to the target is
  not measured.
- **Configurations:** each algorithm's from the task's presets in three rounds of the same kinds of change for both, and
  one weight of the smoothness term, all chosen by the same rules on other seeds: SuperTrack's with action noise 0.3,
  `--bptt_decay 0.95`, `--pi_rollout_clip 10` and its acceleration model's position lead at 0.8; SuperMimic's with
  discount 0.95, horizon 32, `--bptt_decay 0.9`, `--pi_rollout_clip 10` and 8 world-model updates per iteration
  ([how](benchmarks/mimic_mjx_animal_tracking/results.md#configurations)).
- **Reference velocities:** at MIMIC-MJX's pinned revision the clips' stored velocities are not those of their positions
  (the root's 10 times), so both algorithms take them from the positions (`--ref_qvel positions`, [task](docs/tasks/animals.md)).

| | stick insect |
|---|---|
| seeds | 13, 14, 15 |
| episodes ended ↓, SuperTrack / SuperMimic | 0 / 0 % |
| bodies ↓, SuperTrack / SuperMimic | 0.256 / 0.283 mm |
| joints ↓, SuperTrack / SuperMimic | 7.98 / 4.84° |
| held-out clips: episodes ended ↓, SuperTrack / SuperMimic | 0 / 3.3 % |
| held-out clips: bodies ↓, SuperTrack / SuperMimic | 0.552 / 0.644 mm |
| motion: jerk and share above 27 Hz, the reference's = 1, SuperTrack / SuperMimic | 1.25 and 1.13 / 0.99 and 0.79 |

Every seed (13 / 14 / 15): the bodies' error SuperTrack 0.257 / 0.255 / 0.258 mm and SuperMimic 0.284 / 0.282 / 0.283 mm;
SuperMimic ended 0.5 / 2.5 / 7.0 % of its held-out episodes, SuperTrack none.

### Humanoid motion tracking on MuJoCo-Warp (H1)

A Unitree H1 tracks LAFAN1 clips retargeted to it, on MuJoCo-Warp without Isaac Lab: 19 joint position servos at 50 Hz
with Unitree's gains and the description's torque limits, one ankle joint per leg and no wrists. The references are the
kinematic retargets of the [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
(`h1/`). One policy tracks 34 of the 40 clips, all but the six `fallAndGetUp` clips, with the library's MLP world model
of generalized coordinates. Contributed by
[Jionghao Wang](https://github.com/shanemankiw) ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).

| goal | configuration (`train_humanoid`) | result |
|---|---|---|
| most accurate, one policy on 34 LAFAN1 clips | `--config h1-supertrack` and `--config h1-supermimic`, return and success level | return 0.929 ± 0.003 and 0.929 ± 0.002, success 0.969 ± 0.022 and 0.975 ± 0.023, MPJPE about the pelvis 16.0 ± 0.4 and 22.9 ± 0.5 mm, MPJPE in the world 64 ± 3 and 52 ± 2 mm (seeds 9-11, 16,000 iterations, 42.8 and 47.8 min on an H200) |

**In short:** on the 34 clips SuperTrack / SuperMimic reach a return of 0.929 ± 0.003 / 0.929 ± 0.002 and complete
97 % / 98 % of the rollouts of whole clips (2.2 to 4.6 minutes each) after 42.8 / 47.8 min of training on an H200.
Before a termination the tracked bodies are within 16.0 / 22.9 mm of the reference's about the pelvis, and the pelvis
within 58 / 45 mm of the reference's. Every run of both algorithms passes the motion check. Trained on all 40 clips,
the six `fallAndGetUp` clips among them, the return is 0.907 ± 0.005 / 0.881 ± 0.014 and the success 0.956 ± 0.019 /
0.932 ± 0.033 on the same three seeds; one of these six runs is still changing at 16,000 iterations (SuperMimic's of
seed 9, by +0.016 over the last 2,000), and with twice the budget on that seed the return is 0.922 / 0.922.

The imagined window is 48 steps for both algorithms. It was set for both after the round with 32 steps was complete,
on that round's runs and not by the tuning's rule. The two algorithms respond to it differently: on the 34 clips both
returns are higher with 48 steps, and on all 40 clips SuperTrack's is higher and SuperMimic's lower
(SuperTrack / SuperMimic, mean ± sample SD of three seeds):

| SuperTrack / SuperMimic | 32 steps | 48 steps |
|---|---|---|
| 34 clips, return (seeds 9-11) | 0.907 ± 0.002 / 0.919 ± 0.002 | 0.929 ± 0.003 / 0.929 ± 0.002 |
| 34 clips, success (seeds 9-11) | 0.922 ± 0.011 / 0.975 ± 0.017 | 0.969 ± 0.022 / 0.975 ± 0.023 |
| subject 5's clips, held out, return | 0.765 ± 0.006 / 0.760 ± 0.076 (seeds 6-8) | 0.818 ± 0.041 / 0.742 ± 0.024 (seeds 9-11) |
| all 40 clips, return (seeds 9-11) | 0.832 ± 0.005 / 0.895 ± 0.008 | 0.907 ± 0.005 / 0.881 ± 0.014 |
| all 40 clips, success (seeds 9-11) | 0.820 ± 0.017 / 0.989 ± 0.012 | 0.956 ± 0.019 / 0.932 ± 0.033 |

The round with 32 steps itself, on the 34 clips and seeds 6-8: return 0.908 ± 0.002 / 0.920 ± 0.002, success 0.925 ±
0.007 / 0.979 ± 0.017.

<p align="center"><img src="docs/media/h1/grid.webp" alt="SuperTrack and SuperMimic tracking three LAFAN1 clips with a Unitree H1" width="100%"/></p>
<p align="center"><i>8 s of a walk, a run and a dance clip (<code>walk2_subject3</code>, <code>run1_subject2</code>, <code>dance1_subject1</code>: per kind the first clip by name within the motion check's bounds for both algorithms) with SuperTrack and SuperMimic; seed 9, real time, rollouts from the unperturbed start.<br>The retargeted reference laid over the robot in translucent blue: where the robot's black shows, it is off the reference (<a href="docs/tasks/humanoid.md">the task</a>).</i></p>
<p align="center"><sub>Renders of LAFAN1 motions (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0; <a href="https://github.com/ubisoft/ubisoft-laforge-animation-dataset">https://github.com/ubisoft/ubisoft-laforge-animation-dataset</a>), retargeted to the H1 (LAFAN1 Retargeting Dataset), with Unitree's H1 description (see <a href="NOTICE">NOTICE</a>).</sub></p>

- **Runs:** 16,000 iterations with 4,096 worlds, each run a job with one H200 of its own, the budget the same for both;
  between 14,000 and 16,000 iterations the return of every run on the 34 clips changes by less than 0.01. The last
  checkpoint plays 64 rollouts per clip of the whole clip from perturbed starts, and a rollout succeeds if it never
  meets the library G1's termination. The reference's joint positions as the targets, open loop, complete no rollout. Contributed runs on one
  H200 each, not re-verified on an A100; the times not engineered ([results](benchmarks/h1_lafan1_tracking/results.md),
  [rules](benchmarks/h1_lafan1_tracking/README.md), [task](docs/tasks/humanoid.md)).
- **Selection:** both start from the Go2 task's options with the library G1's episodes, its termination and position
  targets that are not clamped to the joints' ranges. Every option that is not an algorithm's own has one value for
  both: an imagined window of 48 steps (the library G1's on LAFAN1 is 32; set for both after the round with 32 steps
  was complete, on its runs and not by the tuning's rule; this round's tuning ran with 48),
  the policy batch, the learning rate, the optimizer, the exploration noise, the start sampling's discount and the
  reward's action-rate and soft joint-limit terms in the policy's objective. The tuning, on seed 0 at the budget, has
  two stages under rules whose bounds are set from the measured run-to-run difference: the shared options, decided for
  both together by the mean of the two return gains (ten changes: selected `--lr 8e-4` and HOI's optimizer options
  over Adam), then each algorithm's own options (six changes each: none selected for SuperTrack, a discount of 0.99
  and no decay of the gradient through time for SuperMimic). On seed 0 the return goes from 0.896 / 0.701 to 0.933 /
  0.929 ([tuning](benchmarks/h1_lafan1_tracking/results.md#tuning)). The results are on seeds 9 to 11, which no
  earlier run used.
- **Which error:** SuperTrack is the closer in the pose (the joints within 2.06 / 3.96°), SuperMimic in the place (the
  pelvis within 58 / 45 mm of the reference's, the bodies in the world within 64 / 52 mm).
- **Where the rollouts end:** in 7 of the 34 clips the reference's pelvis tips past the horizontal (cartwheels, rolls,
  lying on the floor); there the success is 0.885 / 0.880, in the other 27 clips 0.991 / 1.000.
- **All 40 clips,** the six `fallAndGetUp` clips among them (the same configurations and seeds): return 0.907 ± 0.005 /
  0.881 ± 0.014, success 0.956 ± 0.019 / 0.932 ± 0.033; on the six clips the success is 0.902 ± 0.084 / 0.772 ± 0.254
  (by seed 0.995, 0.831, 0.880 / 0.990, 0.492, 0.833). One of the six runs is still changing at 16,000 iterations
  (SuperMimic's of seed 9, by +0.016). With twice the budget (seed 9, one run each) the return is 0.922 / 0.922
  against 0.912 / 0.894 and both complete every rollout of the six
  ([diagnostics](benchmarks/h1_lafan1_tracking/results.md#diagnostics)).
- **Clips not seen in training** (LAFAN1's split, subject 5 held out): return 0.818 / 0.742, success 0.852 / 0.630;
  on subjects 1 to 4's 28 training clips 0.932 / 0.928 and 0.988 / 0.981.
- **Pushes,** not trained for: at 1 m/s every 2 s the success is 0.673 / 0.585, at 2 m/s 0.072 / 0.034.
- **Motion check,** one rollout per clip beside the reference's same frames: the joints' jerk is 0.91 / 0.85 times the
  reference's and the share of their velocity's power above 5 Hz 1.49 / 1.32 times (bounds: 1.5 and 2), and the joints
  are at a limit in 0.35 / 0.18 % of the steps, fewer than the reference (0.48 to 0.49 %). Every run of both algorithms
  passes the check. On the 12 walking clips alone the share above 5 Hz is 2.22 / 1.92 times the reference's
  ([by kind and by seed](benchmarks/h1_lafan1_tracking/results.md#motion-check)).
- **The imagined window,** 48 steps for both, set after the round with 32 steps was complete and not by the tuning's
  rule. On the 34 clips (seeds 9-11) the return is 0.907 ± 0.002 / 0.919 ± 0.002 with 32 steps (31.7 / 35.3 min of
  training) against 0.929 ± 0.003 / 0.929 ± 0.002 with 48, both higher with 48 on each seed; the success is 0.922 ±
  0.011 / 0.975 ± 0.017 against 0.969 ± 0.022 / 0.975 ± 0.023. On all 40 clips (seeds 9-11) the return is 0.832 ±
  0.005 / 0.895 ± 0.008 with 32 steps against 0.907 ± 0.005 / 0.881 ± 0.014 with 48: with 48 steps SuperTrack's is
  higher on each seed and SuperMimic's lower on each seed
  ([diagnostics](benchmarks/h1_lafan1_tracking/results.md#diagnostics)).

| | 34 clips | subject 5's clips, held out | all 40 clips |
|---|---|---|---|
| seeds | 9, 10, 11 | 9, 10, 11 | 9, 10, 11 |
| return ↑, SuperTrack / SuperMimic | 0.929 ± 0.003 / 0.929 ± 0.002 | 0.818 ± 0.041 / 0.742 ± 0.024 | 0.907 ± 0.005 / 0.881 ± 0.014 |
| success ↑, SuperTrack / SuperMimic | 0.969 ± 0.022 / 0.975 ± 0.023 | 0.852 ± 0.123 / 0.630 ± 0.049 | 0.956 ± 0.019 / 0.932 ± 0.033 |
| reference's targets, open loop: success | 0 | | 0 |
| MPJPE about the pelvis ↓, SuperTrack / SuperMimic | 16.0 / 22.9 mm | | 19.2 / 27.1 mm |
| joints ↓, SuperTrack / SuperMimic | 2.06 / 3.96° | | 2.30 / 4.61° |
| training, 16,000 iterations on an H200, SuperTrack / SuperMimic | 42.8 / 47.8 min | | 42.7 / 48.9 min |

Every seed (9 / 10 / 11), the 34 clips: return SuperTrack 0.927 / 0.933 / 0.928 and SuperMimic 0.931 / 0.928 / 0.927;
success 0.959 / 0.994 / 0.953 and 1.000 / 0.973 / 0.954; MPJPE about the pelvis 16.4 / 15.7 / 15.9 and 22.5 / 23.5 /
22.6 mm.

```bash
benchmarks/h1_lafan1_tracking/run.sh selected 9 logs/h1/h1-supertrack --config h1-supertrack   # seeds 9-11; h1-supermimic
benchmarks/h1_lafan1_tracking/run.sh train 9 logs/h1/h1-supertrack --config h1-supertrack      # subjects 1 to 4, subject 5 held out
benchmarks/h1_lafan1_tracking/run.sh all 9 logs/h1/h1-supertrack --config h1-supertrack        # all 40 clips
```

### BlinkMimic's options

`--algo blinkmimic` applies BlinkMimic's released recipe (`PRESET[main]`; [options](docs/blinkmimic.md)): training
changes (Muon, the policy average, the learning-rate ramp, failure-focused and evaluation-guided resets) and the systems
options below, each also an option of its own. On the same A100 40GB:

- BlinkMimic's own code reaches return 0.834 at iteration 1,500 (seed 0, its evaluator), at 175 ms per iteration
  between its evaluation-guided reset sweeps.
- `--algo blinkmimic` first reached 0.82 at iterations 1,500 / 1,500 / 1,400 and 0.83 at 1,600 / 1,600 / 1,700
  (seeds 0 / 1 / 2) in a first check, and 0.82 at 1,400 / 1,500 / 1,600 in the timed runs
  ([results](benchmarks/g1_lafan1_tracking/results.md#multi-gpu-layouts-and-the-learners-restructuring-timed)), at 161 ms per
  iteration.

The systems options (`--no_sync --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light`) cut the
host's work per iteration: no host-device synchronization in the update loop, the updates and the collection step
replayed as CUDA graphs, light periodic checkpoints written by a background thread. They change the wall-clock and the
random stream:

- On a CPU in eager mode, with fused Adam on both sides, their updates equal the default ones bit for bit on the same
  random numbers (`tests/test_systems.py`, `test_muscle_systems.py`).
- On a GPU, the collection graphs play the same episodes within the simulator's run-to-run differences (also
  `test_paired_systems.py`).

Time per iteration on one A100 40GB, before and with them, MLP world models (LAFAN1 and the two G1s: LAFAN1's
selections; muscles: the starting configurations, before the character's tuning):

| training loop | before (ms) | systems options (ms) |
|---|---|---|
| LAFAN1, SuperTrack | 304 | 272 |
| LAFAN1, SuperMimic | 327 | 296 |
| muscles, SuperTrack | 457 | 344 |
| muscles, SuperMimic | 621 | 395 |
| two G1s, SuperTrack | 418 | 306 |

Before: LAFAN1 and the two G1s already used CUDA graphs for updates (`--wm_cudagraphs --pi_cudagraphs`, SuperMimic also
`--critic_cudagraphs`); muscle training had no such options.

### Human-object interaction (HDMI's tasks)

The G1 tracks HDMI's 13 human-object interaction tasks; the world model also predicts the contact forces. An episode
succeeds when it reaches the end of its clip without a termination.

| goal | configuration | result |
|---|---|---|
| most accurate | `--config hoi-supertrack --task <task>` ([two tasks take more options](benchmarks/hdmi_hoi/results.md#configurations)) | keypoint error 26.8-87.0 mm over the 13 tasks, mean success 0.9984 on the twelve tasks that can succeed (seeds 6-8, H100 80GB) |

**In short:** success is level, 0.9984 and 0.9977 on the twelve tasks that can succeed (SuperTrack / SuperMimic), every interval
containing zero. SuperTrack's configuration has the lower keypoint error on all 13 tasks (26.8-87.0 against 67.5-152.1 mm), and
the difference's interval excludes zero on 9 of them. SuperMimic's reaches the target success of 0.995 in fewer iterations on
roll_ball-hand and topple_wood_board_and_cross, SuperTrack's on eight of the other ten.

<p align="center"><img src="docs/media/hoi/policies/grid.webp" alt="One policy per task on twelve of HDMI's human-object interaction tasks" width="100%"/></p>
<p align="center"><i>One policy per task on twelve of HDMI's thirteen tasks, trained in the world model and run in the simulator (evaluation seed 1). Each episode runs to the end of its clip; 8 s of it are shown.</i></p>
<p align="center"><sub>Renders of policies tracking HDMI's reference motions, with the robot and object models of HDMI's release (its repository has no license), for non-commercial illustration only; not covered by this repository's MIT license (<a href="NOTICE">see NOTICE</a>).</sub></p>

- **Runs:** both algorithms on every task with training seeds 6, 7 and 8, each run on one H100 80GB. A run trains at most
  9,000 iterations and stops at the first checkpoint whose success reaches 0.995 at evaluation seed 0; traverse_door trains
  all 9,000.
- **Evaluation:** each run's best checkpoint by those evaluations, evaluated again with seed 1 as HDMI evaluates a policy:
  2,048 environments, each episode from the clip's first frame, deterministic actions. The keypoint error is the 16 keypoints'
  mean world-frame position error over the episode.
- **traverse_door:** its clip (1,463 frames) outlasts its 1,000-step episodes, so it cannot succeed. It is read as the share
  of episodes that reach the limit: 0.9920 and 0.9795 (SuperTrack / SuperMimic), +0.0125 [-0.0114, +0.0364].
- **Configurations:** `hoi-supertrack` and `hoi-supermimic` (`--config`), each algorithm's own options, with additions on two
  tasks each: SuperTrack's on roll_ball-hand and traverse_door, SuperMimic's on traverse_door and topple_wood_board_and_cross
  ([every option, every seed](benchmarks/hdmi_hoi/results.md)). They ran on H100 80GB cards, SuperMimic's with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ([memory on A100 40GB](benchmarks/hdmi_hoi/results.md#configurations)).
- **Selection:** in the last round of changes before these runs, one rule for both algorithms, SuperTrack had one candidate and
  SuperMimic six; none joined. The same rule added an exploration offset to SuperTrack's traverse_door configuration and not to
  SuperMimic's: in a quarter of the training environments the policy reads its robot displaced away from the object and steps
  towards it, so the world model's data also hold states off the reference. In an earlier round without it (seeds 3-5, A100 40GB
  SXM4), 0.8250 of SuperTrack's traverse_door episodes reached the limit, against SuperMimic's 0.9857
  ([details](benchmarks/hdmi_hoi/results.md#selection)).

### NDMs as simulators (HDMI's scenes)

An NDM steps HDMI's scenes in place of the physics engine: the robot, the object and the contact forces, one 20 ms
control step at a time.

| goal | configuration | result |
|---|---|---|
| throughput, not engineered | the MLP world model (acceleration parameterization) as a bf16 copy | 16.28 M env-steps/s on move_suitcase, 45.9x physics (4096 environments, one H100 80GB); the increment parameterization was not timed |
| most accurate | the RigidFormer, either parameterization (one fit each, level within fit noise) | open-loop errors lower than the MLP's on all 13 tasks: keypoints after 8 steps, the object after 32 (median ratios 0.90 and 0.76 with accelerations, 0.86 and 0.81 with increments) |

**In short:** the MLP's bf16 copy for throughput; the RigidFormer for open-loop accuracy, at 2.30 M env-steps/s (6.5x
physics) with fused Triton blocks.

One H100 80GB, 4096 environments, million env-steps per second, the ratio to physics in parentheses
([details](benchmarks/ndm_speed/results.md)):

| task | physics | MLP | RigidFormer |
|---|---|---|---|
| move_suitcase | 0.35 | 16.28 (45.9x) | 2.30 (6.5x) |
| open_door-feet | 0.44 | 16.47 (37.1x) | 2.31 (5.2x) |
| truman | 0.36 | 16.21 (45.3x) | 2.30 (6.4x) |

### NDMs beside Steel (the G1)

A world model steps the G1 in place of a rigid-body solver: [Steel](https://www.skild.ai/blogs/steel) (Skild AI's GPU solver
in Newton) and MuJoCo Warp, on replay windows of LAFAN1 tracking (32 control steps of 20 ms from recorded states).
Steel's fastest passing setting is the cheapest that passes accuracy criteria set by Steel's own most exact setting and the
recording ([criteria](benchmarks/steel/results.md#setup)). Steel also serves as LAFAN1's training simulator, in MuJoCo
Warp's place; the policies are scored on MuJoCo Warp.

| goal | configuration | result |
|---|---|---|
| fastest | SuperTrack's acceleration model and SuperMimic's semi-implicit model (`lafan1-supertrack-accurate`, `lafan1-supermimic-accurate`), MLPs as bf16 copies with the fused step | 14.80 M and 14.06 M control steps/s at 4,096 worlds, 16.9x and 16.1x Steel's fastest passing setting, 42.4x and 40.2x MuJoCo Warp in Isaac Lab; peaks 28.16 M and 27.95 M at 524,288 worlds; 89.2 M and 87.1 M on four GPUs (A100 40GB SXM4, medians of three runs) |
| time to the target, not engineered | `lafan1-supertrack-fast` and `lafan1-supermimic-fast` trained on Steel's fastest passing setting, merged inertia corrected, without the options Steel's training simulator lacks | return 0.82 on MuJoCo Warp after 3.9 (3.7-4.0) and 3.7 (3.4-4.0) min, MPJPE-local there 20.6 and 25.7 mm; trained on MuJoCo Warp 4.8 and 4.1 min, 20.5 and 25.9 mm (A100 40GB PCIe, seeds 0-2) |

**In short:** at 4,096 worlds on one A100, the MLP world models step the G1 16-17x faster than Steel's fastest passing
setting and 40-42x faster than MuJoCo Warp. Their step is one network pass; Steel's is mostly articulation dynamics and
collision. Trained on Steel's fastest passing setting, the policies reach the target sooner on average than on MuJoCo Warp.

One A100 40GB SXM4, 4,096 worlds, control steps per second (median of three runs), and the body position error after 32
steps against the task's simulator, which the world models learned from ([details](benchmarks/steel/results.md)):

| row | control steps/s | body error |
|---|---|---|
| `lafan1-supertrack-accurate`'s world model, bf16 copy with the fused step | 14.80 M | 19.6 mm |
| `lafan1-supermimic-accurate`'s world model, bf16 copy with the fused step | 14.06 M | 22.8 mm |
| Steel, fastest passing setting (4 substeps, 1 iteration, its speed options) | 0.875 M | 30.2 mm |
| Steel at the task's physics (4 substeps, 12 iterations) | 0.191 M | 24.9 mm |
| MuJoCo Warp 3.17 in Newton, on Steel's model | 0.357 M | 0.20 mm |
| MuJoCo Warp 3.15 in Isaac Lab 3, the task's simulator | 0.349 M | the reference |

Training on Steel, minutes to return 0.82 on MuJoCo Warp from iteration 50, and MPJPE-local at that checkpoint (seeds 0-2,
mean and range; one A100 40GB PCIe; time to the target, not engineered). Both configurations run without the options
Steel's training simulator lacks ([details](benchmarks/steel/results.md#training-on-steel)):

| training simulator | `lafan1-supertrack-fast` | `lafan1-supermimic-fast` |
|---|---|---|
| MuJoCo Warp in Isaac Lab | 4.8 (4.6-4.9) min, 20.5 mm | 4.1 (3.7-4.6) min, 25.9 mm |
| Steel at the task's physics | 5.0 (4.9-5.2) min, 19.7 mm | 4.5 (4.3-4.6) min, 25.4 mm |
| Steel, fastest passing setting, merged inertia corrected | 3.9 (3.7-4.0) min, 20.6 mm | 3.7 (3.4-4.0) min, 25.7 mm |

- **Steel's fastest passing setting:** 20 and 22 % more iterations per second than on MuJoCo Warp. Its step sweeps the
  constraint rows once and collides once per control step. The mean time is lower for both: SuperTrack's in every seed,
  SuperMimic's in one, the other two equal.
- **Steel at the task's physics:** 12 % fewer iterations per second for both. Its step runs 12 solver iterations and a
  collision pass on each of 4 substeps.
- **Time and error:** SuperMimic's configuration is sooner at the target in 8 of the 9 pairs of runs, SuperTrack's has the
  lower error there in all 9 (19.3-21.2 against 24.6-26.8 mm).

### NDMs in RoboKit's planner

[RoboKit](https://github.com/openrobokit/robokit)'s sampling MPC plans on the world model of the example's MuJoCo model,
and each plan executes on MuJoCo Warp. Planning time is the simulator's steps plus the planner's own share (2 s, 2 s and
9 s with a simulator whose step does nothing), so a 3.2-10.0x faster step plans 1.8-3.0x faster.

| goal | configuration | result |
|---|---|---|
| planning time, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level | planning 3.0x / 1.8x / 2.1x and 3.0x / 1.8x / 2.2x faster than on MuJoCo Warp; 20 of 20 plans pass on each task for each |

G1 box carrying / G1 climbing / Go2 jumping; one A100 40GB SXM4, the median over the planner's seeds 0-9 run twice, one fit
of each world model per task (fit seed 0). SuperTrack's model on G1 box carrying was timed over seeds 0-9 once, in a
session of its own; its 20 plans were counted in two earlier runs ([details](benchmarks/robokit_ndm/results.md)).

**In short:** on either world model the three examples plan 1.8-3.0x faster than on MuJoCo Warp, and every plan passes the
example's own check; the two are level (their planning times within 1 s).

<p align="center"><img src="docs/media/robokit/grid.webp" alt="RoboKit's G1 box carrying, G1 climbing and Go2 jumping, planned on the world model" width="100%"/></p>
<p align="center"><sub>In translucent blue, the example's reference: the motion the G1 tracks and the box's, and Go2's foot targets. G1 box carrying tracks an OMOMO clip: for non-commercial illustration only (<a href="NOTICE">see NOTICE</a>).</sub></p>

| task | simulation step, SuperTrack's / SuperMimic's model | planning time, SuperTrack's / SuperMimic's model | plans that pass, SuperTrack's / SuperMimic's model |
|---|---|---|---|
| G1 box carrying | 1.81 → 0.18 / 0.21 ms (10.0x / 8.7x) | 9 → 3 / 3 s (3.0x / 3.0x) | 20 of 20 / 20 of 20 (MuJoCo Warp 10 of 10) |
| G1 climbing | 1.32 → 0.35 / 0.28 ms (3.8x / 4.8x) | 7 → 4 / 4 s (1.8x / 1.8x) | 20 of 20 / 20 of 20 (MuJoCo Warp 10 of 10) |
| Go2 jumping | 0.69 / 0.68 → 0.21 / 0.21 ms (3.2x / 3.3x) | 65 → 31 / 30 s (2.1x / 2.2x) | 20 of 20 / 20 of 20 (MuJoCo Warp 10 of 10) |

### NDMs in mbrl-lib's planner

A sampling planner scores hundreds of candidates at every step. On a simulator, each candidate's control step runs its
physics steps, each with collision detection and a constraint solver. On a world model it is one network evaluation for
all candidates at once, whose cost grows slowly with their number. At one world only that evaluation's latency is left,
and a CPU core is as fast or faster. Here [mbrl-lib](https://github.com/facebookresearch/mbrl-lib)'s CEM controller plans
PETS' cart-pole and pusher on the world model of each task's MuJoCo model.

| goal | configuration | result |
|---|---|---|
| planning time, not engineered | SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level | 20.8x / 9.9x and 20.9x / 10.5x faster than on MuJoCo Warp, 103.8x / 31.3x and 104.3x / 33.2x faster than the CPU pool; 30 of 30 / 28 of 30 plans at the bar for each |

Cart-pole / pusher; one A100 80GB SXM4, the median over planner seeds 0-2, both world models timed in one session
([results](benchmarks/mbrl_lib/results.md)).

**In short:** either world model; the two are level (their steps within 1.2 %, the pusher's planning times within one
model's run-to-run spread).

<p align="center"><img src="docs/media/mbrl/grid.webp" alt="mbrl-lib's controller planning on a world model: the cart-pole swinging up and balancing, the pusher pushing the puck onto its goal" width="804"/></p>
<p align="center"><i>mbrl-lib's CEM controller planning on a world model, each plan executed in MuJoCo, at half speed; the pusher's goal in red.<br>One episode per task (planner seeds 10 and 17), recorded on a CPU.</i></p>
<p align="center"><sub>Renders of mbrl-lib's cartpole.xml and pusher.xml (MIT) in this library's look (<a href="NOTICE">see NOTICE</a>).</sub></p>

- **Controller:** mbrl-lib's true-dynamics controller (CEM, `mbrl/diagnostics/control_env.py`, at PETS' settings),
  unmodified, scores its candidates on the world model instead of its pool of CPU processes; each plan executes on CPU
  MuJoCo. These are results of its controller, not of PETS, whose models are learned ensembles.
- **World models:** MLPs fitted by the same rule on the same recordings; the pusher's fitted again after one round of four
  plans on each model's own first fit. Their steps share one code path and differ in the last operation: an acceleration
  integrated, an increment applied.
- **What differs:** the fitting recipe (the stop rule, the pusher's contact inputs and its round) was developed on
  SuperTrack's acceleration model and applied to SuperMimic's increment model unchanged. The acceleration model also has
  an option of its own, `--accel_mean_velocity`: its position advances with the mean velocity of the step's physics
  steps. The increment model has no counterpart.
- **Measure:** seconds per executed step.

| task | CPU MuJoCo, 16 processes | MuJoCo Warp | SuperTrack's model | SuperMimic's model | plans at the bar |
|---|---|---|---|---|---|
| cart-pole | 1.566 s | 0.314 s | **0.0151 s** (103.8x / 20.8x) | **0.0150 s** (104.3x / 20.9x) | 30 of 30 each |
| pusher | 0.950 s | 0.300 s | **0.0303 s** (31.3x / 9.9x) | **0.0286 s** (33.2x / 10.5x) | 28 of 30 each |

- In brackets: the speed-up over CPU MuJoCo / MuJoCo Warp.
- **Plans at the bar:** three fits per model, planner seeds 10-19, each plan at least the simulators' lowest return less
  5 % of their mean's size.
- **The pusher's planning time,** each episode's median: SuperTrack's 30.2-30.4 ms, SuperMimic's 28.4-31.7 ms a step. The
  slow plans are in mbrl-lib's CEM work on the CPU, not in the world models.
- **The step alone** at 4,096 worlds is 17.7x (cart-pole) and 8.7x / 8.8x (pusher) faster than MuJoCo Warp's; at one
  world it is no faster than one CPU process.

### Multiphysics IPC (libuipc)

Incremental Potential Contact (IPC) couples rigid affine bodies (ABD), Neo-Hookean tetrahedral finite elements (FEM),
thin cloth shells, and Kirchhoff elastic rods inside one intersection-free contact step. On multi-body scenes with
strong contact or elastic coupling, a flattened MLP mixes all coordinates into one dense vector, whereas a token-level
attention backbone (**RigidFormer**) represents each physical unit (rod vertex, rigid/soft cube, hand link, or geodesic
cloth patch) as a token with shared pairwise interaction weights. Here NDM Gym compares both backbones side by side on
four randomized [`libuipc`](https://github.com/spiriMirror/libuipc) (`pyuipc==0.0.30`) scenes (five arms, seeds 10–15,
1× A100 40GB PCIe; [full results and commands](docs/libuipc.md)).

| goal | configuration | result |
|---|---|---|
| most accurate | token-level `RigidFormer` (`UipcWorldModel` and Patch-NDM `BunnyClothWorldModel`, 0.62–1.41M params) | 32-frame open-loop RMSE at each run's own stop lower on **30 of 30** seed pairs (−5.5% to −87.0% relative to the flattened MLP) with 1.4–4.3× fewer parameters; seeds 10–15, 1× A100 40GB PCIe |
| time to the target, not engineered | both networks, trained with `--no-sync --fused-adamw --amp bf16 --compile --cuda-graph` | training time to the weaker network's best validation error, MLP / RigidFormer: rods **4.1 / 3.0 s**, stack base **14.2 / 30.5 s**, stack floor **12.9 / 25.4 s**, hand **1.3 / 2.2 s**, cloth **16.8 / 2.8 s**; seeds 10–15, 1× A100 40GB PCIe |

**In short:** at equal steps the RigidFormer is lower on all five arms. At equal training time it is lower on the rods, the
hand and the cloth. On the two 128-cube stacks the MLP is ahead during the first 10–20 s of training, and the RigidFormer
from 40 s on.

| `kirchhoff_rod_bending` (6 elastic rods) | `abd_fem_cube_stack` (64 ABD + 64 FEM cubes) |
|---|---|
| ![Kirchhoff rod bending](docs/media/libuipc/kirchhoff_rod_bending.webp) | ![ABD-FEM cube stack](docs/media/libuipc/abd_fem_cube_stack.webp) |
| **`robot_hand_grasp_apple` (17-link hand + free apple)** | **`bunny_cloth` (cloth draping on Stanford Bunny)** |
| ![Robot hand grasping apple](docs/media/libuipc/robot_hand_grasp_apple.webp) | ![Cloth draping on Stanford Bunny](docs/media/libuipc/bunny_cloth.webp) |

<p align="center"><sub>Ground-truth <code>libuipc</code> trajectories (<code>pyuipc==0.0.30</code>, Apache-2.0; <code>bunny_cloth</code> depicts the Stanford Bunny for non-commercial illustration only, <a href="NOTICE">see NOTICE</a>).</sub></p>

Open-loop position RMSE in mm, MLP / RigidFormer (mean over seeds 10–15, 1× A100 40GB PCIe). Each pair of runs is read at the
step, and at the training time, at which the first of the two stops:

| scene arm | 8 frames, equal steps | 8 frames, equal training time | 32 frames, equal steps | 32 frames, equal training time | one RigidFormer step, in MLP steps |
|---|---:|---:|---:|---:|---:|
| `kirchhoff_rod_bending` (6 rods) | 5.78 / **0.85** −85.4% | 5.79 / **1.81** −68.7% | 29.02 / **4.02** −86.2% | 29.03 / **7.20** −75.2% | 6.7 |
| `abd_fem_cube_stack` base (128 cubes) | 13.46 / **7.05** −47.6% | 13.46 / 14.72 +9.4%, mixed 1:5 | 71.59 / **43.07** −39.8% | **71.59** / 86.87 +21.4% | 7.9 |
| `abd_fem_cube_stack` floor† (128 cubes) | 13.49 / **6.90** −48.8% | 13.49 / 14.12 +4.7%, level 2:4 | 69.56 / **41.81** −39.9% | **69.56** / 80.34 +15.5% | 7.6 |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 6.31 / **5.57** −11.8% | 6.47 / **5.54** −14.3% | 65.67 / **61.94** −5.7% | 65.55 / **61.71** −5.9% | 4.9 |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 16.60 / **14.00** −15.7% | 16.60 / **13.98** −15.8% | 68.46 / **37.97** −44.5% | 66.71 / **38.01** −43.0% | 2.4 |

*Bold: the mean is more than 5% lower, and lower in all six pairs. Level: the means are within 5%. Mixed: more than 5% apart,
but the pairs disagree. 1:5: the RigidFormer is lower in one pair, the MLP in five.*

- **Why the two readings differ:** one RigidFormer step takes as long as 2.4–7.9 MLP steps. On the stacks the MLP's run ends
  after 9–25 s, when the RigidFormer has made 230–611 of its 5,750–8,500 steps.
- **One-time work:** compiling and recording the training step takes the RigidFormer 10–12 s longer
  ([with this added](docs/libuipc.md#equal-training-time)).
- **Equal setup:** same trajectories, rollout windows, AdamW + cosine schedule, plateau stopping and training step. In the
  earlier runs with a plain 32-bit step (seeds 7–9, two budgets) the RigidFormer is lower on all 15 pairs too
  ([every run](docs/libuipc.md#earlier-runs-with-the-plain-32-bit-step)).
- **Disclosures:** † the base and floor-clearance arms use separately collected datasets (compare only within an arm); ‡ the
  17 driven hand links are teacher-forced, only the apple is stepped; § `K=32, m=6` geodesic patches, encoding floor
  10.42 mm; 32-frame edge strain p99 0.83 (MLP) and 0.50 (RigidFormer).

### Key findings

Each task's results are in its section; these are the factors behind them.

1. **SuperTrack's additions** to the paper's objective (failure penalty, balance weights, task penalties, world-space
   root terms) raise LAFAN1's return from 0.53 to 0.83 and lower MPJPE from 96 to 20 mm.
2. **SuperMimic's tuned changes and critic:** without its three tuned changes (reward kernels narrowed ×0.7, action
   noise 0.3 instead of 0.1, imagination kicks), it fails 4.3 / 11.0 more clips under the pushes; without the critic,
   all 40 clips fail at 3 h.
3. **Where the differences come from** (LAFAN1, the tuning rounds' configurations, SuperTrack / SuperMimic: MPJPE 20.0 /
   28.4 mm; failed clips under 1 m/s pushes 7.7 / 1.7, under 2 m/s 24.7 / 9.3):
   - with SuperTrack's offsets about the reference pose, SuperMimic's MPJPE is 25.0 mm;
   - without imagination kicks (random root-velocity changes at the starts of imagined rollouts), SuperMimic fails
     6.0 / 18.7 clips under the pushes;
   - SuperMimic's action noise and kicks change SuperTrack's push failures by -3.3 / -6.7 clips (not significant) and
     raise its MPJPE by 2.7 mm.
4. **Action noise and the late drop** (H100): with action noise 0.3, SuperMimic's evaluations drop after about 20k
   iterations (return 0.074 at 3 h), and its late checkpoints track only with that noise on
   ([diagnostic](benchmarks/g1_lafan1_tracking/results.md#supermimics-late-drop-diagnostic)). With the paper's 0.1 they
   do not drop (0.854 at 3 h; [details](benchmarks/g1_lafan1_tracking/results.md#noise-check-supermimic-with-action-noise-01)).
   In 3 h runs of SuperMimic's fast configuration on the A100, all four with 0.3 dropped late and none of four with 0.1 (a
   development screen of the noise), so its 3 h configuration takes 0.1: return 0.913 in about 66,930 iterations (seeds 12-14),
   no late drop ([details](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).
   Return 0.82 after 1.25 h (SuperTrack) and 1.48 h (SuperMimic); the paper reports 1.2 h with its own configuration.
5. **Semi-implicit world models:** SuperTrack's acceleration model (Fussell et al. 2021, §3.4;
   [`accel.py`](ndm_gym/worldmodels/accel.py)) and [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)'s predict
   velocity changes and integrate the positions; SuperMimic's predicts the position changes directly
   ([`increment.py`](ndm_gym/worldmodels/increment.py)). With its learned position corrections at zero, a step of
   BlinkMimic's model equals one of SuperTrack's with 4 substeps ([details](docs/blinkmimic.md#2-how-the-methods-relate)).
6. **RigidFormer** (a tenth of the parameters): lower open-loop error offline, level online at equal iterations; in 3 h the
   small RigidFormer's configurations run 70 % (SuperTrack-RF) and 39 % (SuperMimic-RF) of the MLP's iterations
   ([results](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).
   - Offline, at a learning rate of 4e-4 picked on the benchmark's test sets: 7-16% lower open-loop error in
     distribution, 11-21% out of it; at the shared default 2e-4, -4% / -11% (SuperTrack's model) and +8% / +0%
     (SuperMimic's).
   - Online, tuned as the MLP was (the RigidFormer after 12 tuning runs, the MLP after 12): no significant difference at
     equal iterations. Its final configurations of that time (the RigidFormer after 21 and 19 tuning runs, SuperTrack-RF's
     and SuperMimic-RF's, the MLP after 12): return 0.832 / 0.804, MPJPE 21.0 / 33.1 mm.
   - The small RigidFormer's configurations, from the rounds for the time to return 0.82, then 3 h with the cosine and their own
     options: return 0.890 / 0.904, MPJPE 11.4 / 17.4 mm in about 44,260 / 26,230 iterations, the MLP's 0.899 / 0.913 and 10.8 / 16.4
     mm in about 63,320 / 66,930 (seeds 12-14, 3 h on an A100 40GB SXM4;
     [details](benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).
   - In 3 h with the same speed options the MLP runs about 3x more iterations than the earlier RigidFormer configurations;
     the MLP's 3 h configurations of that time:
     return 0.857 (SuperTrack) and 0.872 (SuperMimic, action noise 0.1 with `--sm_residual`; with 0.3 its MLP drops late,
     0.137 at about 33k iterations).
   - Before its tuning: no significant difference in 9 of 10 dynamics shifts, and not more sample-efficient by the rule
     (SuperTrack-RF fewer failed clips at iteration 6,000 only); held-out clips: none for SuperTrack-RF, a return 0.005
     lower [-0.009, -0.000] for SuperMimic-RF's final configuration.
   - After 3 h on 33 clips, the other 7 held out: no significant difference between MLP and RigidFormer on the held-out clips
     for either algorithm (seeds 7-9, the RigidFormers at their earlier collection noise;
     [every seed](benchmarks/g1_lafan1_tracking/results.md#unseen-motions-the-four-accurate-configurations-at-3-h)).
7. **BlinkMimic's recipe as options:** `--algo blinkmimic` first reaches return 0.82 at iterations 1,400-1,600 (seeds
   0-2, two sets of runs); BlinkMimic's own code reaches 0.834 at iteration 1,500 (seed 0, its evaluator), on the same A100
   40GB ([details](#blinkmimics-options)).
8. **The systems options on the muscles:** on SuperMimic's selection at `--wm_lr 4e-4` they cut the time per iteration
   by about 45%. At 4,000 iterations its errors were higher with them in all three seeds, not significantly (p >= 0.19);
   at 3 h its MPJPE is 63.6 ± 4.1 mm with them, 68.0 ± 3.5 mm without
   ([details](benchmarks/musclevae/results.md#the-systems-options)).
9. **The imagined window on the quadrotor:** a body rate moves the position only through the attitude and the acceleration,
   so SuperTrack, without a critic, needs a window of 0.64 s (64 steps at 100 Hz): with the hand task's 0.16 s no rollout
   succeeds, while SuperMimic's critic carries it (12.6 to 16.9 mm on an H200) and 64 steps make it 2.4 to 3.3 times more
   accurate. A window of 1 s (100 steps) lowers both algorithms' error further; the most accurate configurations take it.
   The updates' time is in the number of small operations of an imagined step: the goal's frames in one batch of
   operations, computed once per step, take SuperMimic's policy update from 45 to 32 ms
   ([details](benchmarks/quadrotor_racing_tracking/results.md)).

## 🔬 Ablations

<!-- ablations:begin -->
✅ helps · ⚖️ trade-off · ❌ hurts · ➖ no clear effect. All numbers, and the preliminary single-seed runs: [`ablations.md`](benchmarks/g1_lafan1_tracking/ablations.md).

- **Policy rows:** the leave-one-out study, seeds 1-3, 3 h.
- **RigidFormer rows:** the tuned configurations at equal iterations (seeds 1-3; the RigidFormer after 12 tuning runs, the MLP after 12), and the final ones at 3 h against the MLP's of that time with the same speed options (seeds 7-9; the RigidFormer after 21 and 19 tuning runs, SuperTrack-RF's and SuperMimic-RF's, the MLP after 12).
- In these rows an effect counts when its Welch 95% interval excludes 0 (return, failed clips, MPJPE, failed clips under 1 and 2 m/s pushes).
- **World-model rows:** the open-loop 32-step error of offline fits, three per variant (bold: significant).

| | | factor | effect |
|---|---|---|---|
| ✅ | SuperTrack | failure penalty and balance weights together | higher return, fewer failed clips, fewer failed clips under 1 and 2 m/s pushes |
| ✅ | SuperTrack | task penalties (action rate, joint limits) | higher return, fewer failed clips, fewer failed clips under 1 and 2 m/s pushes |
| ✅ | SuperTrack | world-space root terms | higher return, lower MPJPE |
| ✅ | SuperTrack | the four additions to the paper's objective together | higher return, fewer failed clips, lower MPJPE, fewer failed clips under 1 and 2 m/s pushes |
| ⚖️ | SuperTrack | failure penalty | fewer failed clips, higher MPJPE, fewer failed clips under 1 and 2 m/s pushes |
| ❌ | SuperTrack | imagination noise on the offsets | more failed clips at 2 m/s pushes |
| ❌ | SuperTrack | SuperMimic's action noise and imagination kicks | higher MPJPE |
| ❌ | SuperTrack | RigidFormer world model, final configuration (SuperTrack-RF), at 3 h, where the MLP runs 2.8x the iterations | lower return, higher MPJPE, more failed clips at 2 m/s pushes |
| ➖ | SuperTrack | balance weights | none beyond seed noise |
| ➖ | SuperTrack | RigidFormer world model, tuned (SuperTrack-RF), at equal iterations | none beyond seed noise |
| ✅ | SuperMimic | narrower reward kernels (×0.7) | lower MPJPE, fewer failed clips at 1 m/s pushes |
| ✅ | SuperMimic | simulator action noise 0.3 instead of 0.1 | fewer failed clips at 1 m/s pushes |
| ✅ | SuperMimic | imagination kicks | fewer failed clips under 1 and 2 m/s pushes |
| ✅ | SuperMimic | the critic | higher return, fewer failed clips, fewer failed clips under 1 and 2 m/s pushes |
| ✅ | SuperMimic | the tuned changes together (against the configuration without them) | fewer failed clips under 1 and 2 m/s pushes |
| ✅ | SuperMimic | offsets about the reference pose (SuperTrack's actions) | lower MPJPE |
| ✅ | SuperMimic | RigidFormer world model, final configuration (SuperMimic-RF), at 3 h, where the MLP runs 3.1x the iterations and its evaluations drop late | higher return, fewer failed clips, fewer failed clips under 1 and 2 m/s pushes |
| ➖ | SuperMimic | RigidFormer world model, tuned (SuperMimic-RF), at equal iterations | none beyond seed noise |
| ✅ | World model, offline | more training data | open-loop error **-22%** in distribution, **-19%** out of it |
| ✅ | World model, offline | no LayerNorm (both world models) | open-loop error **-17 to -16%** in distribution, **-14%** out of it |
| ✅ | World model, offline | RigidFormer backbone at the default learning rate, SuperTrack's model | open-loop error -4% in distribution, **-11%** out of it |
| ✅ | World model, offline | RigidFormer backbone (lr 4e-4, as trained online), SuperTrack's model (SuperTrack-RF) | open-loop error **-16%** in distribution, **-21%** out of it |
| ✅ | World model, offline | RigidFormer backbone (lr 4e-4, as trained online), SuperMimic's model (SuperMimic-RF) | open-loop error **-7%** in distribution, **-11%** out of it |
| ❌ | World model, offline | L2 loss; pre-failure windows (both world models) | open-loop error **+6 to +8%** in distribution, **+5 to +7%** out of it |
| ➖ | World model, offline | RigidFormer backbone at the default learning rate, SuperMimic's model | open-loop error +8% in distribution, +0% out of it |
| ➖ | World model, offline | training data from a noisier policy (both world models; the three fits differ widely) | open-loop error -16 to +2% in distribution, -17 to -2% out of it |
| ➖ | World model, offline | error-prioritized windows; input noise; 4 integration substeps; GELU / ELU / Mish instead of SiLU | open-loop error -3 to +2% in distribution, -3 to +2% out of it |
<!-- ablations:end -->

## 📉 Drift over long rollouts

A world model run open loop drifts away from the simulator at a rate set by the system: the quadrotor integrates its
errors, the balancing G1 amplifies them, and the Adroit hand's servos pull its joints back to their targets. Training
never runs the model that far: each imagined rollout lasts the task's horizon (100, 32 and 16 steps here) from a state
the simulator recorded, the simulator's actions and starts are perturbed, and the policy is scored closed loop in the
simulator.

| error after k open-loop steps | imagined horizon | k = 1 | 8 | 32 | 128 |
|---|---:|---|---|---|---|
| racing quadrotor: position (mm) | 100 | 0.016 / 0.92 | 0.22 / 2.1 | 1.4 / 3.1 | 13 / 16 |
| G1 on LAFAN1: tracked bodies (mm) | 32 | 0.53 / 0.33 | 3.1 / 3.4 | 20 / 23 | 91 / 93 % fallen |
| Adroit door: hand joints (mrad) | 16 | 7.1 / 6.5 | 26 / 28 | 47 / 49 | 60 / 52 |

SuperTrack's / SuperMimic's world model of each task's most accurate configuration, mean of three seeds trained on
A100s, run in fp32 on a CPU. Fallen: the rollouts that the task's own termination test has ended.

**In short:** the error compounds fastest where the robot itself is unstable, but policies learn only from each
rollout's first 16 to 100 steps, where it is 8.7 / 10.7 mm, 20 / 23 mm and 29 / 37 mrad. Trained this way, with noisy
actions and perturbed starts, the policies end up tighter than their models drift: in the simulator they track the
quadrotor's ellipse to 3.1 / 5.7 mm and the G1's clips to 10.8 / 16.7 mm, and open 99.3 / 99.5 % of the doors
([the measurements and the training side](benchmarks/ndm_drift/results.md)).

## 📊 Do learned simulators rank policies like the physics?

On a task without contact, the racing quadrotor, yes. On a task with contact, the Adroit door, only roughly, and only
for policies close to the model's own training data; the disagreement starts where contacts change.

We scored the same policies twice, once in the physics and once in each learned simulator (the world models of three
SuperTrack and three SuperMimic runs), and compared the two orderings with Spearman's rho.

- On the racing quadrotor, which flies without contact, the orderings agree: rho is 0.995-1.000 for 50 policies over
  the whole 17 s flight.
- On the Adroit door, which has contact, they agree only for policies close to the model's own training data. A model
  orders its own algorithm's policies at rho 0.35-0.68 (SuperTrack's models) and 0.34-0.72 (SuperMimic's), and the other
  algorithm's at -0.00 to 0.15 and 0.03-0.46. Running the physics again, with only the rounding changed, gives 0.997.
- Each model underrates the other algorithm's policies, so over all 241 door policies the result depends on which
  algorithm's policies lead on the chosen score. By return, where SuperTrack's lead, rho is 0.66-0.77 for SuperTrack's
  models and -0.30 to -0.44 for SuperMimic's. By opening rate, where SuperMimic's lead, it is 0.28-0.47 and 0.43-0.50.
- The models' error starts at contact changes: the 24 % of steps within 20 ms of one hold 38-49 % of the one-step error
  in the door's angle. The gap to the physics then grows mostly while the hand is off the door (62-67 % of the growth),
  and the orderings flip after the contacts. Two physics runs with different rounding drift apart in the same places.

<p align="center"><img src="docs/media/ranking/ranking.png" alt="Left: Spearman's rho between each learned simulator's policy scores and the physics', over the policies of the model's own algorithm, of the other algorithm, and over all of them by return and by opening rate, for the Adroit door (241 policies) and the racing quadrotor (50 policies). Right: where the door's error starts and where the gap to the physics grows, per class of step, beside two runs of the physics" width="100%"/></p>
<p align="center"><i>Each dot one world model, three seeds per algorithm.<br>Right: the door's angle; near a contact change:
within 20 ms of one.</i></p>

In practice, on a contact-free task like the quadrotor, a learned simulator can stand in for the physics when choosing
among policies. With contact, as on the door, its ranking is a rough guide for policies like its own training data and
unreliable for others; compare those in the physics.

The tables, the measure and the check are on [the ranking page](docs/ranking.md).

## 📚 Documentation

The documentation site: [frank-zy-dou.github.io/ndm-gym](https://frank-zy-dou.github.io/ndm-gym/).

| | |
|---|---|
| [`docs/index.md`](docs/index.md) | guides and the API reference, a MkDocs site (`make docs`): [installation](docs/installation.md), [quickstart](docs/quickstart.md), [tasks](docs/tasks.md), [world models](docs/world_models.md), [algorithms](docs/algorithms.md) |
| [`benchmarks/g1_lafan1_tracking/`](benchmarks/g1_lafan1_tracking/) | the benchmark covering SuperTrack and SuperMimic: results and ablations |
| [`benchmarks/g1_boxing/`](benchmarks/g1_boxing/) | two G1s tracking a two-person clip: tracking and speed |
| [`benchmarks/hdmi_hoi/results.md`](benchmarks/hdmi_hoi/results.md) | human-object interaction on HDMI's 13 tasks: setup, results, every seed, the runs' options |
| [`benchmarks/musclevae/results.md`](benchmarks/musclevae/results.md) | the muscle-actuated character: setup, tuning and results |
| [`benchmarks/ndm_speed/`](benchmarks/ndm_speed/) | NDMs as simulators: throughput and accuracy against physics on HDMI's scenes; the G1 against differentiable simulators |
| [`benchmarks/steel/results.md`](benchmarks/steel/results.md) | the G1's world models beside Steel and MuJoCo Warp: throughput on one and four GPUs, per-phase time, errors; training on Steel |
| [`benchmarks/xhand_tracking/`](benchmarks/xhand_tracking/) | hand-object tracking on the XHand, the Allegro hand and the Inspire hand: tasks and results |
| [`benchmarks/quadrotor_racing_tracking/`](benchmarks/quadrotor_racing_tracking/) | a racing quadrotor on Race Against the Machine's flights: tasks and results |
| [`benchmarks/robokit_ndm/`](benchmarks/robokit_ndm/results.md) | RoboKit's planner on a world model: setup, step and planning times, commands |
| [`benchmarks/mbrl_lib/`](benchmarks/mbrl_lib/results.md) | mbrl-lib's planner on a world model: returns, fits, planning and step times, commands |
| [`benchmarks/adroit_suite/`](benchmarks/adroit_suite/) | native Adroit Pen, Hammer and Relocate: full-budget three-seed tracking study and controls |
| [`benchmarks/pmm_locomotion/`](benchmarks/pmm_locomotion/README.md) | PMM's released real-time locomotion on the CPU, from its own code: joystick, keyboard and routes; falls and route following in physics and in its world model |
| [`docs/rigidformer_backbone.md`](docs/rigidformer_backbone.md) | RigidFormer world-model backbone: design, speed, validation |
| [`docs/blinkmimic.md`](docs/blinkmimic.md) | BlinkMimic: its relation to SuperTrack and SuperMimic, its changes as options |
| [`docs/algorithms/xmimic.md`](docs/algorithms/xmimic.md) | XMimic: why it is fast, what carries over to this library (measured), and its techniques as options |
| [`docs/algorithms/nablamimic.md`](docs/algorithms/nablamimic.md) | NablaMimic: running its code, its evaluation beside this library's |
| [`docs/algorithms/nablapo.md`](docs/algorithms/nablapo.md) | NablaPO: running its code, its evaluation, where an update's time goes |
| [`docs/hoi_design.md`](docs/hoi_design.md), [`docs/hdmi_task_spec.md`](docs/hdmi_task_spec.md) | human-object interaction: design, and HDMI's task as implemented, with references into HDMI's code |
| [`docs/musclevae_design.md`](docs/musclevae_design.md) | MuscleVAE: simulator, muscle model, policy port, validation |
| [`docs/nedo.md`](docs/nedo.md) | Deformable interaction: Newton `SolverNeDO` beside `SolverVBD` and standalone `zhojyu/nedo` |
| [`docs/libuipc.md`](docs/libuipc.md), [`docs/libuipc_seeds.md`](docs/libuipc_seeds.md) | Multiphysics IPC world models on `libuipc`: RigidFormer beside MLP across rods, ABD+FEM stacks, robot hand grasping and cloth draping, at equal steps and at equal training time; every seed |
| [`docs/multibody_contact.md`](docs/multibody_contact.md) | Multi-body contact: RigidFormer beside MLP on MuJoCo scenes with varying object counts and CEM MPC |
| [`docs/coverage.md`](docs/coverage.md) | everything the library covers, one line each with its link |

<details>
<summary><b>Repository layout</b></summary>

| Path | What |
|---|---|
| `ndm_gym/core/` | rotations, differentiable articulation FK, MLPs, running normalizers, Muon |
| `ndm_gym/robots/` | Unitree G1 29-DoF spec (`g1.py`); MuscleVAE's character and muscles (`musclevae_char.py`, `muscles.py`); dexterous hands on a floating palm (`hands.py`); objects (`objects.py`); a racing quadrotor (`quadrotor.py`); robomimic's scenes (`robomimic_scenes.py`); ACT's ALOHA scenes (`aloha_scenes.py`); MIMIC-MJX's animals (`animals.py`) |
| `ndm_gym/motion/` | motion library (50 Hz goals) and loaders (`sources/lafan1.py`, `hoi.py`, `musclevae.py`, `interhuman.py`, `spider.py`, `drone_racing.py`, `robomimic.py`, `mimic_mjx.py`, `aloha.py`) |
| `ndm_gym/sim/` | Isaac Lab 3 + MuJoCo-Warp tracking simulator, one or two G1s (`rigid/isaaclab_mjwarp.py`); HDMI's scenes (`rigid/hdmi_sim.py`); MuscleVAE on Newton (`rigid/muscle_sim.py`); a hand and an object on MuJoCo-Warp (`rigid/hand_sim.py`); a quadrotor on MuJoCo-Warp (`rigid/quadrotor_sim.py`); robomimic's scenes on MuJoCo-Warp (`rigid/robomimic_sim.py`); an animal on MuJoCo-Warp (`rigid/animal_sim.py`); Isaac Lab's launcher; RoboKit's simulator on a world model and its recordings (`robokit_ndm.py`, `robokit_rec.py`); mbrl-lib's environments on a world model (`mbrl_envs.py`, `mbrl_ndm.py`) |
| `ndm_gym/tasks/` | `tracking.py` (SuperMimic's setup), `contact.py`; `hdmi.py`, `hdmi_tasks.py` (HDMI's 13 tasks); `muscle_tracking.py`; `hand_tracking.py`; `quadrotor_tracking.py`; `robomimic_tracking.py`; `animal_tracking.py` |
| `ndm_gym/worldmodels/` | `accel.py` (SuperTrack), `increment.py` (SuperMimic), `semi_implicit.py` (BlinkMimic), `rigidformer.py` (backbone), `hoi.py`, `muscle.py`, `hand.py`, `quadrotor.py`, `animal.py`, `mjcf.py` (MuJoCo models in generalized coordinates); inference copies (`g1_infer.py`) |
| `ndm_gym/kernels/` | fused Triton kernels: RigidFormer blocks (inference, training), muscle geometry |
| `ndm_gym/policies/` | tracking policy and critic; HOI, muscle, hand and quadrotor policies; MuscleVAE's released policy (`musclevae_pretrained.py`) |
| `ndm_gym/algos/` | `common.py` (world-model fitting, imagination starts), `supertrack.py`, `supermimic.py`, `blinkmimic.py`, `eprobe.py`, `xmimic.py`, `layouts.py`, `hoi_algos.py`, `muscle_algos.py`, `hand_algos.py`, `quadrotor_algos.py`, `robomimic_algos.py`, `animal_algos.py`, `ppo_hoi.py` |
| `ndm_gym/wmbench/` | offline world-model benchmark; NDM throughput against physics (`speed_hoi.py`, `speed_muscles.py`, `speed_pair.py`, `speed_quadrotor.py`); RoboKit's and mbrl-lib's recordings, fits, timing and plans (`collect_robokit.py`, `fit_mjcf.py`, `speed_mjcf.py`, `plan_robokit.py`, `collect_mbrl.py`, `plan_mbrl.py`, `speed_mbrl.py`) |
| `ndm_gym/train.py`, `ndm_gym/evaluate.py` | `ndm-train`, `ndm-eval`; `train_hoi.py`, `train_ppo_hoi.py`, `evaluate_hoi.py`; `train_muscles.py`; `train_hand.py`, `evaluate_hand.py`; `train_quadrotor.py`, `evaluate_quadrotor.py`; `train_robomimic.py`, `evaluate_robomimic.py`; `train_animal.py`, `evaluate_animal.py` |
| `scripts/`, `tools/` | install and launch scripts; rendering, plots, ablation tables, diagnostics |
| `benchmarks/` | studies run with the library: results, ablations, speed |
| `docs/` | guides, the API reference and the design documents (`mkdocs.yml`) |
| `tests/` | equivalence tests against the upstream code, component tests |
| `third_party/supermimic` | upstream checkout (submodule) for the equivalence tests |
| `third_party/pmm` | PMM's code and released networks (submodule) for `benchmarks/pmm_locomotion`; left out of `git clone --recursive`, checked out by `benchmarks/pmm_locomotion/download.sh` |

</details>

## 🧪 Development

```bash
python -m pytest tests          # CPU; the equivalence tests compare against third_party/supermimic
```

## 🤝 Contributors

<table align="center">
<tr>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/Frank-ZY-Dou">
    <img src="https://avatars.githubusercontent.com/u/85669675?s=144" width="64" height="64" alt=""><br>
    <sub><b>Zhiyang Dou</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/Evergreen0929">
    <img src="https://avatars.githubusercontent.com/u/90333984?s=144" width="64" height="64" alt=""><br>
    <sub><b>Jingdong Zhang</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/gaodechen">
    <img src="https://avatars.githubusercontent.com/u/2103562?s=144" width="64" height="64" alt=""><br>
    <sub><b>Dechen Gao</b></sub>
  </a>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="6" width="291">
  <a href="https://github.com/shanemankiw">
    <img src="https://avatars.githubusercontent.com/u/34244000?s=144" width="64" height="64" alt=""><br>
    <sub><b>Jionghao Wang</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="6" width="291">
  <a href="https://github.com/YIFANK">
    <img src="https://avatars.githubusercontent.com/u/84063730?s=144" width="64" height="64" alt=""><br>
    <sub><b>Yifan Kang</b></sub>
  </a>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/annamei1">
    <img src="https://avatars.githubusercontent.com/u/55323084?s=144" width="64" height="64" alt=""><br>
    <sub><b>Anna Mei</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/fangjw-0722">
    <img src="https://avatars.githubusercontent.com/u/74236567?s=144" width="64" height="64" alt=""><br>
    <sub><b>Jiawei Fang</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/lauyihong">
    <img src="https://avatars.githubusercontent.com/u/91640327?s=144" width="64" height="64" alt=""><br>
    <sub><b>Sakai</b></sub>
  </a>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="6" width="291">
  <a href="https://github.com/Shimingyi">
    <img src="https://avatars.githubusercontent.com/u/7709951?s=144" width="64" height="64" alt=""><br>
    <sub><b>Rubbly</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="6" width="291">
  <a href="https://github.com/Yzmblog">
    <img src="https://avatars.githubusercontent.com/u/51486172?s=144" width="64" height="64" alt=""><br>
    <sub><b>Zhengming Yu</b></sub>
  </a>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/annadeng8">
    <img src="https://avatars.githubusercontent.com/u/109196929?s=144" width="64" height="64" alt=""><br>
    <sub><b>Anna Deng</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/SherlockZhang666">
    <img src="https://avatars.githubusercontent.com/u/142213135?s=144" width="64" height="64" alt=""><br>
    <sub><b>Hangxing Zhang</b></sub>
  </a>
</td>
<td align="center" valign="top" colspan="4" width="185">
  <a href="https://github.com/TimSong412">
    <img src="https://avatars.githubusercontent.com/u/58266284?s=144" width="64" height="64" alt=""><br>
    <sub><b>Yunzhou Song</b></sub>
  </a>
</td>
</tr>
</table>

<details>
<summary>Merged contributions</summary>

- [Dechen Gao](https://github.com/gaodechen): the hand-object task with SuperMimic on it, the Allegro and the Inspire
  hand, two hands in one state and five more tasks ([#2](https://github.com/Frank-ZY-Dou/ndm-gym/pull/2),
  [#6](https://github.com/Frank-ZY-Dou/ndm-gym/pull/6), [#15](https://github.com/Frank-ZY-Dou/ndm-gym/pull/15),
  [#18](https://github.com/Frank-ZY-Dou/ndm-gym/pull/18)); NablaPO's own code timed on LAFAN1
  ([#20](https://github.com/Frank-ZY-Dou/ndm-gym/pull/20)) and the hand tasks for it on NablaEngine
  ([#23](https://github.com/Frank-ZY-Dou/ndm-gym/pull/23)).
- [Zhengming Yu](https://github.com/Yzmblog): quadrotor trajectory tracking on Race Against the Machine's flights
  ([#7](https://github.com/Frank-ZY-Dou/ndm-gym/pull/7)).
- [Yifan Kang](https://github.com/YIFANK): native Adroit Door tracking with SuperTrack and SuperMimic
  ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)); native Adroit Pen, Hammer and Relocate tracking
  ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11)).
- [Anna Mei](https://github.com/annamei1): two Wuji Hand 2 hands playing Eden's *Ode to Joy* on MuJoCo-Warp, with
  SuperTrack and SuperMimic ([#9](https://github.com/Frank-ZY-Dou/ndm-gym/pull/9)).
- [Jionghao Wang](https://github.com/shanemankiw): quadruped motion tracking: a Unitree Go2 on the Lifelike Labrador motion
  capture ([#4](https://github.com/Frank-ZY-Dou/ndm-gym/pull/4), [#14](https://github.com/Frank-ZY-Dou/ndm-gym/pull/14));
  humanoid motion tracking on MuJoCo-Warp: a Unitree H1 on LAFAN1 ([#12](https://github.com/Frank-ZY-Dou/ndm-gym/pull/12)).
- [Jingdong Zhang](https://github.com/Evergreen0929): manipulation demonstration tracking, Panda arms on robomimic's Lift,
  Square and Transport ([#10](https://github.com/Frank-ZY-Dou/ndm-gym/pull/10)); animal motion tracking on MIMIC-MJX's
  data: a rat, a fruit fly and a stick insect ([#8](https://github.com/Frank-ZY-Dou/ndm-gym/pull/8)).
- [Jiawei Fang](https://github.com/fangjw-0722): the hand clips' download tool checks a cached file against the pinned
  revision's checksum before reusing it ([#21](https://github.com/Frank-ZY-Dou/ndm-gym/pull/21)).
- [Sakai](https://github.com/lauyihong) contributed the Panda drawer, guided folding door and passage tests
  ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)).
- [Rubbly](https://github.com/Shimingyi) contributed PMM's real-time locomotion on the CPU, from PMM's own code
  ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).

</details>

## 📄 Papers and repositories

Everything the library covers (methods, simulators, data, robot models, tools), one line each with its link:
[`docs/coverage.md`](docs/coverage.md).

Implemented:
- **SuperTrack:** L. Fussell, K. Bergamin, D. Holden. *SuperTrack: Motion Tracking for Physically Simulated Characters
  using Supervised Learning.* ACM Transactions on Graphics 40(6), 2021. [DOI](https://doi.org/10.1145/3478513.3480527)
- **SuperMimic:** Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath. *SuperMimic: Scaling
  Humanoid Whole-Body Control with One Differentiable World Model.* CoRL 2026. [arXiv:2610.28480](https://arxiv.org/abs/2610.28480) ·
  [code](https://github.com/HybridRobotics/supermimic) · [project page](https://supermimic.github.io)
- **BlinkMimic** (code, no paper): F. Chen. *BlinkMimic: Whole-Body Motion Tracking for the Unitree G1 in Minutes on One
  GPU.* 2026. [code](https://github.com/fuyichen0725/blinkmimic) · built on InstantTrack
  ([code](https://github.com/Huy-Quang-Dao/instantTrack))
- **XMimic** (the options of [`docs/algorithms/xmimic.md`](docs/algorithms/xmimic.md)): N. Bohlinger, J. Peters. *XMimic and XSoma:
  Learning Humanoid Motion Tracking and Locomotion in Under a Minute.* arXiv preprint, 2026.
  [arXiv:2611.20452](https://arxiv.org/abs/2611.20452) · [code](https://github.com/nico-bohlinger/xmimic)
- **RigidFormer:** Z. Dou, M. Guo, H. Wu, D. Roble, T. Stuyck, W. Matusik. *RigidFormer: Learning Rigid Dynamics using
  Transformers.* NeurIPS 2026. [arXiv:2605.09196](https://arxiv.org/abs/2605.09196) ·
  [project page](https://frank-zy-dou.github.io/projects/RigidFormer/)
- **HDMI** (the human-object interaction tasks): H. Weng, Y. Li, N. Sobanbabu, Z. Wang, Z. Luo, T. He, D. Ramanan,
  G. Shi. *HDMI: Learning Interactive Humanoid Whole-Body Control from Human Videos.* arXiv preprint, 2025.
  [arXiv:2509.16757](https://arxiv.org/abs/2509.16757) · [code](https://github.com/LeCAR-Lab/HDMI)
- **MuscleVAE** (the muscle-actuated character): Y. Feng, X. Xu, L. Liu. *MuscleVAE: Model-Based Controllers of
  Muscle-Actuated Characters.* SIGGRAPH Asia 2023 Conference Papers. [DOI](https://doi.org/10.1145/3610548.3618137) ·
  [arXiv:2312.07340](https://arxiv.org/abs/2312.07340) · [code](https://github.com/wangchek/MuscleVAE_)
- **DiffMimic** (the demonstration replay of `--st_ref_replay`): J. Ren, C. Yu, S. Chen, X. Ma, L. Pan, Z. Liu. *DiffMimic:
  Efficient Motion Mimicking with Differentiable Physics.* ICLR 2023. [arXiv:2304.03274](https://arxiv.org/abs/2304.03274)
- **H2O** and **GMT** (they leave out motions their robot cannot perform, as the H1 task leaves out LAFAN1's
  `fallAndGetUp` clips): T. He, Z. Luo, W. Xiao, C. Zhang, K. Kitani, C. Liu, G. Shi. *Learning Human-to-Humanoid
  Real-Time Whole-Body Teleoperation.* IROS 2024. [arXiv:2403.04436](https://arxiv.org/abs/2403.04436) · Z. Chen, M. Ji,
  X. Cheng, X. Peng, X. B. Peng, X. Wang. *GMT: General Motion Tracking for Humanoid Whole-Body Control.* arXiv
  preprint, 2025. [arXiv:2506.14770](https://arxiv.org/abs/2506.14770)

Data:
- **LAFAN1** (motions and the held-out split, subject 5): F. G. Harvey, M. Yurick, D. Nowrouzezahrai, C. Pal. *Robust
  Motion In-betweening.* ACM Transactions on Graphics 39(4), 2020. [DOI](https://doi.org/10.1145/3386569.3392480)
- **LAFAN1 Retargeting Dataset** (LAFAN1 on the G1 and on the H1, and the robots' URDFs that `tools/download_data.sh`
  and `tools/download_h1.sh` fetch):
  [Hugging Face](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
- **InterHuman** (the two-person clip): H. Liang, W. Zhang, W. Li, J. Yu, L. Xu. *InterGen: Diffusion-Based
  Multi-human Motion Generation Under Complex Interactions.* International Journal of Computer Vision 132(9), 2024.
  [DOI](https://doi.org/10.1007/s11263-024-02042-6) · [data](https://github.com/tr3e/InterGen)
- **SMPL** (the body model of InterHuman's clips, read by `tools/convert_interhuman.py` from the user's licensed copy):
  M. Loper, N. Mahmood, J. Romero, G. Pons-Moll, M. J. Black. *SMPL: A Skinned Multi-Person Linear Model.* ACM
  Transactions on Graphics 34(6), 2015. [DOI](https://doi.org/10.1145/2816795.2818013)
- **OMOMO** (the clip of RoboKit's G1 box carrying, as InterMimic processed it): J. Li, J. Wu, C. K. Liu. *Object Motion
  Guided Human Motion Synthesis.* ACM Transactions on Graphics 42(6), 2023. [DOI](https://doi.org/10.1145/3618333) ·
  [code](https://github.com/lijiaman/omomo_release)
- **InterMimic:** S. Xu, H. Y. Ling, Y.-X. Wang, L.-Y. Gui. *InterMimic: Towards Universal Whole-Body Control for
  Physics-Based Human-Object Interactions.* CVPR 2025. [arXiv:2502.20390](https://arxiv.org/abs/2502.20390) ·
  [project page](https://sirui-xu.github.io/InterMimic/)
- **OmniRetarget** (the motion of RoboKit's G1 climbing): L. Yang, X. Huang, Z. Wu, A. Kanazawa, P. Abbeel,
  C. Sferrazza, C. K. Liu, R. Duan, G. Shi. *OmniRetarget: Interaction-Preserving Data Generation for Humanoid
  Whole-Body Loco-Manipulation and Scene Interaction.* ICRA 2026. [DOI](https://doi.org/10.1109/ICRA57385.2026.11696487) ·
  [arXiv:2509.26633](https://arxiv.org/abs/2509.26633) · [Holosoma](https://github.com/amazon-far/holosoma)
- **SPIDER** (the hands' clips and its models of the XHand, the Allegro hand and the Inspire hand; the G1 scene of RoboKit's G1 examples): C. Pan et al. *SPIDER: Scalable
  Physics-Informed DExterous Retargeting.* IROS 2026. [DOI](https://doi.org/10.1109/IROS61738.2026.11776456) ·
  [arXiv:2511.09484](https://arxiv.org/abs/2511.09484) ·
  [code](https://github.com/facebookresearch/spider) · [data](https://huggingface.co/datasets/retarget/retarget_full) ·
  [examples](https://huggingface.co/datasets/retarget/retarget_example)
- **Race Against the Machine** (the quadrotor's flights and its specification): M. Bosello, D. Aguiari, Y. Keuter,
  E. Pallotta, S. Kiade, G. Caminati, F. Pinzarrone, J. Halepota, J. Panerati, G. Pau. *Race Against the Machine: A
  Fully-Annotated, Open-Design Dataset of Autonomous and Piloted High-Speed Flight.* IEEE Robotics and Automation Letters
  9(4), 2024. [DOI](https://doi.org/10.1109/LRA.2024.3371288) · [arXiv:2311.02667](https://arxiv.org/abs/2311.02667) ·
  [data](https://github.com/tii-racing/drone-racing-dataset)
- **On Your Own** (the professional pilot's race-track flights, released with it in the data's v3.0.0): M. Bosello,
  F. Pinzarrone, S. Kiade, D. Aguiari, Y. Keuter, A. AlShehhi, G. Caminati, K. L. Wong, K. S. Chou, J. Halepota,
  F. Alneyadi, J. Panerati, G. Pau. *On Your Own: Pro-Level Autonomous Drone Racing in Uninstrumented Arenas.* IEEE
  Robotics and Automation Letters 11(3), 2026. [DOI](https://doi.org/10.1109/LRA.2026.3653405) ·
  [data v3.0.0](https://github.com/tii-racing/drone-racing-dataset/releases/tag/v3.0.0)
- **Lifelike agility and play** (the Labrador's motion capture of quadruped tracking): L. Han, Q. Zhu, J. Sheng, C. Zhang,
  T. Li, Y. Zhang, H. Zhang, Y. Liu, C. Zhou, R. Zhao, J. Li, Y. Zhang, R. Wang, W. Chi, X. Li, Y. Zhu, L. Xiang, X. Teng,
  Z. Zhang. *Lifelike Agility and Play in Quadrupedal Robots using Reinforcement Learning and Generative Pre-trained
  Models.* Nature Machine Intelligence 6, 787-798, 2024. [DOI](https://doi.org/10.1038/s42256-024-00861-3) ·
  [arXiv:2308.15143](https://arxiv.org/abs/2308.15143) · [code and data](https://github.com/Tencent-RoboticsX/lifelike-agility-and-play)
- **robomimic** (the manipulation demonstrations): A. Mandlekar, D. Xu, J. Wong, S. Nasiriany, C. Wang, R. Kulkarni,
  L. Fei-Fei, S. Savarese, Y. Zhu, R. Martín-Martín. *What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation.* CoRL 2021. [arXiv:2108.03298](https://arxiv.org/abs/2108.03298) ·
  [code](https://github.com/ARISE-Initiative/robomimic) · [data](https://huggingface.co/datasets/robomimic/robomimic_datasets)
- **robosuite** (the scenes of robomimic's demonstrations, their assets and success tests): Y. Zhu, J. Wong, A. Mandlekar,
  R. Martín-Martín, A. Joshi, K. Lin, A. Maddukuri, S. Nasiriany, Y. Zhu. *robosuite: A Modular Simulation Framework and
  Benchmark for Robot Learning.* arXiv preprint, 2020. [arXiv:2009.12293](https://arxiv.org/abs/2009.12293) ·
  [code](https://github.com/ARISE-Initiative/robosuite) (v1.5.0)
- **ALOHA and ACT** (the bimanual scenes and the scripted policies of their demonstrations): T. Z. Zhao, V. Kumar,
  S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS 2023.
  [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) · [code](https://github.com/tonyzhaozh/act) ·
  [project](https://tonyzhaozh.github.io/aloha/)
- **MIMIC-MJX** (the animal clips, the bodies' edits and terminations): Zhang, Yang et al. *MIMIC-MJX: Neuromechanical
  Emulation of Animal Behavior.* arXiv preprint, 2025. [arXiv:2511.20532](https://arxiv.org/abs/2511.20532) ·
  [data](https://huggingface.co/datasets/talmolab/MIMIC-MJX) · [bodies](https://github.com/talmolab/vnl-playground)
  (the fruit fly: [flybody](https://github.com/TuragaLab/flybody))
- **HRDexDB**, **OakInk** and **DexYCB** (the demonstrations SPIDER retargets for the hands' clips): J. Lim, T. Ha, S. Cha,
  K. Cho, M. Choi, S. Jeon, J. Kim, B. Kim, H. Joo. *HRDexDB: A 4D Dexterous Grasping Dataset Across Human and Multiple
  Robot Embodiments.* arXiv preprint, 2026. [arXiv:2604.14944](https://arxiv.org/abs/2604.14944) · L. Yang, K. Li,
  X. Zhan, F. Wu, A. Xu, L. Liu, C. Lu. *OakInk: A Large-Scale Knowledge Repository for Understanding Hand-Object
  Interaction.* CVPR 2022. [arXiv:2203.15709](https://arxiv.org/abs/2203.15709) · Y.-W. Chao et al. *DexYCB: A
  Benchmark for Capturing Hand Grasping of Objects.* CVPR 2021. [arXiv:2104.04631](https://arxiv.org/abs/2104.04631)
- **OakInk2** and **GigaHands** (the demonstrations SPIDER retargets for stir beaker, pour tube and making tea): X. Zhan,
  L. Yang, Y. Zhao, K. Mao, H. Xu, Z. Lin, K. Li, C. Lu. *OAKINK2: A Dataset of Bimanual Hands-Object Manipulation in
  Complex Task Completion.* CVPR 2024. [arXiv:2403.19417](https://arxiv.org/abs/2403.19417) ·
  [project page](https://oakink.net/v2) · [data](https://huggingface.co/datasets/kelvin34501/OakInk-v2) (CC BY-SA 4.0) ·
  R. Fu, D. Zhang, A. Jiang, W. Fu, A. Funk, D. Ritchie, S. Sridhar. *GigaHands: A Massive Annotated Dataset of Bimanual
  Hand Activities.* CVPR 2025. [arXiv:2412.04244](https://arxiv.org/abs/2412.04244) ·
  [data](https://github.com/brown-ivl/GigaHands) (CC BY-NC 4.0)
- **MASS** (MuscleVAE's skeleton and the bone meshes of our renders): S. Lee, M. Park, K. Lee, J. Lee. *Scalable
  Muscle-Actuated Human Simulation and Control.* ACM Transactions on Graphics 38(4), 2019.
  [DOI](https://doi.org/10.1145/3306346.3322972) · [code](https://github.com/lsw9021/MASS)
- **DAPG** (the Adroit door, pen, hammer and relocate demonstrations): A. Rajeswaran, V. Kumar, A. Gupta, G. Vezzani, J. Schulman, E. Todorov,
  S. Levine. *Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations.* RSS 2018.
  [arXiv:1709.10087](https://arxiv.org/abs/1709.10087) · [code and demonstrations](https://github.com/aravindr93/hand_dapg)
- **Eden** (the piano task: its *Ode to Joy* arrangement, framewise scoring and keyboard assets): Eden Authors. *Eden:
  One Task Definition from Simulation to Real Robots.* 2026. [code](https://github.com/embodied-ai-nexus/Eden) ·
  [assets](https://huggingface.co/datasets/Kashu7100/eden_assets)

Robot models:
- **Unitree G1:** Unitree Robotics. [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (`robots/g1_description`,
  BSD-3-Clause)
- **Unitree H1** (humanoid tracking on MuJoCo-Warp): Unitree Robotics.
  [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (`robots/h1_description`, BSD-3-Clause), with the servo
  gains of its H1 training configuration in [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
  (BSD-3-Clause)
- **MuJoCo Menagerie** supplies the Go2 for jumping and tracking, the H1 foot capsules for
  `train_humanoid --foot menagerie` and the Panda for the drawer and folding door.
  K. Zakka, Y. Tassa, MuJoCo Menagerie Contributors. *MuJoCo
  Menagerie: A collection of high-quality simulation models for MuJoCo.* 2022.
  [code](https://github.com/google-deepmind/mujoco_menagerie)
- **unitree_mujoco** (the Go2's joint damping of quadruped tracking; the H1's joint armature and damping of humanoid
  tracking): Unitree Robotics.
  [code](https://github.com/unitreerobotics/unitree_mujoco)
- **mjlab** (the G1 of the differentiable-simulator comparison, as NablaEngine bundles it): K. Zakka, Q. Liao, B. Yi,
  L. Le Lay, K. Sreenath, P. Abbeel. *mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning.* arXiv preprint,
  2026. [arXiv:2601.22074](https://arxiv.org/abs/2601.22074) · [code](https://github.com/mujocolab/mjlab)
- **RoboPianist** (the keyboard model, through Eden's assets): K. Zakka, P. Wu, L. Smith, N. Gileadi, T. Howell, X. B. Peng,
  S. Singh, Y. Tassa, P. Florence, A. Zeng, P. Abbeel. *RoboPianist: Dexterous Piano Playing with Deep Reinforcement
  Learning.* CoRL 2023. [paper](https://proceedings.mlr.press/v229/zakka23a.html) · [code](https://github.com/google-research/robopianist)
- **Wuji Hand 2** (the piano task's hand models, Beta 2): Wuji Technology.
  [code](https://github.com/wuji-technology/wuji-description/tree/v2026.9.11/hand2/hand2_beta2) (release v2026.9.11)
- **Gymnasium-Robotics** (the Adroit hand and its door, pen, hammer and relocate scenes): R. de Lazcano, K. Andreas, J. J. Tai, S. R. Lee,
  J. Terry. *Gymnasium Robotics.* 2024. [code](https://github.com/Farama-Foundation/Gymnasium-Robotics) ·
  [documentation](https://robotics.farama.org/)

Simulation and planning:
- **Isaac Lab:** M. Mittal et al. *Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning.*
  arXiv preprint, 2025. [arXiv:2511.04831](https://arxiv.org/abs/2511.04831)
- **MuJoCo:** E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
  [DOI](https://doi.org/10.1109/IROS.2012.6386109) · [code](https://github.com/google-deepmind/mujoco), with
  [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html)
- **MuJoCo Warp** (Google DeepMind and NVIDIA): [code](https://github.com/google-deepmind/mujoco_warp); the adjoint of its
  pull request [#1535](https://github.com/google-deepmind/mujoco_warp/pull/1535) (*hybrid analytic differentiability*) in
  the differentiable-simulator comparison
- **Newton:** The Newton Contributors. *Newton: GPU-accelerated physics simulation for robotics and simulation research.*
  2025. [code](https://github.com/newton-physics/newton)
- **NeDO** (deformable and rigid-soft interaction backends; [results](docs/nedo.md)): J. Zhou, C. Zhou, J. Cao, M. Macklin,
  A. H. Chen. *Neural Deformable Optimizer.* 2026. [paper](https://zhoujingyu.com/nedo.pdf) ·
  [project page](https://zhoujingyu.com/nedo/) · [code](https://github.com/zhojyu/nedo) ·
  [Newton `SolverNeDO` PR #8](https://github.com/newton-physics/newton-neural/pull/8)
- **Vertex Block Descent (VBD)** (Newton's `SolverVBD` alongside `SolverNeDO`): A. H. Chen, Z. Liu, Y. Yang, C. Yuksel.
  *Vertex Block Descent.* ACM TOG 2024. [arXiv:2403.06321](https://arxiv.org/abs/2403.06321)
- **Divide and Truncate (DAT)** (collision truncation used by NeDO): A. H. Chen, J. Hsu, Y. Ayman, M. Macklin.
  *Divide and Truncate: A Penetration and Inversion Free Framework for Coupled Multi-physics Systems.* 2026.
  [arXiv:2604.15513](https://arxiv.org/abs/2604.15513)
- **libuipc** (multiphysics IPC simulation backend; [results](docs/libuipc.md)): K. Huang et al. *libuipc: Unified
  Incremental Potential Contact Library.* [code](https://github.com/spiriMirror/libuipc) ·
  [samples](https://github.com/spiriMirror/libuipc-samples)
- **StiffGIPC** and **GIPC** (GPU IPC solvers underlying `libuipc`): K. Huang, X. Lu, H. Lin, T. Komura, M. Li.
  *StiffGIPC: Advancing GPU IPC for Stiff Affine-Deformable Simulation.* ACM Transactions on Graphics 44(4), 2025.
  [DOI](https://doi.org/10.1145/3735126) · [arXiv:2411.06224](https://arxiv.org/abs/2411.06224) · K. Huang, F. M. Chitalu,
  H. Lin, T. Komura. *GIPC: Fast and Stable Gauss-Newton Optimization of IPC Barrier Energy.* ACM Transactions on Graphics
  43(2), 2024. [DOI](https://doi.org/10.1145/3643028)
- **IPC:** M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman. *Incremental
  Potential Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics.* ACM Transactions on Graphics 39(4),
  2020. [DOI](https://doi.org/10.1145/3386569.3392425)
- **Steel** (timed beside the G1's world models; LAFAN1's training simulator): Skild AI, in collaboration with NVIDIA.
  *Steel: Scaling Simulation Across Robots, Tasks, and Worlds.* 2026. [post](https://www.skild.ai/blogs/steel) ·
  [code](https://github.com/skild-ai/newton) (Skild AI's Newton fork, run at `baffc2a`) ·
  [documentation](https://github.com/skild-ai/steel)
- **∇Mimic** and its simulator **NablaEngine** (the differentiable-simulator comparison; ∇Mimic's own code timed on
  LAFAN1): W. Lu, Y. Chen. *∇Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation.* arXiv preprint, 2026.
  [arXiv:2610.41654](https://arxiv.org/abs/2610.41654) · [code](https://github.com/sailab-ai/NablaMimic) ·
  [NablaEngine](https://github.com/sailab-ai/NablaEngine)
- **∇PO** (NablaPO; its own code timed on LAFAN1): W. Lu, G. Zhu, W. Lai, Z. Xia, Y. Chen. *∇PO: Ultra-Efficient Policy
  Optimization Through Environment Gradients.* arXiv preprint, 2026. [arXiv:2611.39503](https://arxiv.org/abs/2611.39503) ·
  [code](https://github.com/sailab-ai/NablaPO)
- **Genesis** (timed by NablaEngine's own kit in the differentiable-simulator comparison): Genesis Authors. *Genesis: A
  Generative and Universal Physics Engine for Robotics and Beyond.* 2024. [code](https://github.com/Genesis-Embodied-AI/genesis-world)
- **RoboKit** (the planner and examples of "NDMs in RoboKit's planner"): J. Ye, X. Peng, C. Mc Gartoll, C. Jing, L. Wei,
  J. Chen, X. Zou, X. Wang. *RoboKit: Accelerating Parallel Differentiable Optimization for Robot Learning.* CoRL 2026.
  [code](https://github.com/openrobokit/robokit) · [docs](https://openrobokit.com/docs/robokit/overview/)
- **mbrl-lib** (the controller and tasks of "NDMs in mbrl-lib's planner"): L. Pineda, B. Amos, A. Zhang, N. O. Lambert,
  R. Calandra. *MBRL-Lib: A Modular Library for Model-based Reinforcement Learning.* arXiv preprint, 2021.
  [arXiv:2104.10159](https://arxiv.org/abs/2104.10159) · [code](https://github.com/facebookresearch/mbrl-lib)
- **PETS** (the planner's settings of the cart-pole and the pusher): K. Chua, R. Calandra, R. McAllister, S. Levine. *Deep
  Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models.* NeurIPS 2018.
  [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)
- **PMM** (the real-time locomotion of `benchmarks/pmm_locomotion`, run from its own code): The PMM authors. *PMM:
  Physicalizing the Motion Manifold through Supervised Tracking.* 2026. [arXiv:2612.26671](https://arxiv.org/abs/2612.26671) ·
  [project page](https://physicalizing.github.io/) · [code](https://github.com/physicalizing/PMM); its networks trained on
  [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved) (LAFAN1 on the Geno character of
  [GenoViewPython](https://github.com/orangeduck/GenoViewPython))

Tools:
- **HoloMotion** (its HoloRetarget retargets InterHuman's clip to two G1s): M. Chen et al. *HoloMotion-1 Technical
  Report.* arXiv preprint, 2026. [arXiv:2605.15336](https://arxiv.org/abs/2605.15336) ·
  [code](https://github.com/HorizonRobotics/HoloMotion)
- **HumanoidVerse** and **ProtoMotions** (the H1's servo gains of `train_humanoid --gains tracking`, values only): CMU
  LeCAR Lab. *HumanoidVerse: A Multi-Simulator Framework for Humanoid Robot Sim-to-Real Learning.* 2025.
  [code](https://github.com/LeCAR-Lab/HumanoidVerse) · C. Tessler et al. (NVIDIA). ProtoMotions.
  [code](https://github.com/NVlabs/ProtoMotions)
- **supermimic_vibed** (the code this library started from): C. Zhang. An unofficial SuperMimic reproduction, 2026.
  [code](https://github.com/zita-ch/supermimic_vibed)
- **supermimic-quadruped** (its `quadmotion` retargets the Labrador's motion capture to the Go2, run from the user's
  checkout): Y. Liu, Houserz. SuperMimic on quadruped robots, 2026. [code](https://github.com/Houserz/supermimic-quadruped)

## 📝 Citation

```bibtex
@misc{ndmgym2026,
  title        = {NDM Gym: Neural Dynamics Modeling Gym},
  author       = {{NDM Gym Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Frank-ZY-Dou/ndm-gym}}
}
```

## 📜 License and Acknowledgments

MIT ([`LICENSE`](LICENSE)).

- **Code:** started from [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) @ `ee0608f` (MIT,
  Chong Zhang), an unofficial SuperMimic reproduction written before
  [SuperMimic's official code](https://github.com/HybridRobotics/supermimic) (Apache-2.0) was released. BlinkMimic's
  options are ported from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (MIT, Fuyi Chen), derived from
  [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (MIT, Huy-Quang-Dao); their notices are in the ported
  files and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Simulators:** Isaac Lab (BSD-3-Clause), Newton, Steel (Skild AI's Newton fork) and MuJoCo Warp (Apache-2.0) are used
  unmodified.
- **LAFAN1:** the motions (Ubisoft La Forge, CC BY-NC-ND 4.0) and their G1 retargets (Hugging Face
  [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)), which
  stay under that license, are downloaded by `tools/download_data.sh` and not redistributed.
- **The G1:** its description (URDF, meshes) is BSD-3-Clause (Unitree).
- **HDMI and MuscleVAE** have no license: their files are downloaded at pinned commits by `tools/download_hdmi.sh` and
  `tools/download_musclevae*.sh`, used locally and never committed, and nothing of their code is copied (the task and
  the policy are re-implemented from their papers and documented behavior). The animations of MuscleVAE's character and
  of HDMI's tasks are renders of their clips and models (see [NOTICE](NOTICE)).
- **MASS's bone meshes** (Apache-2.0) are downloaded by `tools/download_mass_meshes.sh`.
- **SPIDER's hand clips** (Hugging Face `retarget/retarget_full` at a pinned revision, Apache-2.0 there; their source
  datasets' and assets' own terms apply) are downloaded by `tools/download_hand_clips.py` and not redistributed.
- **RoboKit and mbrl-lib** (MIT) run from their own checkouts, patched at run time; `ndm_gym/sim/mbrl_envs.py` ports a few
  functions of mbrl-lib, Gymnasium (MIT) and dm_control (Apache-2.0) to batched torch ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **PMM** (MIT, 2026 the PMM authors) runs unmodified from the submodule `third_party/pmm` at a pinned commit, its networks
  and its Geno model included; none of its code is copied. Its networks were trained on LAFAN1-resolved (LAFAN1,
  CC BY-NC-ND 4.0), which is not redistributed; the render of its model is in [NOTICE](NOTICE).
- **InterHuman** (CC BY-NC-SA 4.0) is not redistributed; `tools/convert_interhuman.py` calls HoloMotion's HoloRetarget
  (Apache-2.0) from the user's own installation.
- **Race Against the Machine** (TII Racing, CC BY 4.0): the flights (release v3.0.0, with On Your Own's piloted ones)
  are downloaded, checked and converted by `tools/download_drone_racing.py` and not redistributed; the quadrotor's model
  is written here from the paper's specification.
- **DAPG's demonstrations and Gymnasium-Robotics' Adroit scene** (Apache-2.0 and MIT): obtained by the user, prepared by
  `tools/replay_adroit_door.py` and `tools/prepare_adroit_door.py`, and not redistributed (see [NOTICE](NOTICE)).
- **libuipc and libuipc-samples** (Apache-2.0): used unmodified (`pyuipc==0.0.30`) with scene assets supplied from the
  user's own `libuipc-samples` checkout and not redistributed (see [NOTICE](NOTICE) and
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
