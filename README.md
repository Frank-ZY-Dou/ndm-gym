<div align="center">
<h1>NDM Gym</h1>

<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
<img src="https://img.shields.io/badge/Python-3.12-3776ab" alt="Python 3.12">
<a href="https://github.com/isaac-sim/IsaacLab"><img src="https://img.shields.io/badge/Isaac_Lab-3.0-76b900" alt="Isaac Lab 3.0"></a>
<a href="https://github.com/google-deepmind/mujoco_warp"><img src="https://img.shields.io/badge/MuJoCo_Warp-GPU-0b6fae" alt="MuJoCo Warp"></a>
<a href="https://huggingface.co/frankzydou/ndm-gym"><img src="https://img.shields.io/badge/Weights-Hugging_Face-ffd21e" alt="Weights on Hugging Face"></a>
<a href="https://frank-zy-dou.github.io/ndm-gym/"><img src="https://img.shields.io/badge/Docs-online-2f7d32" alt="Documentation"></a>

**Neural Dynamics Modeling Gym** · World models for controlling physical agents

<a href="https://frank-zy-dou.github.io/projects/NDMGym/">Project page</a> · <a href="https://frank-zy-dou.github.io/ndm-gym/">Documentation</a> ·
<a href="#-speed">Speed</a> · <a href="#-leaderboard">Leaderboard</a> · <a href="#gallery">Gallery</a><br>
<a href="#-transformer-or-mlp">Transformer or MLP</a> · <a href="#-tasks">Tasks</a> · <a href="#-start-here">Start here</a> ·
<a href="#-key-findings">Key findings</a> · <a href="#-news">News</a><br>
<a href="CONTRIBUTING.md#add-a-new-task">Contribute a task</a> · <a href="#-contributors">Contributors</a> · <a href="#-papers-and-repositories">Papers</a> · <a href="#-citation">Citation</a>
</div>

NDM Gym trains neural dynamics models (NDMs) on transitions from physics simulators.
SuperTrack ([Fussell et al., 2021](https://doi.org/10.1145/3478513.3480527)) and SuperMimic ([Liao et al., 2026](https://arxiv.org/abs/2610.28480))
learn policies by backpropagating through model rollouts. We also benchmark the [Robotic World Model](docs/tasks/lafan1.md#rwm-beside-supertrack-and-supermimic)
(RWM, [Li et al., 2025](https://arxiv.org/abs/2501.10100)). RWM trains policies on imagined rollouts without differentiating through the model.

For planning, an NDM can [simulate many candidate trajectories in parallel](docs/speed.md) on a GPU. SuperTrack's and SuperMimic's models step a G1
17.0 and 16.1 times faster than [Steel](https://www.skild.ai/blogs/steel), Skild AI's GPU solver, and 42.4 and 40.2 times faster than MuJoCo Warp in Isaac Lab. All results here are in simulation.

<a name="teaser"></a>
<p align="center"><img src="docs/media/teaser.webp" alt="Two G1s dance hand in hand, a Wuji Hand 2 turns a cube and two ALOHA arms pass a cube. The grid also shows locomotion, manipulation, flight, contact and planning." width="100%"/></p>

<p align="center"><i>Policies are trained inside a learned world model and run in the physics simulator (61 tiles).<br>In the other tiles, a controller runs in its learned model (3), planners search on a learned model (6), and learned dynamics run without a policy (5).</i></p>

<p align="center"><sub><a href="docs/teaser.md">The run and the error behind every tile</a></sub></p>

<details>
<summary><sub>Credits and licenses of the renders</sub></summary>

<p align="center"><sub>Renders of LAFAN1 (© 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0), MuscleVAE, InterHuman boxing and partner dance (CC BY-NC-SA 4.0), SPIDER's hand retargets of HRDexDB, OakInk and DexYCB and of GigaHands (CC BY-NC 4.0), HDMI and RoboKit (with an OMOMO clip), and of PMM's networks, trained on LAFAN1-resolved (LAFAN1 re-solved onto the Geno character), for non-commercial illustration only; of SPIDER's retarget of OakInk2 (CC BY-SA 4.0); and of Race Against the Machine's flights (CC BY 4.0), DAPG's door, pen, hammer and relocate demonstrations in Gymnasium-Robotics' scenes and Eden's <i>Ode to Joy</i> on RoboPianist's keyboard (Apache-2.0) with Wuji Technology's hands (MIT), of Wuji-MJLab's hand and cube (Apache-2.0), of ACT's ALOHA demonstrations and scenes (MIT) with Trossen Robotics' arm meshes (BSD-3-Clause), of robomimic's demonstrations (MIT) in robosuite 1.5.0's scenes (MIT), of mbrl-lib's cart-pole and pusher (MIT), of MIMIC-MJX's clips (MIT) with vnl-playground's stick insect (BSD-3-Clause), and of NeDO's Newton and standalone scenes (Apache-2.0; two-layers uses D-LAYERS assets for non-commercial illustration only); not covered by this repository's MIT license (<a href="NOTICE">see NOTICE</a>).</sub></p>

</details>

<a name="gallery"></a>
<table><tr><td align="center" width="33%"><a href="docs/tasks/g1_partner_dance.md"><img src="docs/media/partner_dance/grid.webp" width="100%" alt="Two G1s turn hand in hand in seven dances"></a><br><sub><b>Two G1s</b> · partner dance</sub></td>
<td align="center" width="33%"><a href="docs/tasks/wuji_reorientation.md"><img src="docs/media/wuji_reorientation/reorientation.webp" width="100%" alt="A Wuji Hand 2 rotates a cube to five targets"></a><br><sub><b>Wuji Hand 2</b> · cube rotation</sub></td>
<td align="center" width="33%"><a href="docs/tasks/aloha.md"><img src="docs/media/aloha/transfer_cube_st.webp" width="100%" alt="One ALOHA arm hands a cube to the other"></a><br><sub><b>ALOHA</b> · cube transfer</sub></td></tr>
<tr><td align="center" width="33%"><a href="docs/tasks/lafan1.md"><img src="docs/media/final/dance1_subject2.webp" width="100%" alt="A G1 tracking LAFAN1's dance1_subject2"></a><br><sub><b>G1</b> · LAFAN1 dance</sub></td>
<td align="center" width="33%"><a href="docs/tasks/hand.md"><img src="docs/media/hand/allegro_supermimic_apple.webp" width="100%" alt="An Allegro hand tracking an apple's motion"></a><br><sub><b>Allegro hand</b> · apple</sub></td>
<td align="center" width="33%"><a href="docs/tasks/wuji_piano.md"><img src="docs/media/wuji_piano/ode.webp" width="100%" alt="Two Wuji hands playing Ode to Joy on a simulated keyboard"></a><br><sub><b>Two Wuji hands</b> · <i>Ode to Joy</i></sub></td></tr>
<tr><td align="center" width="33%"><a href="docs/tasks/animals.md"><img src="docs/media/animals/stick_supermimic.webp" width="100%" alt="A stick insect tracking its recorded kinematics"></a><br><sub><b>Stick insect</b> · recorded kinematics</sub></td>
<td align="center" width="33%"><a href="docs/nedo.md"><img src="docs/media/nedo/grasp_soft_nedo.webp" width="100%" alt="NeDO on Newton's grasp_soft"></a><br><sub><b>Soft body</b> · NeDO's grasp</sub></td>
<td align="center" width="33%"><a href="docs/tasks/robokit.md"><img src="docs/media/robokit/g1_carry.webp" width="100%" alt="A G1 carrying a box, planned on the world model"></a><br><sub><b>Planning</b> · G1 box carrying on a world model</sub></td></tr></table>

<p align="center"><sub>Click a clip for its results. Credits and licenses as under the teaser.</sub></p>

<a name="speedup-tables"></a>

## ⚡ Speed

<p align="center"><img src="docs/media/speedups.webp" alt="Speedups of the neural dynamics models against physics simulators, and of RoboKit's and mbrl-lib's planning on them" width="760"/></p>
<p align="center"><sub>Bars: time per step on the same task, the baseline's at full width, the shortest at one minimum length; 4,096 parallel worlds (Adroit door: 16,384). Planner rows: planning time.<br>Acceleration models are SuperTrack's, increment and semi-implicit models SuperMimic's. RWM's numbers stand beside theirs in the table below.<br>The G1's forward step and gradient: NablaEngine's own scene. The piano: SuperMimic's model is as fast, within 1&nbsp;%; both step what the policy observes, the simulator the full scene.</sub></p>

**How many times faster a step of the world model is than the simulator's on the same task**, for the models of SuperTrack, SuperMimic and
RWM. A step is one control step, covering several physics steps. For RoboKit and mbrl-lib it is the planning time.

| <sub>task and simulator</sub> | <sub>Super&#8203;Track</sub> | <sub>Super&#8203;Mimic</sub> | <sub>RWM</sub> |
|---|---:|---:|---:|
| [G1 on LAFAN1 motions](benchmarks/steel/results.md)<br><sub>Steel</sub> | 17.0× | 16.1× | 3.7×† |
| [G1, another scene](benchmarks/ndm_speed/results.md#nablaengine-beside-the-three-world-models-on-the-g1)<br><sub>Nabla&#8203;Engine</sub> | 11.2× | 11.2× | 2.51×&#8203;† |
| <sub>gradient of a 32-step rollout, Nabla&#8203;Engine</sub> | 9.09× | 9.11× | <sub>not applic&shy;able</sub> |
| [G1 boxing](benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator) †<br><sub>MuJoCo Warp in Isaac Lab</sub> | 74.5× | 71.8× | 21.3× |
| [G1 with an object, HDMI's scenes](benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator) †<br><sub>MuJoCo Warp in Isaac Lab</sub> | 29.1× | 29.6× | 16.6× |
| [Adroit hand, a door](benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)<br><sub>MuJoCo Warp</sub> | 69.7× | 64.3× | 13.2×&#8203;† |
| [Two Pandas, Trans&shy;port](benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator) †<br><sub>MuJoCo Warp</sub> | 765× | 757× | 235× |
| [Two ALOHA arms, Transfer Cube](benchmarks/aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator)&nbsp;†<br><sub>MuJoCo Warp</sub> | 126× | 135× | 29.0× |
| [Stick insect](benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)&nbsp;†<br><sub>MuJoCo Warp</sub> | 46.0× | 46.1× | 11.1× |
| [Racing drone](benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)&nbsp;†<br><sub>MuJoCo Warp</sub> | 22.8× | 22.6× | 1.3× |
| [RoboKit](benchmarks/robokit_ndm/results.md), plan&shy;ning three tasks&nbsp;†<br><sub>the same planner on MuJoCo Warp</sub> | 1.8 to 3.0× | 1.8 to 3.0× | <sub>to come</sub> |
| [mbrl-lib](benchmarks/mbrl_lib/results.md), plan&shy;ning two tasks&nbsp;†<br><sub>the same planner on MuJoCo Warp</sub> | 9.9 and 20.8× | 10.5 and 20.9× | <sub>[see ‡](docs/tasks/mbrl.md#planning-with-a-state-adapter)</sub> |

† Speed not yet optimized. One A100 40GB runs 4,096 worlds per step (Adroit door, 16,384). mbrl-lib ran on an A100 80GB.<br>
‡ With our [state adapter](docs/tasks/mbrl.md#planning-with-a-state-adapter), RWM sped up pusher planning **5.4×** and cart-pole **5.8×**. The adapter took 10.9% of a model step. In separate tests, 7 of 30 and 30 of 30 plans reached the threshold.

- **G1:** Steel is the fastest simulator we measured on these motions. NablaEngine, a differentiable simulator, was timed on its own G1
  scene, not on LAFAN1's motions: those two rows compare speed, not motion. They are over its version 1.1.0, the fastest of the three forms
  we timed. SuperTrack's and SuperMimic's times there are 0.2 % apart and give no order between the two. On the LAFAN1 motions, SuperTrack's
  and SuperMimic's models are 42.4 and 40.2 times faster than MuJoCo Warp in Isaac Lab.
- **First row:** one run on one machine. On another machine, SuperTrack's and SuperMimic's models were 16.9× and 16.1×. Those two run on
  paths engineered for speed, RWM on its authors' code, unmodified.
- **Door, Transport and Transfer Cube:** the simulator was timed from states of each method's own policy; the two times are 4.0 to 6.5 %
  apart. SuperTrack's and SuperMimic's cells are each over their own time, RWM's is over the mean. On the Transfer Cube the two models take
  the same time within 0.4 %; 126× and 135× differ by the simulator's times.
- **RWM:** the authors' step as they wrote it, with an ensemble of five. Its state holds height and tilt, but no horizontal position or
  heading. With the robot's pose moved as in our training, the step takes 2.32 ms (2.0 times faster than Steel). Rewards and observations
  are in no cell. RWM's policy training takes no gradient through the model ([details](docs/speed.md#rwms-step)).
- **RWM on other tasks:** on the door, Transport, the stick insect and the racing drone it has the sizes of our fits to these tasks and
  random weights. A step's time depends on the sizes only. Its network predicts no horizontal position or heading for the stick insect; with
  the pose moved too, a step is 6.5 times faster than the simulator's. Its network predicts no position or heading for the drone; with the
  pose moved too, a step takes longer than the simulator's (0.67×). [Details](docs/speed.md#rwm-on-four-more-tasks).
- **RWM on NablaEngine's scene, two G1s, HDMI's scenes and the Transfer Cube:** random weights at the tasks' sizes. On NablaEngine's scene,
  for two G1s and in two of HDMI's scenes its network predicts no horizontal position or heading; with the pose moved too, the factors are
  1.44, 11.7 and 7.8. [Details](docs/speed.md#rwm-on-two-g1s-hdmis-scenes-and-the-transfer-cube).
- **G1 boxing and HDMI's scenes:** the table gives the MLP, for HDMI's the median of three scenes. With the
  [Transformer](#-transformer-or-mlp), a step is 16.5 times faster than the simulator's for two G1s and 6.3 times for HDMI's scenes, the
  same for both algorithms.

### Time per training iteration

| [G1 partner dance](docs/tasks/g1_partner_dance.md) | Super&#8203;Track | Super&#8203;Mimic |
|---|---:|---:|
| Neither | 146.7 ± 0.6 ms | 129.9 ± 0.2 ms |
| Shared state | 136.5 ± 0.4 ms | 125.9 ± 0.4 ms |
| Grip | 152.1 ± 1.3 ms | 135.7 ± 0.6 ms |
| Shared state and grip | 142.2 ± 0.9 ms | 131.9 ± 0.5 ms |

MLP on one A100 80GB SXM4. Mean ± sample SD of six runs, [two dances](benchmarks/g1_partner_dance/results.md#time) and seeds 6–8.
The [Wuji cube task](docs/tasks/wuji_reorientation.md) reports errors and interactions. The Wuji timing is for piano.

[Every measurement, the piano, and the gradients against MuJoCo Warp and MJX](docs/speed.md#speedup-tables)

<a name="-recommended-settings"></a><a name="-results"></a>

## 🏆 Leaderboard

SuperTrack and SuperMimic train a policy by backpropagating through rollouts that the world model imagines. **SuperTrack** minimizes the
tracking errors, with no reward and no critic. **SuperMimic** maximizes the imagined reward, with a critic beyond the horizon. Both are this
library's re-implementations; their numbers may differ from the authors' own code.

**LAFAN1 on a Unitree G1: one policy for 40 clips** of Ubisoft's motion capture. Return is the reward sum over its maximum, so 0.82 is 82 %
of what is possible. We ran RWM with its authors' unmodified code. The [LAFAN1 training adapter](docs/tasks/lafan1.md#rwm-beside-supertrack-and-supermimic) is not yet public.

|  | <sub>Super&#8203;Track</sub> | <sub>Super&#8203;Mimic</sub> | <sub>RWM</sub> |
|---|---:|---:|---:|
| **fast (to return 0.82)** |  |  |  |
| [minutes](docs/tasks/lafan1_speed.md) on one GPU&nbsp;↓ | 4.13<br><sub>± 0.18</sub> | **3.52**<br><sub>± 0.30</sub> | <sub>not reach&shy;ed</sub> |
| minutes on four GPUs&nbsp;↓ | 1.47<br><sub>± 0.05</sub> | 1.42<br><sub>± 0.09</sub> | – |
| pose error&nbsp;↓<br><sub>there, one GPU, mm</sub> | **22.4**<br><sub>± 0.7</sub> | 27.0<br><sub>± 1.0</sub> | <sub>not reach&shy;ed</sub> |
| **accu&shy;rate (3 h)** |  |  |  |
| [pose error](docs/tasks/lafan1.md), mm&nbsp;↓ | **10.8**<br><sub>± 0.2</sub> | 16.4<br><sub>± 0.3</sub> | 52.0<br><sub>± 2.4</sub> |
| joint angle error, deg&nbsp;↓ | **2.10**<br><sub>± 0.07</sub> | 2.93<br><sub>± 0.04</sub> | 7.33<br><sub>± 0.11</sub> |
| return&nbsp;↑ | 0.899<br><sub>± 0.003</sub> | **0.913**<br><sub>± 0.002</sub> | 0.578<br><sub>± 0.001</sub> |
| failed clips of 40&nbsp;↓ | 0.0<br><sub>± 0.0</sub> | 0.0<br><sub>± 0.0</sub> | 16.0<br><sub>± 0.6</sub> |
| failed clips&nbsp;↓<br><sub>pushed at 2 m/s</sub> | 21.7<br><sub>± 0.6</sub> | **11.7**<br><sub>± 1.5</sub> | – |

↓: lower is better, ↑: higher, –: not measured. Pose error: the bodies' mean distance to the reference with the root's position removed
(root-relative MPJPE). SuperTrack's and SuperMimic's world models are MLPs, RWM's is a recurrent network with an ensemble of five
heads. A100 40GB SXM4 GPUs, three seeds each. **Bold**: the best value, where its range (mean ± standard deviation) overlaps no other.

- None of **RWM's** three runs reaches return 0.82. Trained on to its stopping point, 7.7 ± 0.5 h, the same three runs have a return of
  0.607 ± 0.007, 14.4 ± 0.8 failed clips and a pose error of 54.9 ± 3.1 mm. Its setting was chosen at 6.2 h of training, not at 3 h.
- **Tuning:** SuperTrack had 17 long runs, SuperMimic 18 and RWM 21, four of them with the state it reports. SuperTrack and SuperMimic
  also had 64 and 63 short runs and code engineered for speed ([details](docs/tasks/lafan1.md#rwm-beside-supertrack-and-supermimic)).

**Ten other tasks.** One measure of accuracy each, the position error wherever a task has one, and the training time to a target where
both algorithms were timed to one. HDMI's tasks show their success instead, the dances their hold share.

| <sub>task and measure</sub> | <sub>SuperTrack</sub> | <sub>SuperMimic</sub> |
|---|---:|---:|
| [G1 boxing, one clip](docs/tasks/two_g1s.md)<br><sub>pose error, mm&nbsp;↓</sub> | **14.1**<br><sub>± 0.2</sub> | 16.0<br><sub>± 0.7</sub> |
| <sub>minutes to return 0.88&nbsp;↓</sub> | 3.48<br><sub>± 0.49</sub> | **2.70**<br><sub>± 0.27</sub> |
| [G1 partner dance, seven clips](docs/tasks/g1_partner_dance.md)<br><sub>pose error, world frame, mm&nbsp;↓</sub> | 133.4<br><sub>± 13.6 †</sub> | 156.5<br><sub>± 12.7 †</sub> |
| <sub>hold share, %&nbsp;↑</sub> | 86.6<br><sub>± 5.5 †</sub> | 93.4<br><sub>± 1.1 †</sub> |
| [G1 with an object, HDMI's tasks](docs/tasks/hoi.md)<br><sub>keypoint error over 13 tasks, mm&nbsp;↓</sub> | 26.8 to 87.0 | 67.5 to 152.1 |
| <sub>success on twelve of them&nbsp;↑</sub> | 0.9984 | 0.9977 |
| [Character with 284 muscles](docs/tasks/muscles.md)<br><sub>pose error, heading frame, mm&nbsp;↓</sub> | 35.1<br><sub>± 0.7</sub> | 38.5<br><sub>± 3.4</sub> |
| [Allegro hand, three objects](docs/tasks/hand.md#why-smooth-targets)<br><sub>object error, mm&nbsp;↓</sub> | 2.24 | 3.57 |
| <sub>minutes to the target&nbsp;↓</sub> | 1.72 | 1.02 |
| [Adroit hand, a door](docs/tasks/adroit_door.md)<br><sub>return&nbsp;↑</sub> | **8.165**<br><sub>± 0.054</sub> | 7.927<br><sub>± 0.066</sub> |
| <sub>minutes to 99 % of the doors open&nbsp;↓</sub> | 35.5<br><sub>± 13.6</sub> | **13.1**<br><sub>± 7.9</sub> |
| [Two Pandas, Transport](docs/tasks/robomimic.md)<br><sub>object error, mm&nbsp;↓</sub> | 2.05<br><sub>± 0.14</sub> | 2.68<br><sub>± 0.52</sub> |
| <sub>minutes to the target&nbsp;↓</sub> | **7.90**<br><sub>± 4.45</sub> | 21.93<br><sub>± 7.10</sub> |
| [ALOHA's two arms, Transfer Cube](docs/tasks/aloha.md)<br><sub>object error, mm&nbsp;↓</sub> | 1.16<br><sub>± 0.14</sub> | 1.83<br><sub>± 0.70</sub> |
| <sub>minutes to the target&nbsp;↓</sub> | **1.0**<br><sub>± 0.2</sub> | 11.2<br><sub>± 2.2</sub> |
| [Stick insect](docs/tasks/animals.md)<br><sub>body position error, mm&nbsp;↓</sub> | **0.256**<br><sub>± 0.001</sub> | 0.283<br><sub>± 0.001</sub> |
| [Racing drone](docs/tasks/quadrotor.md)<br><sub>position error, 18 flights, mm&nbsp;↓</sub> | **2.31**<br><sub>± 0.00</sub> | 4.94<br><sub>± 0.12</sub> |
| <sub>minutes to the target, three tracks&nbsp;↓</sub> | 0.32 to 0.38 | 0.67 to 0.71 |

- **Not in the table:** SuperMimic has the lower joint angle error on the muscles and the stick insect, the lower rotation error on the
  drone and the higher return on the two G1s. On ALOHA's second task, Insertion, 8 of SuperTrack's ten runs succeed and none of
  SuperMimic's ten.
- **Runs:** three to six seeds on A100 GPUs (HDMI's tasks on an H100). The muscles use the Transformer, and the rest use the MLP. On the two
  G1s, the Allegro hand, the door (SuperTrack's) and the drone, the accuracy comes from runs set up for accuracy, the time from runs set up
  for speed.
- **Measures:** the heading frame removes the root's position and yaw. A target is return 0.88 on the two G1s, 99 % of the doors open, and
  elsewhere a success rate of 0.99 with the object within 10 mm, or the drone within 20 mm. HDMI's error is the range across its tasks, lower
  for SuperTrack on each. The thirteenth task cannot succeed because its clip outlasts the episode.
- **Hold share:** of the frames in which the reference holds hands, those in which the robots' hands are within 5 cm.
- **†** not final: runs in it reached the cap of 15,000 iterations before the stop rule stopped them. Values with † have no bold.

[Every task and measure, the configurations behind them, and what the errors mean](docs/leaderboard.md)

<a name="-rigidformer-or-mlp"></a>

## 🧱 Transformer or MLP?

Both networks predict the next state from the current state and the action. The **MLP** reads all bodies as one vector, with separate
weights for each body. The **Transformer-based network structure** (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196))
reads one token per body, with the same weights for every body.

**With many objects, the Transformer is clearly more accurate given enough training time. For one robot with plenty of data, the MLP is
enough and faster.** An iteration on one G1 takes 1.4 to 2.6 times as long with the Transformer.

| <sub>task</sub> | <sub>Transformer</sub> | <sub>MLP</sub> |
|---|---:|---:|
| **a scene predicted: error after 32 frames, mm&nbsp;↓** |  |  |
| 6 elastic rods | **3.78**<br><sub>± 1.25</sub> | 29.03<br><sub>± 1.05</sub> |
| 8 dominoes | **28.5**<br><sub>± 2.2</sub> | 77.0<br><sub>± 3.8</sub> |
| 128 falling cubes | **39.04**<br><sub>± 0.55</sub> | 71.59<br><sub>± 3.98</sub> |
| Cloth on a rigid bunny | **37.97**<br><sub>± 0.59</sub> | 66.71<br><sub>± 1.16</sub> |
| Pile of 8 objects | 59.9<br><sub>± 28.5</sub> | 75.9<br><sub>± 2.0</sub> |
| Robot hand and apple | **61.94**<br><sub>± 1.12</sub> | 65.55<br><sub>± 0.81</sub> |
| **a policy trained in the network** |  |  |
| 284 muscles, SuperTrack<br><sub>pose error, heading frame, mm&nbsp;↓</sub> | **35.1**<br><sub>± 0.7</sub> | 38.5<br><sub>± 1.1</sub> |
| 284 muscles, SuperMimic<br><sub>pose error, heading frame, mm&nbsp;↓</sub> | **38.5**<br><sub>± 3.4</sub> | 45.7<br><sub>± 2.5</sub> |
| One G1, 40 clips, SuperTrack<br><sub>return after 3 h&nbsp;↑</sub> | 0.890<br><sub>± 0.003</sub> | **0.899**<br><sub>± 0.003</sub> |
| One G1, 40 clips, SuperMimic<br><sub>return after 3 h&nbsp;↑</sub> | 0.904<br><sub>± 0.002</sub> | **0.913**<br><sub>± 0.002</sub> |

- **Runs:** A100 40GB GPUs. Five seeds for the dominoes and the pile, three for the muscles and the G1, six for the other scenes.
- **Muscles:** the Transformer trained longer, 3 h against 0.9 to 2.0 h, and had nine tuning rounds against four.
- **Two exceptions:** the hand with the apple has 18 bodies, yet the Transformer's error is only 5.5 % lower. The muscles belong to a single body
  plan, yet the Transformer still leads.

Trained on 8 dominoes, the Transformer has an error of 28.7 mm on 32. An MLP trained on 32 has 81.4 mm
([multi-body contact](docs/multibody_contact.md)).

[All tasks, short training times, sizes and limits](docs/rigidformer_and_mlp.md)

<a name="-features"></a>

## 🧩 Tasks

Each group name opens its results side by side. Each task name opens its page: definition, results, clips, commands.

| | tasks |
|---|---|
| **[Humanoids](docs/leaderboard.md#humanoids)** | <a name="lafan1-motion-tracking"></a><a name="training-speed"></a><a name="ndms-beside-steel-the-g1"></a><a name="blinkmimics-options"></a>[LAFAN1 on a G1](docs/tasks/lafan1.md) · <a name="humanoid-motion-tracking-on-mujoco-warp-h1"></a>[LAFAN1 on an H1](docs/tasks/humanoid.md) · <a name="two-g1s-one-two-person-clip"></a>[G1 boxing](docs/tasks/two_g1s.md) · [two G1s holding hands](docs/tasks/g1_partner_dance.md)<br><a name="human-object-interaction-hdmis-tasks"></a><a name="ndms-as-simulators-hdmis-scenes"></a>[human-object interaction](docs/tasks/hoi.md)<br><sub>Isaac Lab 3 with MuJoCo Warp, Steel, MuJoCo Warp</sub> |
| **[Muscles](docs/leaderboard.md#muscles)** | <a name="muscle-actuated-character"></a>[a character with 284 muscles](docs/tasks/muscles.md)<br><sub>Newton with MuJoCo Warp</sub> |
| **[Hands](docs/leaderboard.md#hands)** | <a name="hand-object-tracking"></a>[hand and object](docs/tasks/hand.md) · <a name="adroit-door-tracking"></a>[Adroit Door](docs/tasks/adroit_door.md) · <a name="adroit-pen-hammer-and-relocate-tracking"></a>[Pen, Hammer, Relocate](docs/tasks/adroit_suite.md) · [cube rotation](docs/tasks/wuji_reorientation.md) · <a name="wuji-hand-piano-playing"></a>[piano](docs/tasks/wuji_piano.md)<br><sub>MuJoCo Warp, MuJoCo</sub> |
| **[Arms](docs/leaderboard.md#arms)** | <a name="manipulation-demonstration-tracking"></a>[robomimic's Lift, Square, Transport](docs/tasks/robomimic.md) · <a name="bimanual-demonstration-tracking"></a>[ALOHA's Transfer Cube and Insertion](docs/tasks/aloha.md)<br><sub>MuJoCo Warp</sub> |
| **[Quadrupeds and animals](docs/leaderboard.md#quadrupeds-and-animals)** | <a name="quadruped-motion-tracking"></a>[Unitree Go2](docs/tasks/quadruped.md) (no results yet) · <a name="animal-motion-tracking"></a>[stick insect](docs/tasks/animals.md)<br><sub>MuJoCo Warp</sub> |
| **[Drones](docs/leaderboard.md#drones)** | <a name="quadrotor-trajectory-tracking"></a>[racing quadrotor](docs/tasks/quadrotor.md)<br><sub>MuJoCo Warp</sub> |
| **[Objects, cloth, soft bodies](docs/leaderboard.md#objects-cloth-soft-bodies)** | [many rigid bodies](docs/multibody_contact.md) · <a name="multiphysics-ipc-libuipc"></a>[rods, cubes, cloth](docs/libuipc.md) · [deformables](docs/nedo.md) · <a name="drawer-and-folding-door-checks"></a>[drawer and folding door](docs/tasks/folding_doors.md)<br><sub>MuJoCo, libuipc, Newton, NeDO</sub> |
| **[Planning and real-time control on a world model](docs/leaderboard.md#planning-and-simulation-on-a-world-model)** | <a name="ndms-in-robokits-planner"></a>[RoboKit](docs/tasks/robokit.md) · <a name="ndms-in-mbrl-libs-planner"></a>[mbrl-lib](docs/tasks/mbrl.md) · <a name="pmm-real-time-locomotion"></a>[PMM's locomotion](docs/tasks/pmm_locomotion.md)<br><sub>MuJoCo Warp, MuJoCo</sub> |

[Every task with its robot, world models and algorithms](docs/tasks.md) · [everything covered, one line each](docs/coverage.md)

<a name="-installation"></a><a name="-getting-started"></a><a name="-development"></a>

## 🚀 Start here

Linux with an NVIDIA GPU. The fast configurations reach 82 % of the maximal return after about 4 minutes of training on one A100. The
accurate ones train for 3 h.

```bash
git clone --recursive https://github.com/Frank-ZY-Dou/ndm-gym.git && cd ndm-gym
bash scripts/setup.sh                 # Isaac Lab 3, the motions and the G1
source ~/ndm_gym/venv/bin/activate    # ndm-train and ndm-eval on PATH

ndm-train --config lafan1-supertrack-fast --log_dir logs/st    # or lafan1-supermimic-fast
# in a second terminal: every checkpoint as it is written
ndm-eval --run_dir logs/st --watch
```

For the lowest errors: `lafan1-supertrack-accurate` or `lafan1-supermimic-accurate`.

Next: [videos, push tests and offline world models](docs/quickstart.md), [other installations](docs/installation.md), and each task's
own commands on its page. Trained weights: [Hugging Face](https://huggingface.co/frankzydou/ndm-gym), LAFAN1's for non-commercial use.

The library alone (world models, policies, algorithms; no simulator, no training):
`pip install "ndm_gym @ git+https://github.com/Frank-ZY-Dou/ndm-gym"` ([details](docs/installation.md)).

<a name="-ablations"></a><a name="-drift-over-long-rollouts"></a><a name="-do-learned-simulators-rank-policies-like-the-physics"></a><a name="key-findings"></a>

## 💡 Key findings

- **A step is one network pass.** On the G1 at 4,096 worlds, SuperTrack's and SuperMimic's models take 0.28 and 0.29 ms a step. Steel takes
  4.69 ms, most of it articulation dynamics and collision ([why](docs/speed.md#why-a-world-model-is-faster)).
- **Pose error and return.** On LAFAN1 and on two G1s, SuperTrack has the lower pose error and SuperMimic has the higher return
  ([leaderboard](docs/leaderboard.md)).
- **SuperTrack on LAFAN1.** Without this library's additions to the paper's objective (failure penalty, balance weights, task penalties,
  world-space root terms), an earlier configuration has a return of 0.53 instead of 0.83 and a pose error of 96 instead of 20 mm
  ([findings](docs/findings.md)).
- **SuperMimic on LAFAN1.** Without its critic, an earlier configuration fails on all 40 clips after 3 h. With the critic but without its three
  tuned changes (narrower reward kernels, action noise 0.3 instead of 0.1, random velocity kicks where imagined rollouts start), it fails on
  4.3 and 11.0 more clips under pushes of 1 and 2 m/s ([findings](docs/findings.md)).

**Limits**

- **Drift.** Open loop, SuperTrack's and SuperMimic's models of the G1 are 20 and 23 mm off after 32 steps. After 128 steps, 91 and 93 % of the
  imagined rollouts have fallen. Policies learn only from the first 16 to 100 steps ([drift](docs/drift.md)).
- **Contact.** On the racing drone, which has no contact, a learned model ranks policies like the physics simulator. On the Adroit door,
  with contact, it does so only roughly, and only for policies close to its own training data ([ranking](docs/ranking.md)).
- **Simulation only.** No result here comes from a real robot.

## 🔥 News

**December 2026**

- **Tasks:** results on [HDMI's 13 human-object tasks](docs/tasks/hoi.md), [two G1s dancing hand in hand](docs/tasks/g1_partner_dance.md), a
  [Unitree H1](docs/tasks/humanoid.md) on 34 LAFAN1 clips, and LAFAN1's [four accurate configurations](docs/tasks/lafan1.md) on fresh
  seeds.
- **Objects, cloth, soft bodies:** [deformable interaction](docs/nedo.md), [multiphysics contact](docs/libuipc.md) and
  [multi-body contact](docs/multibody_contact.md), the last two with the Transformer beside an MLP.
- **Speed:** [training on Steel](docs/tasks/lafan1_steel.md) in MuJoCo Warp's place on LAFAN1.
- **Contributed:** NablaPO's own code timed on LAFAN1 and the hand tasks for NablaPO, by [Dechen Gao](https://github.com/gaodechen).
  [A drawer and a folding door](docs/tasks/folding_doors.md) for a Panda, by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26),
  [#28](https://github.com/Frank-ZY-Dou/ndm-gym/pull/28)). SuperTrack and SuperMimic are trained on both.
  [PMM's real-time locomotion](docs/tasks/pmm_locomotion.md) on the CPU, by
  [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)). [ALOHA's two arms](docs/tasks/aloha.md)
  on demonstrations of ACT's two simulated tasks, by [Jingdong Zhang](https://github.com/Evergreen0929)
  ([#16](https://github.com/Frank-ZY-Dou/ndm-gym/pull/16)).
  [A Wuji Hand 2](docs/tasks/wuji_reorientation.md) turning a cube to successive targets, with SuperMimic, by
  [Hangxing Zhang](https://github.com/SherlockZhang666) ([#24](https://github.com/Frank-ZY-Dou/ndm-gym/pull/24)).
- **Corrections:** manipulation tracking reads each run at its best checkpoint up to its stop. Multi-body contact trains until the
  validation error stops falling.

**November 2026**

- **Tasks:** human-object interaction, muscles, two G1s, three hands with objects, a racing quadrotor, Adroit (Door, Pen, Hammer and
  Relocate), a Go2, a piano, robomimic's demonstrations and a stick insect.
- **World models:** the small Transformer on LAFAN1 and on the muscles; models of MuJoCo scenes in generalized coordinates.
- **Simulation and planning:** [throughput against physics](docs/speed.md), and [RoboKit's](docs/tasks/robokit.md) and
  [mbrl-lib's](docs/tasks/mbrl.md) planners on a world model.
- **Training speed:** [return 0.82 on LAFAN1](docs/tasks/lafan1_speed.md) on one and on four GPUs.
- **Contributed:** hands by [Dechen Gao](https://github.com/gaodechen), quadrotor by [Zhengming Yu](https://github.com/Yzmblog), Adroit by
  [Yifan Kang](https://github.com/YIFANK), Go2 by [Jionghao Wang](https://github.com/shanemankiw), piano by
  [Anna Mei](https://github.com/annamei1), robomimic by [Jingdong Zhang](https://github.com/Evergreen0929).
- **Using it:** named configurations, [weights](https://huggingface.co/frankzydou/ndm-gym), a `pip` installation and the
  [documentation site](https://frank-zy-dou.github.io/ndm-gym/).

<details>
<summary>October 2026</summary>

- **First release:** a benchmark covering SuperTrack and SuperMimic on LAFAN1 with a G1, and the
  [Transformer](https://frank-zy-dou.github.io/projects/RigidFormer/) world-model backbone.

</details>

Every entry with its numbers: [news](docs/news.md).

## 📚 Documentation

The site is [frank-zy-dou.github.io/ndm-gym](https://frank-zy-dou.github.io/ndm-gym/).

| page | content |
|---|---|
| [Quickstart](docs/quickstart.md), [installation](docs/installation.md) | training, evaluation, videos, offline fits |
| [Tasks](docs/tasks.md) | every task by group, with its page |
| [Algorithms](docs/algorithms.md) | SuperTrack, SuperMimic, BlinkMimic, XMimic, and how they relate |
| [World models](docs/world_models.md) | the models, the Transformer backbone, MuJoCo models |
| [Simulators](docs/simulators.md) | the physics each task runs on, and models in its place |
| [Leaderboard](docs/leaderboard.md), [settings](docs/settings.md) | every measure, and the configuration to run for each task |
| [Findings](docs/findings.md) | [ablations](docs/ablations.md), [drift](docs/drift.md), [ranking of policies](docs/ranking.md) |
| [Study reports](docs/benchmarks.md) | every study's setup, seeds and records |
| [API reference](https://frank-zy-dou.github.io/ndm-gym/api/) | modules, functions and commands |

## 🤝 Contributors

**We welcome new tasks.** Check the [task list](docs/tasks.md) and [open PRs](https://github.com/Frank-ZY-Dou/ndm-gym/pulls), then open a draft PR with a [one-page plan](CONTRIBUTING.md#add-a-new-task).

<table align="center">
<tr>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/Frank-ZY-Dou"> <img src="https://avatars.githubusercontent.com/u/85669675?s=144" width="64" height="64" alt=""><br> <sub><b>Zhiyang Dou</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/Evergreen0929"> <img src="https://avatars.githubusercontent.com/u/90333984?s=144" width="64" height="64" alt=""><br> <sub><b>Jingdong Zhang</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/annadeng8"> <img src="https://avatars.githubusercontent.com/u/109196929?s=144" width="64" height="64" alt=""><br> <sub><b>Anna Deng</b></sub> </a> </td>
</tr>
<tr>
<td align="center" valign="top" colspan="6" width="291"> <a href="https://github.com/gaodechen"> <img src="https://avatars.githubusercontent.com/u/2103562?s=144" width="64" height="64" alt=""><br> <sub><b>Dechen Gao</b></sub> </a> </td>
<td align="center" valign="top" colspan="6" width="291"> <a href="https://github.com/shanemankiw"> <img src="https://avatars.githubusercontent.com/u/34244000?s=144" width="64" height="64" alt=""><br> <sub><b>Jionghao Wang</b></sub> </a> </td>
</tr>
<tr>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/YIFANK"> <img src="https://avatars.githubusercontent.com/u/84063730?s=144" width="64" height="64" alt=""><br> <sub><b>Yifan Kang</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/lauyihong"> <img src="https://avatars.githubusercontent.com/u/91640327?s=144" width="64" height="64" alt=""><br> <sub><b>Sakai</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/annamei1"> <img src="https://avatars.githubusercontent.com/u/55323084?s=144" width="64" height="64" alt=""><br> <sub><b>Anna Mei</b></sub> </a> </td>
</tr>
<tr>
<td align="center" valign="top" colspan="6" width="291"> <a href="https://github.com/fangjw-0722"> <img src="https://avatars.githubusercontent.com/u/74236567?s=144" width="64" height="64" alt=""><br> <sub><b>Jiawei Fang</b></sub> </a> </td>
<td align="center" valign="top" colspan="6" width="291"> <a href="https://github.com/SherlockZhang666"> <img src="https://avatars.githubusercontent.com/u/142213135?s=144" width="64" height="64" alt=""><br> <sub><b>Hangxing Zhang</b></sub> </a> </td>
</tr>
<tr>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/Shimingyi"> <img src="https://avatars.githubusercontent.com/u/7709951?s=144" width="64" height="64" alt=""><br> <sub><b>Rubbly</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/Yzmblog"> <img src="https://avatars.githubusercontent.com/u/51486172?s=144" width="64" height="64" alt=""><br> <sub><b>Zhengming Yu</b></sub> </a> </td>
<td align="center" valign="top" colspan="4" width="185"> <a href="https://github.com/TimSong412"> <img src="https://avatars.githubusercontent.com/u/58266284?s=144" width="64" height="64" alt=""><br> <sub><b>Yunzhou Song</b></sub> </a> </td>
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
  data: a rat, a fruit fly and a stick insect ([#8](https://github.com/Frank-ZY-Dou/ndm-gym/pull/8));
  bimanual demonstration tracking, ALOHA's two arms on ACT's Transfer Cube and Insertion
  ([#16](https://github.com/Frank-ZY-Dou/ndm-gym/pull/16)).
- [Jiawei Fang](https://github.com/fangjw-0722): the hand clips' download tool checks a cached file against the pinned
  revision's checksum before reusing it ([#21](https://github.com/Frank-ZY-Dou/ndm-gym/pull/21)).
- [Sakai](https://github.com/lauyihong) contributed the Panda drawer, guided folding door and passage tests
  ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)), and the training of SuperTrack and SuperMimic on both
  fixtures ([#28](https://github.com/Frank-ZY-Dou/ndm-gym/pull/28)).
- [Rubbly](https://github.com/Shimingyi) contributed PMM's real-time locomotion on the CPU, from PMM's own code
  ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).
- [Hangxing Zhang](https://github.com/SherlockZhang666) contributed in-hand cube reorientation: a fixed Wuji Hand 2
  turning a cube to successive targets, trained with SuperMimic ([#24](https://github.com/Frank-ZY-Dou/ndm-gym/pull/24)).
- [Anna Deng](https://github.com/annadeng8) contributed partner dancing with a hand hold: two G1s on seven InterHuman
  dances, with a grip between the held hands and one state for the pair, trained with SuperTrack and SuperMimic
  ([#22](https://github.com/Frank-ZY-Dou/ndm-gym/pull/22)).

</details>

## 📄 Papers and repositories

Everything the library covers (methods, simulators, data, robot models, tools), one line each with its link:
[`docs/coverage.md`](docs/coverage.md).

<details>
<summary>63 entries: what is implemented, data, robot models, simulation and planning, tools</summary>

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
- **RWM** (its own code, on LAFAN1 and in the speed table): C. Li, A. Krause, M. Hutter. *Robotic World Model: A Neural
  Network Simulator for Robust Policy Optimization in Robotics.* arXiv preprint, 2025.
  [arXiv:2501.10100](https://arxiv.org/abs/2501.10100) · [its uncertainty-aware version](https://arxiv.org/abs/2504.16680) ·
  [code](https://github.com/leggedrobotics/rsl_rl_rwm) · [Isaac Lab tasks](https://github.com/leggedrobotics/robotic_world_model) ·
  [offline examples](https://github.com/leggedrobotics/robotic_world_model_lite)
- **RigidFormer:** Z. Dou, M. Guo, H. Wu, D. Roble, T. Stuyck, W. Matusik. *RigidFormer: Learning Rigid Dynamics using
  Transformers.* NeurIPS 2026. [arXiv:2605.09196](https://arxiv.org/abs/2605.09196) ·
  [project page](https://frank-zy-dou.github.io/projects/RigidFormer/)
- **HDMI** (the human-object interaction tasks): H. Weng, Y. Li, N. Sobanbabu, Z. Wang, Z. Luo, T. He, D. Ramanan,
  G. Shi. *HDMI: Learning Interactive Humanoid Whole-Body Control from Human Videos.* arXiv preprint, 2025.
  [arXiv:2509.16757](https://arxiv.org/abs/2509.16757) · [code](https://github.com/LeCAR-Lab/HDMI)
- **MuscleVAE** (the muscle-actuated character): Y. Feng, X. Xu, L. Liu. *MuscleVAE: Model-Based Controllers of
  Muscle-Actuated Characters.* SIGGRAPH Asia 2023 Conference Papers. [DOI](https://doi.org/10.1145/3610548.3618137) ·
  [arXiv:2312.07340](https://arxiv.org/abs/2312.07340) · [code](https://github.com/wangchek/MuscleVAE_)
- **Dex-Supermimic** (code, no paper; the cube reorientation's world model draws on its palm-frame state, contact predictions and
  training configuration): X. Wu. *Dex-Supermimic: Reproduction of SuperMimic for Dexterous Hand Manipulation Tasks.* 2026.
  [code](https://github.com/CumulusAlpha/Dex-Supermimic)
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
- **InterHuman** (the two-person clips): H. Liang, W. Zhang, W. Li, J. Yu, L. Xu. *InterGen: Diffusion-Based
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
- **Wuji-MJLab** (the cube reorientation's Wuji Hand 2, cube, success test and evaluator): Wuji Technology.
  [code](https://github.com/wuji-technology/wuji-mjlab/tree/v2026.9.27) (release v2026.9.27, Apache-2.0)
- **ViperX 300 S** (ALOHA's arms: their meshes in ACT's scenes): Trossen Robotics.
  [interbotix_ros_manipulators](https://github.com/Interbotix/interbotix_ros_manipulators) (`interbotix_xsarm_descriptions`,
  BSD-3-Clause)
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
- **HoloMotion** (its HoloRetarget retargets InterHuman's clips to two G1s): M. Chen et al. *HoloMotion-1 Technical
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

</details>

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

<details>
<summary>The code, simulators, data and models used here, with their licenses</summary>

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
- **RWM's code,** [leggedrobotics/rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm) (BSD-3-Clause), runs unmodified from the user's
  own checkout of commit `5d9688892` (7 December 2026); none of it is copied.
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

</details>
