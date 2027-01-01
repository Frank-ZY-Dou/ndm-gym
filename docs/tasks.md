# Tasks

These tasks share the pipeline. Scripts in `tools/` prepare the data; none of the motions are redistributed.

We welcome new tasks. [Start with a one-page plan](../CONTRIBUTING.md#add-a-new-task) in a draft pull request.

### Humanoids

| task, robot or character | simulator |
|---|---|
| [LAFAN1 motion tracking](tasks/lafan1.md)<br><sub>Unitree G1, 29 DoF</sub> | Isaac Lab 3, MuJoCo-Warp |
| [Humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md), 34 LAFAN1 clips<br><sub>Unitree H1, 19 DoF</sub> | MuJoCo-Warp |
| [Two G1s](tasks/two_g1s.md), a two-person clip<br><sub>two Unitree G1s</sub> | Isaac Lab 3, MuJoCo-Warp |
| [Partner dance](tasks/g1_partner_dance.md), two people dancing hand in hand<br><sub>two Unitree G1s, a grip between the held hands</sub> | Isaac Lab 3, MuJoCo-Warp |
| [Human-object interaction](tasks/hoi.md), HDMI's 13 tasks<br><sub>HDMI's G1 variant</sub> | Isaac Lab 3, MuJoCo-Warp |

### Muscles

| task, robot or character | simulator |
|---|---|
| [Muscle-actuated character](tasks/muscles.md)<br><sub>MuscleVAE's character</sub> | Newton, MuJoCo-Warp |

### Hands

| task, robot or character | simulator |
|---|---|
| [Hand-object tracking](tasks/hand.md), SPIDER's clips<br><sub>XHand, Allegro hand or Inspire hand on a floating palm</sub> | MuJoCo-Warp |
| [Adroit Door tracking](tasks/adroit_door.md), a DAPG door-opening demonstration<br><sub>the Adroit hand, a passive door and latch</sub> | MuJoCo on the CPU |
| [Adroit Pen, Hammer and Relocate](tasks/adroit_suite.md)<br><sub>native Adroit hand, passive manipulated objects</sub> | native MuJoCo CPU collection, CUDA learning |
| [Wuji Hand 2 cube reorientation](tasks/wuji_reorientation.md)<br><sub>fixed right hand, one cube</sub> | MuJoCo Warp, MuJoCo |
| [Wuji Hand piano playing](tasks/wuji_piano.md), Eden's *Ode to Joy*<br><sub>two floating Wuji Hand 2 hands, 88 passive keys</sub> | MuJoCo-Warp |

### Arms

| task, robot or character | simulator |
|---|---|
| [Manipulation demonstration tracking](tasks/robomimic.md), robomimic's Lift, Square and Transport<br><sub>one or two Franka Pandas with their grippers</sub> | MuJoCo-Warp |
| [Bimanual demonstration tracking](tasks/aloha.md), ACT's simulated Transfer Cube and Insertion<br><sub>ALOHA's two ViperX 300 S arms with their grippers</sub> | MuJoCo-Warp |
| [Tool use with a Sharpa hand](tasks/sharpa_tool.md), DexToolBench's hammer tasks<br><sub>a KUKA iiwa14 with a left Sharpa HA4 hand, a free tool</sub> | MuJoCo-Warp |

### Quadrupeds and animals

| task, robot or character | simulator |
|---|---|
| [Quadruped motion tracking](tasks/quadruped.md), the Lifelike Labrador motion capture<br><sub>Unitree Go2</sub> | MuJoCo-Warp |
| [Animal motion tracking](tasks/animals.md), MIMIC-MJX's clips<br><sub>MIMIC-MJX's rat, fruit fly and stick insect</sub> | MuJoCo-Warp |

### Drones

| task, robot or character | simulator |
|---|---|
| [Quadrotor trajectory tracking](tasks/quadrotor.md), Race Against the Machine's flights<br><sub>a 5-inch racing quadrotor</sub> | MuJoCo-Warp |

## Objects, cloth, soft bodies

The world models also stand in for simulators:

| task, bodies | simulator replaced |
|---|---|
| [Multi-body contact and CEM planning](multibody_contact.md)<br><sub>dominoes, a rigid pile and a pusher among blocks</sub> | MuJoCo |

## Deformable interaction

[Newton and standalone NeDO](nedo.md) cover grasping, draping, folding and stair climbing. The
[high-resolution scenes](nedo.md#high-resolution-high-stiffness-and-multi-layer-newton-scenes-422510201-vertices)
measure the time per frame at a common quality threshold on cloth meshes of up to 10,201 vertices.

## Contact mechanics

A Panda [opens a drawer and folds a three-panel door](tasks/folding_doors.md) in CPU MuJoCo.
Scripted motions test whether handle contact alone drives each mechanism. SuperTrack and SuperMimic are trained on both.

## Planning and real-time control

| task, bodies | simulator replaced |
|---|---|
| [RoboKit's planner on a world model](tasks/robokit.md), its MPC examples<br><sub>Unitree G1, Go2</sub> | MuJoCo Warp, in RoboKit's sampling MPC |
| [mbrl-lib's planner on a world model](tasks/mbrl.md), PETS' cart-pole and pusher<br><sub>mbrl-lib's MuJoCo models</sub> | CPU MuJoCo and MuJoCo Warp, in mbrl-lib's CEM controller |

## Real-time character control

[PMM's interactive locomotion](tasks/pmm_locomotion.md) runs from its own code on the CPU: a joystick steers its
motion generator, whose plans its tracking policy executes in MuJoCo or in its learned world model.

## Data and commands

The script that prepares each task's data, and the command that runs the task.

- [LAFAN1 motion tracking](tasks/lafan1.md)<br>
  data: `tools/download_data.sh`; command: `ndm-train`
- [Humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md)<br>
  data: `tools/download_h1.sh`; command: `python -m ndm_gym.train_humanoid`
- [Two G1s](tasks/two_g1s.md)<br>
  data: `tools/convert_interhuman.py`; command: `ndm-train --motions interhuman --paired`
- [Partner dance](tasks/g1_partner_dance.md)<br>
  data: `tools/convert_interhuman.py`, `tools/join_hands.py`; command: `ndm-train --motions interhuman --paired --grip --shared_state`
- [Human-object interaction](tasks/hoi.md)<br>
  data: `tools/download_hdmi.sh`, `tools/convert_hdmi.py`; command: `python -m ndm_gym.train_hoi`
- [Muscle-actuated character](tasks/muscles.md)<br>
  data: `tools/download_musclevae.sh`, `tools/convert_musclevae.py`; command: `python -m ndm_gym.train_muscles`
- [Hand-object tracking](tasks/hand.md)<br>
  data: `tools/download_hand_clips.py`; command: `python -m ndm_gym.train_hand`
- [Adroit Door tracking](tasks/adroit_door.md)<br>
  data: `tools/replay_adroit_door.py`, `tools/prepare_adroit_door.py`; command: `python -m ndm_gym.train_door_full`
- [Adroit Pen, Hammer and Relocate](tasks/adroit_suite.md)<br>
  data: `tools/replay_adroit.py`, `tools/prepare_adroit.py`; command: `python -m ndm_gym.train_adroit`
- [Wuji Hand 2 cube reorientation](tasks/wuji_reorientation.md)<br>
  data: [the exported scene](../benchmarks/wuji_reorientation/README.md#export-the-scene-once); command: `python -m ndm_gym.train_wuji_reorientation`
- [Wuji Hand piano playing](tasks/wuji_piano.md)<br>
  data: `benchmarks/wuji_piano/download_assets.py`; command: `benchmarks/wuji_piano/run.sh`
- [Manipulation demonstration tracking](tasks/robomimic.md)<br>
  data: `tools/download_robomimic.py`; command: `python -m ndm_gym.train_robomimic`
- [Bimanual demonstration tracking](tasks/aloha.md)<br>
  data: `tools/make_aloha_demos.py`; command: `python -m ndm_gym.train_robomimic`
- [Quadruped motion tracking](tasks/quadruped.md)<br>
  data: `tools/download_lifelike.sh`, `tools/convert_lifelike.py`; command: `python -m ndm_gym.train_quadruped`
- [Animal motion tracking](tasks/animals.md)<br>
  data: `tools/download_mimic_mjx.py`; command: `python -m ndm_gym.train_animal`
- [Quadrotor trajectory tracking](tasks/quadrotor.md)<br>
  data: `tools/download_drone_racing.py`; command: `python -m ndm_gym.train_quadrotor`
- [Multi-body contact and CEM planning](multibody_contact.md)<br>
  data: procedural scenes with 6–32 objects; command: [training and evaluation](../benchmarks/multibody_contact/README.md)
- [RoboKit's planner on a world model](tasks/robokit.md)<br>
  data: recorded from the examples (`wmbench.collect_robokit`); command: `python -m ndm_gym.wmbench.plan_robokit`
- [mbrl-lib's planner on a world model](tasks/mbrl.md)<br>
  data: recorded from the controller (`wmbench.collect_mbrl`); command: `python -m ndm_gym.wmbench.plan_mbrl`

## By robot or object

Where both algorithms are available, SuperTrack and SuperMimic share the training pipeline for that task.

- **Unitree G1** (29 DoF; Isaac Lab 3 with MuJoCo-Warp): [LAFAN1 motion tracking](tasks/lafan1.md), [two G1s on a two-person clip](tasks/two_g1s.md) and
  [dancing hand in hand](tasks/g1_partner_dance.md), HDMI's
  [human-object interaction](tasks/hoi.md).
- **Muscles:** MuscleVAE's [muscle-actuated character](tasks/muscles.md) (Newton with MuJoCo-Warp).
- **Hands:** [hand-object tracking](tasks/hand.md) with the XHand, the Allegro hand and the Inspire hand (MuJoCo-Warp).
- **Quadrotor:** a racing quadrotor [tracking flown trajectories](tasks/quadrotor.md), autonomous and piloted (MuJoCo-Warp).
- **Adroit hand:** [Door](tasks/adroit_door.md), [Pen, Hammer and Relocate](tasks/adroit_suite.md) tracking of DAPG demonstrations, with each task's native actuators
  (MuJoCo CPU physics and CUDA learning).
- **Quadruped:** a Unitree Go2 [tracking a Labrador's motion capture](tasks/quadruped.md), one clip or all 65 (MuJoCo-Warp).
- **Cube reorientation:** a fixed Wuji Hand 2 [turning a cube to successive targets](tasks/wuji_reorientation.md), trained with SuperMimic
  (MuJoCo-Warp; also scored by Wuji's evaluator in MuJoCo on the CPU).
- **Piano:** two floating Wuji Hand 2 hands [playing Eden's *Ode to Joy*](tasks/wuji_piano.md) on 88 passive keys, with no fingering given
  (MuJoCo-Warp).
- **Manipulation:** one or two Franka Pandas [tracking robomimic's human demonstrations](tasks/robomimic.md) of Lift, Square and Transport, the
  objects with them (MuJoCo-Warp).
- **Bimanual manipulation:** ALOHA's two arms [tracking demonstrations of ACT's scripted policies](tasks/aloha.md)
  on Transfer Cube and Insertion, the objects with them (MuJoCo-Warp).
- **Animals:** MIMIC-MJX's stick insect [tracking its recorded kinematics](tasks/animals.md) (MuJoCo-Warp); its rat and fruit fly in progress.
- **Unitree H1** (19 DoF): [one policy tracking 34 LAFAN1 clips](tasks/humanoid.md) (MuJoCo-Warp, without Isaac Lab).
- **Deformable interaction:** soft-body and cloth grasping, 4,225–10,201-vertex stiff and two-layer cloth drapes, and
  standalone garment folding and stair climbing (Newton and standalone NeDO; [results](nedo.md)).
- **[Multiphysics IPC](libuipc.md):** elastic rods, rigid-soft cube stacks, a 17-link robot hand grasping a free apple, and cloth
  draping over a rigid bunny (`libuipc`; [results](libuipc.md)).
- **Multi-body contact:** toppling dominoes, a mixed rigid pile and pushing a block among clutter with CEM MPC.
  One token per object lets one model run on more objects than it saw in training (MuJoCo; [results](multibody_contact.md)).
- **CPU real-time control:** PMM's released locomotion controller [steered by a joystick](tasks/pmm_locomotion.md), in
  MuJoCo or in its own world model (ONNX Runtime on the CPU).

World models also stand in for the physics inside planners: RoboKit's sampling MPC (G1 box carrying, G1 climbing, Go2
jumping) and mbrl-lib's CEM controller (PETS' cart-pole and pusher) score their candidates on a world model of the task's
MuJoCo model.
