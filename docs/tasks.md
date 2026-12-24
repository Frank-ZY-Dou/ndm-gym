# Tasks

These tasks share the pipeline. Scripts in `tools/` prepare the data; none of the motions are redistributed.

| task | robot or character | simulator | data | command |
|---|---|---|---|---|
| [LAFAN1 motion tracking](tasks/lafan1.md) | Unitree G1, 29 DoF | Isaac Lab 3, MuJoCo-Warp | `tools/download_data.sh` | `ndm-train` |
| [Two G1s](tasks/two_g1s.md), a two-person clip | two Unitree G1s | Isaac Lab 3, MuJoCo-Warp | `tools/convert_interhuman.py` | `ndm-train --motions interhuman --paired` |
| [Human-object interaction](tasks/hoi.md), HDMI's 13 tasks | HDMI's G1 variant | Isaac Lab 3, MuJoCo-Warp | `tools/download_hdmi.sh`, `tools/convert_hdmi.py` | `python -m ndm_gym.train_hoi` |
| [Muscle-actuated character](tasks/muscles.md) | MuscleVAE's character | Newton, MuJoCo-Warp | `tools/download_musclevae.sh`, `tools/convert_musclevae.py` | `python -m ndm_gym.train_muscles` |
| [Hand-object tracking](tasks/hand.md), SPIDER's clips | XHand, Allegro hand or Inspire hand on a floating palm | MuJoCo-Warp | `tools/download_hand_clips.py` | `python -m ndm_gym.train_hand` |
| [Quadrotor trajectory tracking](tasks/quadrotor.md), Race Against the Machine's flights | a 5-inch racing quadrotor | MuJoCo-Warp | `tools/download_drone_racing.py` | `python -m ndm_gym.train_quadrotor` |
| [Adroit Door tracking](tasks/adroit_door.md), a DAPG door-opening demonstration | the Adroit hand, a passive door and latch | MuJoCo on the CPU | `tools/replay_adroit_door.py`, `tools/prepare_adroit_door.py` | `python -m ndm_gym.train_door_full` |
| [Adroit Pen, Hammer and Relocate](tasks/adroit_suite.md) | native Adroit hand, passive manipulated objects | native MuJoCo CPU collection, CUDA learning | `tools/replay_adroit.py`, `tools/prepare_adroit.py` | `python -m ndm_gym.train_adroit` |
| [Wuji Hand piano playing](tasks/wuji_piano.md), Eden's *Ode to Joy* | two floating Wuji Hand 2 hands, 88 passive keys | MuJoCo-Warp | `benchmarks/wuji_piano/download_assets.py` | `benchmarks/wuji_piano/run.sh` |
| [Quadruped motion tracking](tasks/quadruped.md), the Lifelike Labrador motion capture | Unitree Go2 | MuJoCo-Warp | `tools/download_lifelike.sh`, `tools/convert_lifelike.py` | `python -m ndm_gym.train_quadruped` |
| [Manipulation demonstration tracking](tasks/robomimic.md), robomimic's Lift, Square and Transport | one or two Franka Pandas with their grippers | MuJoCo-Warp | `tools/download_robomimic.py` | `python -m ndm_gym.train_robomimic` |
| [Tool use with a Sharpa hand](tasks/sharpa_tool.md), DexToolBench's four hammer tasks | a KUKA iiwa14 with a left Sharpa HA4 hand, a free tool | MuJoCo-Warp | `benchmarks/sharpa_tool_use/build_scene.py` | `python -m ndm_gym.train_sharpa` |
| [Animal motion tracking](tasks/animals.md), MIMIC-MJX's clips | MIMIC-MJX's rat, fruit fly and stick insect | MuJoCo-Warp | `tools/download_mimic_mjx.py` | `python -m ndm_gym.train_animal` |
| [Humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md), 34 LAFAN1 clips | Unitree H1, 19 DoF | MuJoCo-Warp | `tools/download_h1.sh` | `python -m ndm_gym.train_humanoid` |

The world models also stand in for simulators:

| task | bodies | simulator replaced | data | command |
|---|---|---|---|---|
| [RoboKit's planner on a world model](tasks/robokit.md), its MPC examples | Unitree G1, Go2 | MuJoCo Warp, in RoboKit's sampling MPC | recorded from the examples (`wmbench.collect_robokit`) | `python -m ndm_gym.wmbench.plan_robokit` |
| [mbrl-lib's planner on a world model](tasks/mbrl.md), PETS' cart-pole and pusher | mbrl-lib's MuJoCo models | CPU MuJoCo and MuJoCo Warp, in mbrl-lib's CEM controller | recorded from the controller (`wmbench.collect_mbrl`) | `python -m ndm_gym.wmbench.plan_mbrl` |
| [Multi-body contact and CEM planning](multibody_contact.md) | dominoes, a rigid pile and a pusher among blocks | MuJoCo | procedural scenes with 6–32 objects | [training and evaluation](../benchmarks/multibody_contact/README.md) |

## Real-time character control

[PMM's interactive locomotion](tasks/pmm_locomotion.md) runs from its own code on the CPU: a joystick steers its
motion generator, whose plans its tracking policy executes in MuJoCo or in its learned world model.

## Contact mechanics

A Panda [opens a drawer and folds a three-panel door](tasks/folding_doors.md) in CPU MuJoCo.
Scripted motions test whether handle contact alone drives each mechanism.

## Deformable interaction

[Newton and standalone NeDO](nedo.md) cover grasping, draping, folding and stair climbing. The
[high-resolution scenes](nedo.md#high-resolution-high-stiffness-and-multi-layer-newton-scenes-422510201-vertices)
measure the time per frame at a common quality threshold on cloth meshes of up to 10,201 vertices.
