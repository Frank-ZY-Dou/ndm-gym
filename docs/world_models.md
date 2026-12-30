# World models

A world model predicts the next state from the current state, action and simulator context:
s<sub>t+1</sub> = f(s<sub>t</sub>, a<sub>t</sub>, ξ). SuperTrack and SuperMimic train policies by backpropagation through
this differentiable model. All models share an interface (`ndm_gym.worldmodels`):

| | |
|---|---|
| `step(S, a, xi_n)` | the state one control step (20 ms) later |
| `inputs(S, a, xi_n)` | the network's raw inputs |
| `targets(S, S1)` | the regression targets of a transition (they fit the output normalizer) |
| `in_norm`, `out_norm` | running normalizers of the inputs and the targets (`ndm_gym.core.normalizer.RunningNorm`) |

The G1's state (`ndm_gym.state`) is `S = (p, R, v, w, q, qd)`: the pelvis position (3), rotation matrix (3 × 3), world
linear and angular velocity of the pelvis link frame (3 + 3), joint positions and velocities (29 + 29). The context is
`xi = [friction, joint calibration offsets (29), torso center-of-mass offset (3)]`, which `normalize_xi` scales into the
world models' `xi_n`. An action is the normalized joint setpoint sent to the simulator's PD controllers.

## The G1's world models

| | class | predicts | algorithm |
|---|---|---|---|
| SuperTrack's | `worldmodels.accel.AccelWorldModel` | the root's linear and angular accelerations in its frame and the joint accelerations, integrated by semi-implicit Euler (`substeps`, `--st_substeps`) | `--algo supertrack` |
| SuperMimic's | `worldmodels.increment.IncrementWorldModel` | frame-local increments of every state component | `--algo supermimic` |
| BlinkMimic's | `worldmodels.semi_implicit.SemiImplicitIncrementWorldModel` | velocity increments; the positions from the old and new velocities plus learned corrections | `--algo supermimic --wm_structured` (in `--algo blinkmimic`) |

With zero position corrections, a step of BlinkMimic's model equals one of SuperTrack's with 4 substeps
([BlinkMimic](blinkmimic.md#2-how-the-methods-relate)).

## Backbones

Both backbones use the same targets, normalizers, integration and losses.

- **MLP** (default): 3 × 2048 with LayerNorm and SiLU (`--wm_hidden`, `--wm_act`, `--wm_no_ln`), on heading- and
  position-invariant state features; at this default size 8.75 M parameters in SuperTrack's model, 8.82 M in
  SuperMimic's.
- **Transformer** (`--wm_backbone rigidformer`, sizes `--rf_dim`, `--rf_layers`, `--rf_heads`, `--rf_registers`): a
  Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)) with one
  token per G1 body, 3-D rotary attention on the body positions, a kinematic-tree attention bias, FiLM conditioning on
  the context and a read-out in reduced coordinates; 0.88 M parameters at the default size. Requires G1 kinematics
  (`ndm_gym.robots.g1.kinematics`); see [Transformer backbone](rigidformer_backbone.md).

The networks' parameters in millions, at the default size and in the results. The named configurations (`--config`) set these:

| | <sub>MLP,<br>SuperTrack</sub> | <sub>MLP,<br>SuperMimic</sub> | <sub>Transformer,<br>SuperTrack</sub> | <sub>Transformer,<br>SuperMimic</sub> |
|---|---:|---:|---:|---:|
| the G1 at the default size | 8.75 | 8.82 | 0.88 | 0.88 |
| LAFAN1 | 2.28 | 2.31 | 0.54 | 0.67 |
| two G1s | 2.28 | 2.31 | 0.67 | 0.67 |
| a G1 with an object, HDMI's 13 tasks | 9.07 to 9.15 | 9.15 to 9.24 | 0.89¹ | 0.89 to 0.90¹ |
| the muscle character | 2.92 | 3.07 | 0.68 | 0.69 |

¹ No named configuration: the size in [the speed tables](speed.md#speedup-tables).

Both output layers start at zero, so a new world model predicts the output normalizer's mean.

## Fitting

`ndm_gym.algos.common.Algo.wm_update` fits k-step replay windows (`--wm_window`), rolling out from each window's first
state. SuperTrack uses L1 errors of body positions, velocities, rotations and angular velocities in world space;
SuperMimic uses normalized frame-local state error. The offline benchmark `ndm_gym.wmbench.fit` uses the same update
([Quickstart](quickstart.md#the-offline-world-model-benchmark)).

## Inference copies

`ndm_gym.worldmodels.g1_infer.inference_copy(wm, dtype, attention, fused)` makes a forward-only simulation copy with
bf16 parameters and the Transformer's token attention kernel. `fused` adds Triton kernels for features and integration
(CUDA). Each copy is checked against its model and rejected on a mismatch.

## The other tasks' world models

- **Human-object interaction**: `worldmodels.hoi.HOIWorldModel`, one control step of the robot and the tracked object
  and the contact forces (the end effectors' and the feet's), from the state, the four physics substeps' filtered
  actions and the scene's context; `kind` "accel" or "increment", as above; MLP or `HOIRigidFormerNet`.
- **Muscles**: `worldmodels.muscle.MuscleWorldModel`, the next state of MuscleVAE's 23 bodies (maximal coordinates) and
  of the muscle state from the 284 muscle targets; `kind` "accel" or "increment"; MLP or `MuscleRigidFormerNet`.
- **Hand-object tracking**: `worldmodels.hand.HandWorldModel`, one control step of the hand's joints and the object;
  `kind` "accel" or "increment"; MLP ([task](tasks/hand.md)).
- **MuJoCo models without actuator activation** (RoboKit's examples, mbrl-lib's tasks): `worldmodels.mjcf.MjcfWorldModel`, one step of a model's
  generalized coordinates (qpos, qvel) from its controls, read from the `MjModel` by `MjcfLayout` (free, ball, hinge and
  slide joints; joint and fixed-tendon actuators with a fixed gain; joint equalities kept exact); `kind` "accel"
  (integrated as MuJoCo's semi-implicit Euler) or "increment"; MLP or a body-token Transformer (`MjcfRigidFormerNet`);
  optional contact inputs (`contact_spheres`); `inference_copy` for bf16 throughput. RoboKit's planner runs it through
  `sim.robokit_ndm` ([task](tasks/robokit.md)), mbrl-lib's controller through `sim.mbrl_ndm` ([task](tasks/mbrl.md)).
- **Multiphysics IPC (`libuipc`)**: `worldmodels.uipc_wm.UipcWorldModel` (elastic rods, ABD + FEM cube stack with optional
  non-affine `exp_min_y` floor-clearance channel, and 17-link robot hand grasping a free apple) and
  `worldmodels.uipc_cloth_patches.BunnyClothWorldModel` (geodesic cloth patches via `worldmodels.shell_patches`, `K=32, m=6`),
  each supporting both flattened MLP and token-level Transformer backbones ([results](libuipc.md)).
- **Multi-body contact (`domino_cascade`, `rigid_pile`, `clutter_push_mpc`)**: `MultiBodyRigidFormer` (per-object tokens,
  `translation_mode="xy"`, `r_cut=0.55 m`) beside a flat `MultiBodyMLP` (`translation_mode="none"`) on MuJoCo
  contact scenes with 6–32 objects and closed-loop CEM MPC ([results](multibody_contact.md)).
