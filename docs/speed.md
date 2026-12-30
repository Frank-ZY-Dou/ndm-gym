# Speed

This page shows how much faster neural dynamics models run than physics simulators in simulation, gradients, and
planning, with each number to be read against the hardware and timing scope stated for its table.

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/speedups.webp" alt="Speedups of the neural dynamics models against physics simulators, and of RoboKit's and mbrl-lib's planning on them" width="760"/></p>
<p align="center"><sub>Bars: time per step on the same task, the baseline's at full width, at 4,096 parallel worlds (the Adroit door's: 16,384); the planners' rows: planning time. Made by <code>tools/make_speedup_chart.py</code>.</sub></p>

<a name="speedup-tables"></a>

## One simulation step

**How many times faster a world model's step is than the simulator's**, at 4,096 parallel worlds (the Adroit door: 16,384) on one A100
40GB SXM4.

| <sub>task, compared with</sub> | <sub>SuperTrack, ×</sub> | <sub>SuperMimic, ×</sub> | <sub>RWM, ×</sub> |
|---|---:|---:|---:|
| [G1, LAFAN1 windows](../benchmarks/steel/results.md)<br><sub>Steel</sub> | 17.0 | 16.1 | 3.67&nbsp;† |
| [Two G1s](../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)&nbsp;†<br><sub>MuJoCo Warp in Isaac Lab</sub> | 74.5 | 71.8 | <sub>not timed yet</sub> |
| [HDMI's scenes](../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)&nbsp;†<br><sub>MuJoCo Warp in Isaac Lab</sub> | 29.1 | 29.6 | <sub>not timed yet</sub> |
| [Adroit door](../benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)<br><sub>MuJoCo Warp</sub> | 69.7 | 64.3 | 13.2&nbsp;† |
| [Robomimic's Transport](../benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator) †<br><sub>MuJoCo Warp</sub> | 765 | 757 | 235 |
| [ALOHA's Transfer Cube](../benchmarks/aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator)&nbsp;†<br><sub>MuJoCo Warp</sub> | 126 | 135 | <sub>not timed yet</sub> |
| [Stick insect](../benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)&nbsp;†<br><sub>MuJoCo Warp</sub> | 46.0 | 46.1 | 11.1 |
| [Racing quadrotor](../benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator) †<br><sub>MuJoCo Warp</sub> | 22.8 | 22.6 | 1.30 |

† Speed not yet optimized.

- **Models:** SuperTrack uses an acceleration model, SuperMimic an increment model, and RWM a recurrent network. On the G1,
  SuperMimic's is semi-implicit.
- **Steel** runs at its fastest setting that passes the accuracy criteria. Its row is [one run](#rwms-step) on one machine.
- **Two G1s:** the MLP world models, 4,096 pairs.
- **HDMI's scenes:** the MLP world models, the median of three scenes. They range from 24.4 to 29.5 (SuperTrack) and from
  24.3 to 30.0 (SuperMimic).
- **[Wuji piano](../benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator) †:** 1,523-1,530× MuJoCo Warp across four seed-0
  models (both algorithms, both horizons). A model steps the policy's observed state of 192 numbers. MuJoCo Warp steps the full scene.

### RWM's step

RWM's world model is timed with its authors' code, unmodified:
[leggedrobotics/rsl_rl_rwm](https://github.com/leggedrobotics/rsl_rl_rwm/tree/5d9688892099b10b30a2860e2179d5b74f867a8a)
(BSD-3-Clause) at commit `5d9688892` of 7 December 2026. The tag `rwm-v2.0` has moved to a newer commit since. One step takes
4,096 G1s from the state and the action to the next state, on one A100 40GB SXM4 with an Intel Xeon Platinum 8357B. It is
3.67 times faster than Steel (4.69 ms).

|  | <sub>the authors' step:<br>the tables' numbers</sub> | <sub>the robot's pose<br>moved too</sub> |
|---|---:|---:|
| ms per step<br><sub>median of three processes, least to most</sub> | 1.2766<br><sub>1.2732 to 1.2904</sub> | 2.3215<br><sub>2.3114 to 2.3597</sub> |
| times faster than Steel | 3.67 | 2.02 |
| time, relative | 1 | 1.82 |
| PyTorch operations per step<br><sub>of them, this library's</sub> | 94<br><sub>1</sub> | 214<br><sub>121</sub> |

- **A step** is 94 PyTorch operations, views and one of ours included; in the second column 214, 121 of them ours. It
  runs in float32 with PyTorch's defaults. Nothing was compiled or fused by us. On the G1, SuperTrack's and SuperMimic's
  models run on paths engineered for speed: the network in bf16, the input features and the integration fused into one
  kernel each, the whole step compiled and replayed as one CUDA graph. The times compare implementations, not methods.
- **The state** of the authors' step is seen from the robot: height, direction of gravity, joints and velocities, 68
  numbers. It holds height and tilt, but no horizontal position or heading. The next states of SuperTrack's and
  SuperMimic's models hold these too. In the second column the robot's pose is moved by the predicted velocities, as in
  our training. It gives the horizontal position and the heading, and the height in place of the predicted one.
- **What is timed:** 200 steps, in six segments of 32 and one of 8. Each segment starts from its recorded states with
  empty memory and an empty action history, as right after a reset. The restarts are not timed. Before the first segment
  the step runs 20 times and then for another second.
- **Rewards and observations** are in no cell.
- **The network** has the sizes of the authors' G1 examples: two GRU layers of 256, heads of 128 and a history of 32
  steps. Its ensemble has five members, as in the offline example and in [RWM's runs on
  LAFAN1](tasks/lafan1.md#rwm-beside-supertrack-and-supermimic). The online example has one.
- **One run:** Steel (4.689 ms) and the models of SuperTrack (0.2755 ms), SuperMimic (0.2913 ms) and RWM ran on one
  machine, three processes each: this is the first row of the table above. [On another
  machine](../benchmarks/steel/results.md), SuperTrack's and SuperMimic's models were 16.9× and 16.1×, 0.6 % less and
  0.2 % less than here. [Every process's
  time](../benchmarks/ndm_speed/results.md#rwms-world-model-beside-steel-on-the-g1).

One command prints both columns on one GPU. The authors' code also needs `tensordict` and `tensorboard`:

```bash
git clone https://github.com/leggedrobotics/rsl_rl_rwm.git
git -C rsl_rl_rwm checkout 5d9688892099b10b30a2860e2179d5b74f867a8a
pip install tensordict tensorboard
python -m ndm_gym.wmbench.speed_rwm --rsl_rl_rwm rsl_rl_rwm --fresh --out speed_rwm.csv
```

`--fresh` starts from new weights and drawn states, so it needs no checkpoint and no recording. It reproduces the
operations and their sizes, not the trained weights and the recorded states that gave the numbers above (`--checkpoint`,
`--replay`).

### RWM on four more tasks

RWM's step at the sizes of our fits to these tasks: 4,096 parallel worlds, on the door 16,384, on one A100 40GB SXM4.
The simulator is MuJoCo Warp.

|  | <sub>Adroit door</sub> | <sub>Trans<wbr>port</sub> | <sub>Stick insect</sub> | <sub>Racing quad<wbr>rotor</sub> |
|---|---:|---:|---:|---:|
| numbers in the state<br><sub>and in the actions</sub> | 60<br><sub>28</sub> | 126<br><sub>18</sub> | 92<br><sub>41</sub> | 9<br><sub>4</sub> |
| simulator, ms per step | 40.08 | 274.9 | 12.18 | 1.255 |
| **the authors' step**, ms<br><sub>least to most</sub> | 3.044<br><sub>3.034 to 3.044</sub> | 1.169<br><sub>1.167 to 1.174</sub> | 1.100<br><sub>1.096 to 1.102</sub> | 0.9630<br><sub>0.9620 to 0.9668</sub> |
| times faster<br><sub>the tables' numbers</sub> | 13.2 | 235 | 11.1 | 1.30 |
| times faster<br><sub>than the simulator timed beside it</sub> | 13.2 | 225 | 11.1 | 1.31 |
| **places or pose moved too**, ms<br><sub>least to most</sub> | 3.107<br><sub>3.105 to 3.110</sub> | 1.321<br><sub>1.306 to 1.325</sub> | 1.887<br><sub>1.885 to 1.898</sub> | 1.877<br><sub>1.868 to 1.886</sub> |
| times faster | 12.9 | 208 | 6.45 | 0.668 |
| PyTorch operations per step<br><sub>of them, this library's</sub> | 84<br><sub>12</sub> | 134<br><sub>62</sub> | 177<br><sub>105</sub> | 176<br><sub>104</sub> |

- **The authors' step** is 73 PyTorch operations, views and one of ours included. It is the G1's step above with the
  same layers and ensemble, without the head for the termination. Nothing was compiled or fused by us.
- **Places or pose moved too:** on the door and Transport the network predicts every position. Our fits then set the
  places in the room, the arm's slide and the six objects, by the predicted velocities. For the stick insect it predicts
  no horizontal position or heading, for the quadrotor no position or heading. There the whole pose lies beside the
  network and is moved by the predicted velocities. On the quadrotor such a step takes longer than the simulator's.
- **Why the multiples differ:** with 4,096 worlds the authors' step takes 0.9630 to 1.169 ms, as its hidden layers are
  the same on every task. The simulator takes from 1.255 ms for one rigid body (quadrotor) to 274.9 ms for two arms and
  six objects (Transport).
- **The weights** are random: a step's time depends on the sizes only. These numbers say nothing about the accuracy.
- **The simulator's time** is the mean of two, one timed beside SuperTrack's model and one beside SuperMimic's. On the
  door and Transport each starts from states of that model's policy (41.34 and 38.82 ms on the door, 269.5 and 280.3 ms
  on Transport).
- **Medians:** of three processes for RWM, of five runs in one process for the simulators and the other two models. On
  the quadrotor, the tables' numbers of these are means over three training seeds. The multiples are of the unrounded
  times.
- **The other numbers of these rows:** they are from another machine, and the tables' numbers for RWM divide that
  machine's simulator time. Timed again beside RWM, the simulators and the other two models took from 6.1 % less to 2.1
  % more. [Every time](../benchmarks/ndm_speed/results.md#rwms-world-model-on-four-more-tasks).

One command prints both steps of a task (`door`, `transport`, `stick` or `quadrotor`) on one GPU, each the median of three
runs in one process. It takes the authors' code [as above](#rwms-step), but no data, trained weights or simulator:

```bash
python -m ndm_gym.wmbench.speed_rwm --rsl_rl_rwm rsl_rl_rwm --row transport
```

## Gradients

**Gradients** of SuperTrack's MLP world model on the G1, 4,096 worlds, one A100 40GB, each simulator in its faster setting
([details](../benchmarks/ndm_speed/results.md)):

|  | <sub>Nabla<wbr>Engine</sub> | <sub>MuJoCo Warp²</sub> | <sub>MJX³</sub> |
|---|---|---|---|
| forward step | 6.2× | 23.2× | 98× |
| gradient of a 32-step rollout | 3.42× | 32.0× | 183× |

² Its gradient with the adjoint of MuJoCo Warp's pull request #1535. ³ Its gradient with MJX's solver as a fixed scan.

## Planning

**Planning**, not engineered, against the same planner on MuJoCo Warp. RoboKit: the planning time per plan, on one A100
40GB SXM4. mbrl-lib: the time per executed step, on one A100 80GB SXM4.

| <sub>planner and task</sub> | <sub>SuperTrack, ×</sub> | <sub>SuperMimic, ×</sub> |
|---|---:|---:|
| [RoboKit](../benchmarks/robokit_ndm/results.md): G1 box carrying | 3.0 | 3.0 |
| RoboKit: G1 climbing | 1.8 | 1.8 |
| RoboKit: Go2 jumping | 2.1 | 2.2 |
| [mbrl-lib](../benchmarks/mbrl_lib/results.md): cart-pole | 20.8 | 20.9 |
| mbrl-lib: pusher | 9.9 | 10.5 |

## Why a world model is faster

**Why a world model steps faster than a rigid-body solver** (the G1 at 4,096 worlds on one A100 40GB SXM4,
[results](../benchmarks/steel/results.md); the times of a step are from [the second run](#rwms-step)):

- A world model's step is one network pass over the batch. The network is 80 % of its kernel time, and the step takes
  0.28 and 0.29 ms (SuperTrack's and SuperMimic's MLP world models).
- A solver's step is the robot's dynamics and contacts. [Steel](https://www.skild.ai/blogs/steel) (Skild AI), at its
  fastest setting that passes the accuracy criteria, spends 47.5 % of its kernel time on articulation dynamics, 25.9 % on
  collision and 20.3 % on contact rows: 4.69 ms a step.
- So the world models step 17.0x and 16.1x faster than Steel there. In the first run they were 42.4x and 40.2x faster
  than MuJoCo Warp in Isaac Lab. After 32 steps their body errors are 19.6 and 22.8 mm, Steel's 30.2 mm, against the
  task's simulator, which the world models learned from.

## Training on a faster solver

**Training on a faster solver** (LAFAN1, `lafan1-supertrack-fast` and `lafan1-supermimic-fast`, means of seeds 0-2, one
A100 40GB PCIe; time to the target, not engineered; [results](../benchmarks/steel/results.md#training-on-steel)):

| <sub>training simulator</sub> | <sub>minutes to return 0.82</sub> | <sub>root-relative MPJPE there</sub> | <sub>iterations per second</sub> |
|---|---|---|---|
| Steel, fastest passing setting | 3.9 and 3.7 | 20.6 and 25.7 mm | 8.04 and 8.50 |
| MuJoCo Warp in Isaac Lab | 4.8 and 4.1 | 20.5 and 25.9 mm | 6.72 and 6.99 |
| Steel at the task's physics | 5.0 and 4.5 | 19.7 and 25.4 mm | 5.94 and 6.18 |

Steel's fastest passing setting steps the G1 2.5x as fast as MuJoCo Warp (4,096 worlds, A100 40GB SXM4). The training
iteration runs 1.2x as fast: its world-model and policy updates stay the same. SuperMimic's configuration is sooner at the
target, SuperTrack's has the lower error there.

## The chart's rows

- **NDM simulation: HDMI's scenes and two G1s**
  ([details](../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)): time per step at
  4,096 worlds (two G1s: 4,096 pairs), not engineered: both algorithms' MLP world models as bf16 copies. The chart's last two rows are
  HDMI's scenes with a Transformer-based network structure (i.e., RigidFormer,
  [Dou et al., 2026](https://arxiv.org/abs/2605.09196)) as one Triton kernel. HDMI's scenes: the median of three
  tasks<br> GPU: one A100 40GB SXM4
- **NDM simulation: the G1 on LAFAN1's replay windows, beside Steel** ([details](../benchmarks/steel/results.md)): control
  steps per second at 4,096 worlds: SuperTrack's acceleration MLP (`lafan1-supertrack-accurate`) and SuperMimic's
  semi-implicit MLP (`lafan1-supermimic-accurate`) as bf16 copies with the fused step, 14.87 M and 14.06 M, beside
  Steel's fastest setting that passes the accuracy criteria, 0.874 M (17.0x, 16.1x), in [the second run](#rwms-step). In
  the first run, on another machine, 14.80 M, 14.06 M and 0.875 M; MuJoCo Warp in Isaac Lab there 0.349 M (42.4x, 40.2x).

    On four GPUs 89.2 M and 87.1 M, Steel's 4.13 M. The network is 80 % of the world model's kernel time; articulation
    dynamics and collision are 73 % of Steel's<br> GPU: one A100 40GB SXM4 (four for the four-GPU numbers)

- **NDM simulation: the Adroit door**
  ([details](../benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator)): world-steps per second at 16,384
  worlds: SuperTrack's acceleration model as a bf16 copy, 27.62 M against MuJoCo Warp's 0.396 M (69.7x); SuperMimic's
  increment model 27.14 M against 0.422 M (64.3x); 1,629x / 1,600x the contributed native MuJoCo collector on eight CPU
  cores (16,962 world-steps/s).

    The bf16 step is 64 % / 66 % matrix products, the rest compiled elementwise kernels<br> GPU: one A100 40GB SXM4

- **NDM simulation: the racing quadrotor**
  ([details](../benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator)): world-steps per
  second at 4,096 worlds, the fused step in fp32 (TF32 products) with the network as one kernel: SuperTrack's
  acceleration model 74.3 M against MuJoCo Warp's 3.26 M (22.8x); SuperMimic's increment model 73.7 M against 3.27 M
  (22.6x); with the network compiled layer by layer 19.6x / 19.0x.

    The network is 85 % of the step<br> GPU: one A100 40GB SXM4

- **NDM simulation: the Wuji piano**
  ([details](../benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator)): world-steps per second at 4,096
  worlds: the horizon-3 SuperTrack run's `PianoDynamics` with its networks in bf16 (compiled, one CUDA graph), 46.24 M
  against MuJoCo Warp's 30,213 for a control step of the full scene (1,530x; the four seed-0 models, both algorithms at
  both horizons, 1,523-1,530x).

    The model steps the policy's 192-number observed state; its due-key error is 0.15 / 0.19 / 0.26 of a key's travel at
    1 / 3 / 10 steps, the horizon-3 SuperMimic model's 0.16 / 0.19 / 0.32<br> GPU: one A100 40GB SXM4

- **NDM simulation: robomimic's Transport**
  ([details](../benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator)): world-steps per
  second at 4,096 worlds, not engineered: the world models of the configurations' seed-0 runs without the smoothness
  term (the same network) as bf16 copies (compiled, one CUDA graph), SuperTrack's acceleration model 11.63 M against
  MuJoCo Warp's 15,196 for a control step of the training's scene (765x), SuperMimic's increment model 11.06 M against
  14,614 (757x); Lift 256x / 256x and Square 725x / 736x<br> GPU: one A100 40GB SXM4
- **NDM simulation: ALOHA's Transfer Cube**
  ([details](../benchmarks/aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator)): world-steps per second at
  4,096 worlds, not engineered: the world models of the configurations' seed-0 runs without the smoothness term (the
  same network) as bf16 copies (compiled, one CUDA graph), SuperTrack's acceleration model 18.99 M against MuJoCo Warp's
  150,401 for a control step of the training's scene (126x), SuperMimic's increment model 19.06 M against 141,465
  (135x); Insertion 125x / 139x<br> GPU: one A100 40GB SXM4
- **NDM simulation: MIMIC-MJX's stick insect**
  ([details](../benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator)): world-steps per second
  at 4,096 worlds, not engineered: the world models of the configurations' seed-13 runs as bf16 copies (compiled, one
  CUDA graph), SuperTrack's acceleration model 15.46 M against MuJoCo Warp's 336,357 for a control step of the
  training's body (46.0x), SuperMimic's increment model 15.48 M against 336,223 (46.1x)<br> GPU: one A100 40GB SXM4
- **the G1's forward step and the gradient of a 32-step rollout** ([details](../benchmarks/ndm_speed/results.md)):
  SuperTrack's MLP world model against NablaEngine, MuJoCo Warp with the adjoint of its pull request #1535 and MJX, each
  in its faster setting<br> GPU: one A100 40GB
- **RoboKit planning** ([details](../benchmarks/robokit_ndm/results.md)): the example's whole planning time at the
  planner's own worlds on the acceleration and on the increment model, the median over twenty plans (planner seeds 0-9,
  twice; the acceleration model's G1 box carrying over ten, seeds 0-9 once); the simulation step's speedup beside the
  task<br> GPU: one A100 40GB SXM4
- **mbrl-lib planning** ([details](../benchmarks/mbrl_lib/results.md)): the planner's time per executed step on the
  acceleration and on the increment model, timed in one session, the median over three planner seeds; the step's speedup
  at 4,096 worlds beside the task<br> GPU: one A100 80GB SXM4

The Adroit door: MuJoCo Warp without no-slip and without multi-contact or native CCD, which it refuses with this model's
margins; the CPU collector and the world models' training data keep no-slip.

## Throughput and planning time in full

<details markdown="1">
<summary>World models as simulators: configurations, throughput and what was timed</summary>

**[NDM as the simulator](tasks/lafan1_steel.md)**, the G1 on LAFAN1's replay windows, 4,096 worlds on an A100 40GB
SXM4

- **🚀 fastest:** SuperTrack's acceleration model and SuperMimic's semi-implicit model (`lafan1-supertrack-accurate`,
  `lafan1-supermimic-accurate`), MLPs as bf16 copies with the fused step<br>
  14.87 M and 14.06 M control steps/s, 17.0x and 16.1x Steel's fastest setting that passes the accuracy criteria (0.874
  M), in [the second run](#rwms-step); in the first run 14.80 M and 14.06 M, 42.4x and 40.2x MuJoCo Warp in Isaac Lab
  (0.349 M); body error after 32 steps 19.6 and 22.8 mm, Steel's 30.2 mm; on four GPUs 89.2 M and 87.1 M, Steel's 4.13 M
  ([results](../benchmarks/steel/results.md))

**[NDM as the simulator](tasks/hoi.md#the-world-model-as-the-simulator)**, HDMI's move_suitcase, open_door-feet and
truman, 4,096 worlds on an A100 40GB SXM4

- **⏱ throughput, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies<br>
  6.65 to 6.97 M and 6.75 to 6.96 M env-steps/s, 29.1x and 29.6x Isaac Lab with MuJoCo Warp (the median of the three);
  with the Transformer 1.44 M and 1.43 to 1.44 M, 6.3x for both
  ([results](../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator))
- **on one H100,** move_suitcase with SuperTrack's networks and one contact point for a pair of convex shapes<br>
  the MLP 16.28 M env-steps/s, 45.9x the simulator's 0.35 M; the Transformer 2.30 M, 6.5x
  ([results](../benchmarks/ndm_speed/results.md#ndm-against-physics-on-three-tasks))

**[NDM as the simulator](tasks/adroit_door.md)**, the Adroit door, 16,384 worlds on an A100 40GB SXM4

- **🚀 fastest:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16 copies, level<br>
  27.62 M and 27.14 M world-steps/s, 69.7x and 64.3x MuJoCo Warp, which was timed beside each model on that model's
  states (0.396 M and 0.422 M), 1,629x and 1,600x the contributed collector on eight CPU cores; at 4,096 worlds 20.85 M
  and 21.55 M ([results](../benchmarks/adroit_door/results_a100.md#the-world-model-as-the-simulator))

**[NDM as the simulator](tasks/wuji_piano.md)**, the Wuji piano, 4,096 worlds on an A100 40GB SXM4

- **⏱ throughput, not engineered:** the task's `PianoDynamics`, its networks in bf16 (both algorithms' models within 1
  %)<br>
  46.2 M world-steps/s, 1,530x MuJoCo Warp's 30,213 for a control step of the full scene; the model steps only the
  policy's 192-number observed state, a due key's depth off by 0.15 / 0.19 / 0.26 of its travel at 1 / 3 / 10 steps
  (SuperTrack's horizon-3 model; SuperMimic's 0.16 / 0.19 / 0.32; the lowest of the four seed-0 models, SuperMimic's
  horizon-8 one, 0.09 / 0.10 / 0.13) ([results](../benchmarks/wuji_piano/results_a100.md#the-world-model-as-the-simulator))

**[NDM as the simulator](tasks/robomimic.md)**, robomimic's Transport, 4,096 worlds on an A100 40GB
SXM4

- **⏱ throughput, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies<br>
  11.63 M and 11.06 M world-steps/s, 765x and 757x MuJoCo Warp's 15,196 and 14,614 for a control step of the scene (25
  physics steps); Lift 256x / 256x, Square 725x / 736x
  ([results](../benchmarks/robomimic_manipulation_tracking/results.md#the-world-model-as-the-simulator))

**[NDM as the simulator](tasks/aloha.md)**, ALOHA's Transfer Cube, 4,096 worlds on an A100 40GB SXM4

- **⏱ throughput, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies<br>
  18.99 M and 19.06 M world-steps/s, 126x and 135x MuJoCo Warp's 150,401 and 141,465 for a control step of the scene (10
  physics steps); Insertion 125x / 139x
  ([results](../benchmarks/aloha_bimanual_tracking/results.md#the-world-model-as-the-simulator))

**[NDM as the simulator](tasks/animals.md)**, MIMIC-MJX's stick insect, 4,096 worlds on an A100 40GB SXM4

- **⏱ throughput, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies<br>
  15.46 M and 15.48 M world-steps/s, 46.0x and 46.1x MuJoCo Warp's 336,357 and 336,223 for a control step of the body (5
  physics steps) ([results](../benchmarks/mimic_mjx_animal_tracking/results.md#the-world-model-as-the-simulator))

**[NDM as the simulator](tasks/quadrotor.md)**, the racing quadrotor, 4,096 worlds on an A100 40GB SXM4

- **⏱ throughput, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs, the fused
  step in fp32, the network as one kernel<br>
  74.3 M and 73.7 M world-steps/s, 22.8x and 22.6x MuJoCo Warp's 3.26 M / 3.27 M; 34.2x / 34.1x at 1,024 worlds, 11.5x
  at 65,536 ([results](../benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator))

</details>

<details markdown="1">
<summary>Planning on a world model: configurations and planning times</summary>

**[NDM in RoboKit's planner](tasks/robokit.md)**, G1 box carrying / climbing, Go2 jumping, one A100 40GB

- **⏱ planning time, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies, level<br>
  planning 3.0x / 1.8x / 2.1x and 3.0x / 1.8x / 2.2x faster than on MuJoCo Warp (9 → 3 / 3, 7 → 4 / 4, 65 → 31 / 30 s);
  20 of 20 plans pass on each task for each, MuJoCo Warp's 10 of 10 ([results](../benchmarks/robokit_ndm/results.md))

**[NDM in mbrl-lib's planner](tasks/mbrl.md)**, PETS' cart-pole / pusher, one A100 80GB

- **⏱ planning time, not engineered:** SuperTrack's acceleration model and SuperMimic's increment model, MLPs as bf16
  copies, level<br>
  planning 20.8x / 9.9x and 20.9x / 10.5x faster than on MuJoCo Warp (0.314 → 0.0151 / 0.0150 s, 0.300 → 0.0303 / 0.0286
  s a step), 103.8x / 31.3x and 104.3x / 33.2x faster than mbrl-lib's CPU pool; 30 of 30 / 28 of 30 plans at the bar for
  each ([results](../benchmarks/mbrl_lib/results.md))

</details>
