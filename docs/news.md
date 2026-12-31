# News

- **[2026-12] Corrections:** the manipulation tracking reads each run at its best checkpoint up to its stop, the same
  for both algorithms, since a stop can fall on a dip of the run's evaluations ([what
  moved](../benchmarks/robomimic_manipulation_tracking/results.md#results)). On Transport the success is 100.0 and 99.9 %
  (SuperTrack / SuperMimic; it was 99.9 and 89.2 %), and both algorithms' runs reach the target.

    Multi-body contact: both models now train until their validation error stops falling, under one rule and on five
    seeds. The [new numbers](multibody_contact.md) are for the fixed object order and replace those at a fixed
    2,000 updates. The rows with shuffled object order are no longer listed.

- **[2026-12] Tasks:** [human-object interaction](tasks/hoi.md): results on HDMI's 13 tasks,
  both algorithms with three training seeds each ([every seed](../benchmarks/hdmi_hoi/results.md)). Success is level,
  0.9984 and 0.9977 (SuperTrack / SuperMimic). SuperTrack's configuration has the lower keypoint error on all 13 tasks,
  SuperMimic's reaches the target in fewer iterations on two.

    [LAFAN1 tracking](tasks/lafan1.md): the four accurate configurations on fresh seeds 12-14 ([every
    seed](../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)). In the same 3 h,
    each configuration with a Transformer-based network structure (i.e., RigidFormer,
    [Dou et al., 2026](https://arxiv.org/abs/2605.09196); the suffix -RF) scores 0.009 below its MLP in return. Under 2
    m/s pushes SuperTrack-RF fails fewer clips than SuperTrack's MLP (14.7 against 21.7 of 40) and is level with
    SuperMimic-RF.

    On clips not seen in training, the MLP and the Transformer show no significant difference for either algorithm (3 h,
    seeds 7-9;
    [every seed](../benchmarks/g1_lafan1_tracking/results.md#unseen-motions-the-four-accurate-configurations-at-3-h)).
    [Humanoid motion tracking on MuJoCo-Warp](tasks/humanoid.md): one policy on a Unitree H1
    tracks 34 LAFAN1 clips. Return and success are level, 0.929 and 0.929, 0.969 and 0.975 (SuperTrack / SuperMimic,
    seeds 9-11, H200).

    Two G1s [dance hand in hand](tasks/g1_partner_dance.md) on seven InterHuman clips, with a grip between the held hands
    and one state for the pair. With both, the hold share is 86.6 † and 93.4 † % (SuperTrack / SuperMimic, level; seeds
    6-8, the mean of seven dances, A100 80GB SXM4; † not final: runs in it reached the cap of 15,000 iterations), without
    them 66.3 and 71.8 % ([every seed](../benchmarks/g1_partner_dance/results.md#every-seed)).

    [Deformable interaction](nedo.md): a learned inner-update optimizer (NeDO; its rigid bodies use upstream's
    experimental learned rigid optimizer) beside Newton's block-descent solver (VBD) on four base Newton scenes, and
    NeDO alone on two standalone cloth scenes (1× A100 40GB); neither solver is cheaper everywhere (passing cells differ
    in dt; VBD is lower in 18 of 24 equal-setting cells).

    On three 4,225–10,201-vertex stiff and two-layer drapes (1× A100 40GB), the lowest passing ms/frame is NeDO's (4.76,
    13.85, 6.17 beside VBD's 11.40, 30.33, 19.15; not engineered); at equal settings VBD takes 0.57–0.91× NeDO's time.
    Neither passes the stiff 4K grasp; the stiff soft beam was not measured.

    [Multiphysics IPC](libuipc.md): the Transformer beside an MLP on four `libuipc` scenes, five variants in all (seeds
    10-15, 1× A100 40GB PCIe). At equal steps its open-loop error is lower on all five. At equal training time it is
    lower on the rods, the hand and the cloth. On the two 128-cube stacks the MLP is ahead for the first 10-20 s of
    training.

    [Multi-body contact & CEM MPC](multibody_contact.md): the Transformer beside a flat MLP on three MuJoCo scenes,
    both trained until their validation error stops falling (5 seeds, 1× A100 40GB SXM4). Its 32-frame error is
    0.37–0.79× the MLP's on the 8 / 8 / 6 object scenes; on the pile 2 of 5 seeds are above the MLP.

    Each training step takes 4.37–4.50 times as long (time to the target, not engineered). Its CEM success is
    36.00–66.67% (MLP 0.33–3.00%, heuristic 5.00–20.00%, CEM on MuJoCo 95.00–98.33%).

- **[2026-12] Speed:** [training on Steel](tasks/lafan1_steel.md) in MuJoCo Warp's place on LAFAN1. On its fastest
  passing setting the fast configurations reach return 0.82 after 3.9 and 3.7 min with 20.6 and 25.7 mm of error, on
  MuJoCo Warp after 4.8 and 4.1 min with 20.5 and 25.9 mm (SuperTrack / SuperMimic, seeds 0-2, A100 40GB PCIe; time to the
  target, not engineered).
- **[2026-12] Contributed** by [Dechen Gao](https://github.com/gaodechen): [NablaPO](https://github.com/sailab-ai/NablaPO)'s
  own code timed on LAFAN1, its default recipe and five speed options on an A100 80GB SXM4
  ([results](../benchmarks/g1_lafan1_tracking/results.md#nablapos-own-code-timed)); the hand tasks for it on NablaEngine, a
  task family its unmodified trainer loads: three hands on three tasks, seeds 0-2, on a GH200 120GB
  ([results](../benchmarks/xhand_tracking/results.md#nablapo-on-nablaengine)).
- **[2026-12] Contributed** by [Sakai](https://github.com/lauyihong) ([#26](https://github.com/Frank-ZY-Dou/ndm-gym/pull/26)).
  A Panda [opens a drawer and folds a three-panel door](tasks/folding_doors.md) by the handle.
  The same handle position can leave two different clearances for a probe.
- **[2026-12] Contributed** by [Sakai](https://github.com/lauyihong) ([#28](https://github.com/Frank-ZY-Dou/ndm-gym/pull/28)).
  SuperTrack and SuperMimic are [trained on the drawer and the three-panel door](tasks/folding_doors.md#supertrack-and-supermimic-on-both-fixtures)
  on the CPU. Training starts offline from one demonstration. It continues online in simulated episodes.
- **[2026-12] Contributed** by [Rubbly](https://github.com/Shimingyi) ([#29](https://github.com/Frank-ZY-Dou/ndm-gym/pull/29)).
  PMM's released controller [steered by a joystick in real time on the CPU](tasks/pmm_locomotion.md), in MuJoCo or in
  its own world model. No run fell.
- **[2026-12] Contributed** by [Jingdong Zhang](https://github.com/Evergreen0929) ([#16](https://github.com/Frank-ZY-Dou/ndm-gym/pull/16)).
  ALOHA's two arms [track demonstrations of ACT's simulated tasks](tasks/aloha.md), a cube hand-over and
  a peg insertion.
- **[2026-12] Contributed** by [Hangxing Zhang](https://github.com/SherlockZhang666) ([#24](https://github.com/Frank-ZY-Dou/ndm-gym/pull/24)).
  A fixed Wuji Hand 2 [turns a cube to successive targets](tasks/wuji_reorientation.md) with SuperMimic. It reached five targets
  without a reset in 581 of 600 sequences (training seeds 42-44, RTX 6000D).

## October and November 2026

- **[2026-11] Corrections:** three fixes to the motion checks and the hand evaluation, each with a test ([what
  moved](../benchmarks/xhand_tracking/results.md#corrections)).

    On the XHand, SuperTrack's timed configurations now exceed the motion check's bound on the targets' change, so
    SuperMimic's rows are the fastest that pass on one GPU and on three; four shares of the manipulation tracking move
    ([results](../benchmarks/robomimic_manipulation_tracking/results.md#smooth-motion)).

- **[2026-11] Tasks:** [human-object interaction](tasks/hoi.md) (HDMI's 13 tasks, policies on
  12), a [muscle-actuated character](tasks/muscles.md) (MuscleVAE's), [two G1s](tasks/two_g1s.md)
  on a two-person clip ([three training seeds](../benchmarks/g1_boxing/results.md#training-seeds-0-2)),
  [hand-object tracking](tasks/hand.md) on the XHand, the Allegro hand and the Inspire hand (with smooth position
  targets, the finger motion checked against the reference),
  [quadrotor trajectory tracking](tasks/quadrotor.md) on Race Against the Machine's flights, autonomous and piloted,
  [Adroit Door tracking](tasks/adroit_door.md) and
  [Adroit Pen, Hammer and Relocate tracking](tasks/adroit_suite.md), each from one of DAPG's demonstrations,
  [quadruped motion tracking](tasks/quadruped.md): a Go2 on the Labrador motion capture of Lifelike agility and play,
  [Wuji Hand piano playing](tasks/wuji_piano.md): two hands play Eden's *Ode to Joy* with no fingering given,
  [manipulation demonstration tracking](tasks/robomimic.md): Panda arms on robomimic's human demonstrations
  (with smooth position targets, the arms' motion checked against the demonstrations),
  [animal motion tracking](tasks/animals.md): MIMIC-MJX's stick insect (with smooth targets; the rat and the fruit
  fly in progress).
- **[2026-11] World models:** the small Transformer's configurations on LAFAN1, SuperTrack-RF and SuperMimic-RF on seeds
  7-9 ([results](leaderboard.md#how-the-numbers-were-made)), with its read-out's and input features' kernels; a body-token Transformer on the muscle-actuated
  character, its most accurate configuration ([results](tasks/muscles.md)); world models of MuJoCo models in
  generalized coordinates (`ndm_gym/worldmodels/mjcf.py`).
- **[2026-11] NDMs as simulators:** [throughput against physics](../benchmarks/ndm_speed/results.md); SuperTrack's MLP
  world model of the G1 [against differentiable
  simulators](../benchmarks/ndm_speed/results.md#differentiable-simulators-and-the-g1-world-models), its forward step
  3.5-116x and its rollout gradient 2.4-183x faster (1,024-16,384 worlds, A100 40GB); the G1's world models [beside
  Steel](tasks/lafan1_steel.md), 16.9x and 16.1x its fastest passing setting at 4,096 worlds on an A100 40GB
  (SuperTrack's and SuperMimic's MLPs).

    Whether they [rank policies like the physics](ranking.md): yes without
    contact, and with contact only for policies close to their own training data.

- **[2026-11] NDMs in planners:** a world model scores the planner's candidates in place of the physics steps.

    On an A100, three of [RoboKit's](tasks/robokit.md) examples (G1 box carrying, G1 climbing, Go2 jumping)
    plan 1.8-3.0x faster than on MuJoCo Warp, every plan passing, and [mbrl-lib's](tasks/mbrl.md) cart-pole
    and pusher (PETS' settings) 20.8-20.9x and 9.9-10.5x faster, on either world model.

- **[2026-11] Training speed:** what makes training fast, measured and offered as options: a recipe and systems options
  ([BlinkMimic's](blinkmimic.md)), multi-GPU layouts ([XMimic's](algorithms/xmimic.md)) with four-GPU
  configurations of both algorithms; [time to return 0.82](tasks/lafan1_speed.md) on one and four GPUs, with
  [NablaMimic](algorithms/nablamimic.md)'s own code timed beside; the hands' [speed options](tasks/hand.md),
  1.6-1.7x the iterations per second on the Allegro hand's apple on one GPU; [two G1s](tasks/two_g1s.md) with each
  algorithm's fused kernels and a halved policy batch, return 0.88 in 3.48 and 2.70 min on one GPU and 1.63 and 1.48 min on
  three, at root-relative MPJPE 16.8 and 20.5, 16.1 and 20.6 mm (SuperTrack, SuperMimic); the
  [quadrotor's](tasks/quadrotor.md) configurations on an A100 40GB SXM4, the target in 0.32-0.38 and 0.67-0.71 min,
  position 1.89-3.06 and 3.95-5.71 mm on the autonomous flights (SuperTrack, SuperMimic).
- **[2026-11] Contributed** by [Dechen Gao](https://github.com/gaodechen): the hand-object task with SuperMimic on it;
  the Allegro and the Inspire hand, each read from its scene with no code of its own; by
  [Zhengming Yu](https://github.com/Yzmblog): quadrotor trajectory tracking on Race Against the Machine's flights; by
  [Yifan Kang](https://github.com/YIFANK): Adroit Door, Pen, Hammer and Relocate tracking with SuperTrack and SuperMimic; by
  [Jionghao Wang](https://github.com/shanemankiw): quadruped motion tracking of a Go2 on a Labrador's motion capture; by
  [Anna Mei](https://github.com/annamei1): two Wuji hands playing Eden's *Ode to Joy*; by
  [Jingdong Zhang](https://github.com/Evergreen0929): manipulation demonstration tracking on robomimic's demonstrations.
- **[2026-11] Using it:** a [leaderboard](leaderboard.md), [named configurations](settings.md) (`--config`),
  trained weights of the G1 / LAFAN1 runs on [Hugging Face](https://huggingface.co/frankzydou/ndm-gym), a library-only
  `pip` installation ([details](installation.md)), a [documentation site](https://frank-zy-dou.github.io/ndm-gym/).
- **[2026-10] First release:** a benchmark covering SuperTrack and SuperMimic on G1 / LAFAN1 ([results](leaderboard.md#how-the-numbers-were-made),
  [ablations](../benchmarks/g1_lafan1_tracking/ablations.md)), equivalence-tested against an unofficial SuperMimic
  reproduction; the [Transformer](https://frank-zy-dou.github.io/projects/RigidFormer/) world-model backbone
  (`--wm_backbone rigidformer`). SuperMimic's authors have since released their code:
  [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic).
