# Third-party notices

NDM Gym started from [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (MIT, ETH Zurich, Chong Zhang); its
copyright line is in [`LICENSE`](LICENSE).

## Submodules

The git submodule `third_party/supermimic` ([zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) @
`ee0608f`, MIT, Chong Zhang), used unmodified for the equivalence tests, keeps its own license file and copyright notices.

## RoboKit

`tests/test_robokit_rec.py` and `tests/test_robokit_ndm.py` adapt the cart model and planner settings of the SimMPC guide of
[RoboKit](https://github.com/openrobokit/robokit) (MIT, Copyright (c) 2025 OpenRoboKit). This library's RoboKit modules
(`ndm_gym/sim/robokit_*.py`, `ndm_gym/wmbench/*robokit*.py`) patch RoboKit's classes at run time and copy none of its files.

## mbrl-lib, Gymnasium and dm_control

This library's mbrl-lib modules (`ndm_gym/sim/mbrl_*.py`, `ndm_gym/wmbench/*mbrl*.py`) run
[mbrl-lib](https://github.com/facebookresearch/mbrl-lib) at `3f93ccc` from its own checkout and patch its classes at run
time; they copy none of its files. `ndm_gym/sim/mbrl_envs.py` ports a few functions to batched torch:

- pets_reacher's end-effector position (`mbrl/env/pets_reacher.py`, `get_EE_pos`) and the rewards and terminations of
  mbrl-lib's environments: mbrl-lib, MIT License, Copyright (c) Facebook, Inc. and its affiliates (text below);
- the rewards and healthy checks of Hopper, Walker2d and InvertedPendulum:
  [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) 0.26.3, MIT
  License, Copyright (c) 2016 OpenAI and Copyright (c) 2022 Farama Foundation;
- `rewards.tolerance` and the cart-pole, cheetah, cup, finger and walker rewards of the DeepMind Control Suite:
  [dm_control](https://github.com/google-deepmind/dm_control), Copyright 2017 The dm_control Authors, under the Apache
  License 2.0 ([`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0)).

## Quadruped motion tracking

The quadruped tracking task ([`docs/tasks/quadruped.md`](docs/tasks/quadruped.md)) copies no third-party file. What it
reads is downloaded by the user at pinned commits (`tools/download_lifelike.sh`) and is not redistributed:

- the Labrador motion capture of "Lifelike agility and play in quadrupedal robots using reinforcement learning and
  generative pre-trained models" (Han et al., Nature Machine Intelligence 2024;
  [Tencent-RoboticsX/lifelike-agility-and-play](https://github.com/Tencent-RoboticsX/lifelike-agility-and-play) @
  `cc9eaa9`, `data/raw_mocap_data`; its licence file is MIT, its README says the code and data are for research purposes
  only);
- the Unitree Go2 of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) @ `370c439`
  (`unitree_go2`, BSD-3-Clause).

`tools/convert_lifelike.py` calls the `quadmotion` package of
[supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped) (MIT, Copyright (c) 2026 Yuxi Liu and Houserz;
pinned at `46a81c2`) from the user's own checkout to retarget the motion capture. The joints' damping of `ndm_gym/robots/go2.py` (0.1 N m s / rad) is the value of Unitree's own model
of the Go2 ([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), `unitree_robots/go2/go2.xml`).

## Panda drawer and folding door

The [fixture checks](benchmarks/folding_doors/README.md) use the Franka Emika Panda model and meshes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
at revision `c78175e` ([Apache 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda/LICENSE)).
The download tool checks each file against its SHA-256 digest. The model and meshes are downloaded separately.

## Manipulation demonstration tracking

The manipulation tracking task ([`docs/tasks/robomimic.md`](docs/tasks/robomimic.md)) copies no third-party file. What it
reads is downloaded by the user at pinned revisions (`tools/download_robomimic.py`) and is not redistributed:

- robomimic's proficient-human demonstrations ("What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation", Mandlekar et al., CoRL 2021;
  [robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets) @ `74fa018`, v1.5, MIT),
  each with the scene it was recorded in;
- the meshes and textures of [robosuite](https://github.com/ARISE-Initiative/robosuite) @ `1a8701b` (the v1.5.0 tag, MIT) that
  those scenes name.

`ndm_gym/robots/robomimic_scenes.py` and `ndm_gym/tasks/robomimic_tracking.py` write robosuite's success tests
(`_check_success` of Lift, NutAssemblySquare and TwoArmTransport) on the simulator's body and site positions and its contact
list, as robosuite reads them; robosuite itself is not imported.

## Animal motion tracking

The animal tracking task ([`docs/tasks/animals.md`](docs/tasks/animals.md)) copies no third-party file. What it reads is
downloaded by the user at pinned revisions (`tools/download_mimic_mjx.py`) and is not redistributed:

- the reference clips of MIMIC-MJX ("MIMIC-MJX: Neuromechanical Emulation of Animal Behavior", Zhang, Yang et al., arXiv
  2511.20532; [talmolab/MIMIC-MJX](https://huggingface.co/datasets/talmolab/MIMIC-MJX) @ `b4e53a7`, MIT): stac-mjx's
  kinematics of the rat, the fruit fly and the stick insect;
- the bodies and arenas of [talmolab/vnl-playground](https://github.com/talmolab/vnl-playground) @ `c154805`
  (BSD-3-Clause); its fruit fly is [flybody](https://github.com/TuragaLab/flybody)'s (Apache-2.0).

`ndm_gym/robots/animals.py` edits the bodies as MIMIC-MJX's environments do (the rat's scale, the stick insect's gear and
foot contacts) and its termination thresholds are MIMIC-MJX's.

## Humanoid motion tracking (H1)

The humanoid tracking task ([`docs/tasks/humanoid.md`](docs/tasks/humanoid.md)) copies no third-party file. What it reads
is downloaded by the user at the pinned revision of the G1's data (`tools/download_h1.sh`, checked against
`tools/download_h1.sha256`) and is not redistributed:

- the H1 retargets of LAFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0) in the
  [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) @ `ce15729` (`h1/`,
  CC BY-NC-ND 4.0);
- the Unitree H1 description of the same dataset (`robot_description/h1`), Unitree's
  [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (`robots/h1_description`, BSD-3-Clause): the H1's
  geometry, masses, inertias, joint ranges and torque limits.

The H1's servo gains in `ndm_gym/robots/humanoid.py` are the values of Unitree's own H1 training configuration
([unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), `legged_gym/envs/h1/h1_config.py`, BSD-3-Clause),
and its joints' armature (0.1 kg m²) and damping (1 N m s / rad) those of Unitree's own MuJoCo model of the H1
([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), `unitree_robots/h1/h1.xml`, BSD-3-Clause;
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s `unitree_h1/h1.xml`, BSD-3-Clause, has the same).
The training options `--bin_starts` and `--fail_reset` of `ndm_gym/train_humanoid.py` (`ndm_gym/sim/rigid/humanoid_sim.py`)
reuse the library G1's reset statistics (`ndm_gym/sim/rigid/reset_stats.py`, ported from BlinkMimic and InstantTrack; see
below).

Two options kept for comparison, off by default, take values from other projects and no code:

- `--gains tracking`: the H1's servo gains of [HumanoidVerse](https://github.com/LeCAR-Lab/HumanoidVerse) @ `101492b`
  (`humanoidverse/config/robot/h1/h1.yaml`, MIT License) and of
  [ProtoMotions](https://github.com/NVlabs/ProtoMotions) @ `4a905b9` (`protomotions/config/robot/h1.yaml`; NVIDIA
  License, non-commercial), which give the same values;
- `--foot menagerie`: the end points and radii of the three foot capsules of
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s `unitree_h1/h1.xml` (BSD-3-Clause, Unitree
  Robotics).

The exclusion of the `fallAndGetUp` clips follows a practice of other humanoid tracking work, cited on the results page:
H2O (T. He et al., 2024) and GMT (Z. Chen et al., 2025) remove motions that their robot cannot perform.

## Partner dancing (two G1s)

The partner dance ([`docs/tasks/g1_partner_dance.md`](docs/tasks/g1_partner_dance.md)) copies no third-party file. What it
reads is obtained by the user and is not redistributed:

- clips 1922, 2203, 2257, 6735, 1995, 2255 and 2544 of InterHuman ("InterGen: Diffusion-Based Multi-human Motion Generation
  Under Complex Interactions", Liang et al., International Journal of Computer Vision 2024;
  [tr3e/InterGen](https://github.com/tr3e/InterGen) @ `b1750df`, CC BY-NC-SA 4.0; the licence file beside the data allows
  non-commercial research, education and art only). The data's folder has no revision of its own: the seven files are those
  that HoloMotion's downloader lists with their MD5 sums (`holoboxing/data/profiles/interhuman.json`, at the commit below);
- the neutral body model of SMPL v1.1.0 ("SMPL: A Skinned Multi-Person Linear Model", Loper et al., ACM Transactions on
  Graphics 2015; Max Planck Society, under SMPL's own licence), read from the user's licensed copy.

`tools/convert_interhuman.py` calls HoloRetarget of [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) (Apache-2.0;
the seven clips were converted at `f52dd81`) from the user's own checkout to retarget the clips to the G1. The clips' renders
are in [`NOTICE`](NOTICE).

## NeDO

`ndm_gym/sim/nedo/` and `benchmarks/nedo_interaction/bench_nedo_vbd.py` wrap unmodified upstream NeDO backends
installed by `scripts/install_nedo.sh` ([zhojyu/nedo](https://github.com/zhojyu/nedo) @ `50b39c71`,
[Apache-2.0](LICENSE-APACHE-2.0), and
[newton-physics/newton-neural PR #8](https://github.com/newton-physics/newton-neural/pull/8) @ `64911417`,
[Apache-2.0](LICENSE-APACHE-2.0), Copyright (c) 2026 The Newton Developers).

- `ndm_gym/sim/nedo/newton_env.py` adapts the scene geometry, contact parameters, frame-stepping loop, and scripted
  gripper drive from `newton-neural` @ `64911417` (`examples/nedo_scene.py`, `example_nedo_grasp.py`,
  `example_nedo_box_on_soft.py`, `example_nedo_cloth_on_boxes.py`, Apache-2.0) and the tetrahedral boundary-face
  extraction from `zhojyu/nedo` @ `50b39c71` (`nedo/model.py`, Apache-2.0).
- `benchmarks/nedo_interaction/bench_nedo_vbd.py` adapts the `test_final` pass criteria from the same `newton-neural`
  examples (Apache-2.0).
- Optional example scenes downloaded locally by `tools/download_nedo_examples.sh` (never redistributed) incorporate
  third-party assets from HOOD, ContourCraft, D-LAYERS, Codim-IPC, Gaia, Newton, SMPL body meshes, and AMASS/CMU MoCap
  under their respective upstream terms.

## libuipc

`ndm_gym/sim/uipc/`, `ndm_gym/worldmodels/uipc_wm.py`, `ndm_gym/worldmodels/uipc_cloth_patches.py`, and
`benchmarks/libuipc/` wrap unmodified upstream `pyuipc==0.0.30` ([spiriMirror/libuipc](https://github.com/spiriMirror/libuipc),
[Apache-2.0](LICENSE-APACHE-2.0)) and build scene setups adapted from
[spiriMirror/libuipc-samples](https://github.com/spiriMirror/libuipc-samples) @ `6f53ba00b4`
([Apache-2.0](LICENSE-APACHE-2.0)).

- Upstream meshes, URDF files, and tetrahedral assets from `libuipc-samples` are read from the user's own checkout
  (`UIPC_SAMPLES_DIR`) and are not redistributed in this repository.
- The `bunny_cloth` animation uses the Stanford Bunny mesh from `libuipc-samples` (`tetmesh/bunny0.msh`, Stanford
  Computer Graphics Laboratory) for non-commercial illustration only (see [`NOTICE`](NOTICE)).

## Tool use with a Sharpa hand

The tool-use task ([`docs/tasks/sharpa_tool.md`](docs/tasks/sharpa_tool.md)) copies no file of
[SimToolReal](https://github.com/tylerlum/simtoolreal) @ `313d5ae`; its scenes are built from a checkout the user makes at
that commit and are not redistributed.

- SimToolReal's code and DexToolBench's hammer trajectories: MIT, Copyright (c) 2026 Tyler Lum. The task's reward, goal
  advance, action and observation (`ndm_gym/tasks/sharpa_tool.py`) are ported from it, under the MIT License reproduced
  below.
- The KUKA iiwa14 model: BSD 2-Clause, Copyright (c) 2016-2019, Salvatore Virga and Marco Esposito, Technische
  Universität München (SimToolReal's `assets/licenses/kukaiiwa-LICENSE.txt`).
- The left Sharpa HA4 hand's model and meshes: as SimToolReal ships them (`assets/urdf/left_sharpa_ha4`), whose
  `package.xml` declares BSD and names no copyright holder.

## Bimanual demonstration tracking

The bimanual tracking task ([`docs/tasks/aloha.md`](docs/tasks/aloha.md)) copies no file of
[ACT](https://github.com/tonyzhaozh/act) @ `742c753` (MIT; "Learning Fine-Grained Bimanual Manipulation with Low-Cost
Hardware", Zhao et al., RSS 2023). Its scenes and meshes (ALOHA's two ViperX 300 S arms, the table, the cube, the peg and the
socket) are downloaded by the user at that commit (`tools/make_aloha_demos.py`) and are not redistributed. The arms' meshes, but
for the fingers', are Trossen Robotics' ([interbotix_ros_manipulators](https://github.com/Interbotix/interbotix_ros_manipulators),
BSD-3-Clause, Copyright (c) 2023, Trossen Robotics).

Adapted from ACT, under the MIT License reproduced below: in `tools/make_aloha_demos.py` the scripted policies' waypoints
and their interpolation (`scripted_policy.py`), the arms' start pose and the gripper's range (`constants.py`), the objects'
draws (`utils.py`), the mocap bodies' start poses (`ee_sim_env.py`) and the reward tests (`sim_env.py`); the reward tests'
geoms and stages in `ndm_gym/robots/aloha_scenes.py` and `ndm_gym/tasks/robomimic_tracking.py`. ACT and dm_control are not
imported.

## Ported code

The options of `--algo blinkmimic` ([`docs/blinkmimic.md`](docs/blinkmimic.md)) are ported from
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) @ `d264658`, which is derived from
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack), both under the MIT License reproduced below. The ported
files carry BlinkMimic's notice: `ndm_gym/algos/blinkmimic.py`, `ndm_gym/algos/eprobe.py`, `ndm_gym/core/muon.py`,
`ndm_gym/sim/rigid/reset_stats.py`, `ndm_gym/tasks/contact.py` and `ndm_gym/worldmodels/semi_implicit.py`. Adapted parts of
`ndm_gym/train.py`, `evaluate.py`, `buffer.py`, `algos/common.py`, `core/normalizer.py`, `sim/rigid/isaaclab_mjwarp.py`,
`tests/test_eprobe.py` and `tests/test_blinkmimic.py` are under the same license.

## BlinkMimic

```
MIT License

Copyright (c) 2026 Fuyi Chen
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## InstantTrack

```
MIT License

Copyright (c) 2026 Huy-Quang-Dao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## mbrl-lib

```
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ACT

```
MIT License

Copyright (c) 2023 Tony Z. Zhao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## SimToolReal

```
MIT License

Copyright (c) 2026 Tyler Lum

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Wuji Hand piano

- The unmounted Wuji Hand 2 beta2 hand descriptions and STL meshes come from Wuji Technology under MIT. The downloader fetches the upstream license at the same revision. [Wuji Technology, revision c2cd7f8](https://github.com/wuji-technology/wuji-description/tree/c2cd7f8d1ef8b6dc8cb907c17daa5a88b4442d95)
- The passive keyboard comes from Eden’s asset dataset. Its authors credit RoboPianist, Copyright 2023 The RoboPianist Authors, Apache-2.0. The downloader fetches the keyboard and the accompanying attribution. [Pinned keyboard and notice](https://huggingface.co/datasets/Kashu7100/eden_assets/tree/f409faaf65d8a996425cc71a035c30845c7314d8/objects/piano)
- The benchmark adapts Eden’s *Ode to Joy* arrangement and five-finger exercise (`eden/tasks/piano/songs.py`), its framewise scoring (`custom_terms/metrics.py`) and its piano configuration to MuJoCo-Warp: Copyright 2026 Kashu Yamazaki, Apache-2.0. `ndm_gym/tasks/piano.py` and `benchmarks/wuji_piano/five_finger_scale.py` state what they take and how they differ; the simulator integration, learning objectives and evaluation code are this repository's. [Eden at revision 148d972](https://github.com/embodied-ai-nexus/Eden/tree/148d972beaee94b801c6a55808f00445bedb381b) · [Eden Apache-2.0 license](benchmarks/wuji_piano/EDEN_LICENSE)

## Wuji Hand 2 cube reorientation

The scene exporter and official evaluator use [Wuji Technology's wuji-mjlab v2026.9.27](https://github.com/wuji-technology/wuji-mjlab/tree/26b99c6338641e8edc17caf87922e6e1767121fa).
The NDM Gym task follows its observation layout, action processing and success criterion.
The [setup instructions](benchmarks/wuji_reorientation/README.md#export-the-scene-once)
fetch the source and assets into a local checkout. The WebP preview renders the Wuji hand and textured
cube from this checkout, Copyright 2026 Wuji Technology Co., Ltd.
[Apache-2.0 license](https://github.com/wuji-technology/wuji-mjlab/blob/26b99c6338641e8edc17caf87922e6e1767121fa/LICENSE)
and [upstream notices](https://github.com/wuji-technology/wuji-mjlab/blob/26b99c6338641e8edc17caf87922e6e1767121fa/NOTICE).

The palm-frame state, contact predictions and training configuration draw on
[CumulusAlpha's Dex-Supermimic](https://github.com/CumulusAlpha/Dex-Supermimic/tree/64284e1c6171bcc4c636adf3fb877184fb3229fe)
at revision `64284e1` ([Apache-2.0](https://github.com/CumulusAlpha/Dex-Supermimic/blob/64284e1c6171bcc4c636adf3fb877184fb3229fe/LICENSE)).
We consulted the model interfaces and checkpoint layout. The Wuji task uses NDM Gym's HandSuperMimic
policy and value updates with a task-specific dynamics model. No upstream trainer or weights are bundled.
