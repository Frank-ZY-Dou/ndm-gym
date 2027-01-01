# Mobile manipulation: plan

A wheeled base carries an arm with a parallel gripper, and later a dexterous hand. The robot opens drawers and doors and
moves objects around a room, trained with SuperTrack and SuperMimic through MLP and RigidFormer world models on
MuJoCo-Warp.

Most mobile manipulation benchmarks attach a grasped object to the gripper and place the base where it should go. That is
where a world model has the most to learn, so here both stay in the physics: the fingers hold objects by friction, and the
base is driven.

Tasks, in the order we plan them:

1. Opening and closing drawers, cabinet doors and a fridge, from [RoboCasa](https://github.com/robocasa/robocasa)'s atomic
   tasks ([paper](https://arxiv.org/abs/2406.02523)).
2. Picking and placing, after [ManiSkill-HAB](https://github.com/arth-shukla/mshab)'s Pick and Place
   ([paper](https://arxiv.org/abs/2412.13211)).
3. Kitchen pick-and-place with navigation, from RoboCasa.
4. Long-horizon rearrangement, after the Home Assistant Benchmark of [Habitat 2.0](https://arxiv.org/abs/2106.14405).
5. Catching with a dexterous hand on a mobile base, after [Catch It!](https://github.com/hang0610/Catch_It)
   ([paper](https://arxiv.org/abs/2409.10319)).

The robots are RoboCasa's Panda on an Omron base and [TIAGo](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_tiago)
from MuJoCo Menagerie. The base moves on three planar joints (x, y and yaw), as in most GPU training setups. Scenes and
objects are downloaded by script, not redistributed.

Both algorithms get the same options, tuning rounds, seeds and stopping rule on every task. Each task also compares the
world models' speed with [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp)'s on the same scenes. Results will
follow in this pull request.
