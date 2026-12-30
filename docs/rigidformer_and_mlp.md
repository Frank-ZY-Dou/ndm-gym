# Transformer or MLP?

<a name="rigidformer-or-mlp"></a>


Both networks predict the next state from the current state and the action. The MLP reads all bodies as one vector, with separate weights
for each body. The Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)) reads one
token per body, with the same weights for every body. Which one fits which task, and what does it cost?

**With many objects, the Transformer is clearly more accurate given enough training time. For one robot with plenty of data, the MLP is
enough and faster.**

Two tasks do not follow this rule:

- A hand with an apple has 18 bodies, yet the Transformer's error is only 5.5 % lower.
- A muscle-actuated character has a single body plan, yet the Transformer still leads.

## When to use which

- **Many bodies that move on their own: the Transformer.** On rods, dominoes, pushed blocks, falling cubes and cloth, its error is 43 to
  87 % lower once both have trained to their own stop, and it is lower for every seed. On the pile, its error is higher for 2 of 5 seeds.
- **One robot and plenty of data: the MLP.** On the 40 clips, its return is 0.009 higher with both algorithms after the same 3 h. With two
  G1s, returns are within 0.002.
- **One body plan with muscles: the Transformer for the lowest error, the MLP for shorter training.** The Transformer's error is 9 % lower
  with SuperTrack and 16 % lower with SuperMimic.
- **A robot and an object: the Transformer to predict the object and the contact force, the MLP for speed.**

## Accuracy

*Own stop*: each network trains until its error stops falling. **Bold**: the better value, where the two ranges
(mean ± standard deviation) do not overlap.
A value without a spread has no bold.

| <sub>task, what is measured</sub> | <sub>Transformer</sub> | <sub>MLP</sub> |
|---|---:|---:|
| **Humanoids** |  |  |
| One G1, 40 motion clips<br><sub>MPJPE after 3 h, SuperTrack, mm</sub> | 11.4<br><sub>± 0.1</sub> | **10.8**<br><sub>± 0.2</sub> |
| <sub>MPJPE after 3 h, SuperMimic, mm</sub> | 17.4<br><sub>± 0.3</sub> | **16.4**<br><sub>± 0.3</sub> |
| <sub>clips failed of 40 under pushes of 2 m/s, after 3 h, SuperTrack</sub> | **14.7**<br><sub>± 2.3</sub> | 21.7<br><sub>± 0.6</sub> |
| <sub>clips failed of 40 under pushes of 2 m/s, after 3 h, SuperMimic</sub> | 12.3<br><sub>± 2.9</sub> | 11.7<br><sub>± 1.5</sub> |
| <sub>return after 3 h, SuperTrack</sub> | 0.890<br><sub>± 0.003</sub> | **0.899**<br><sub>± 0.003</sub> |
| <sub>return after 3 h, SuperMimic</sub> | 0.904<br><sub>± 0.002</sub> | **0.913**<br><sub>± 0.002</sub> |
| Two G1s, one two-person clip<br><sub>MPJPE after about 0.5 h, SuperTrack, mm</sub> | 14.7<br><sub>± 0.2</sub> | **14.1**<br><sub>± 0.2</sub> |
| <sub>MPJPE after about 0.5 h, SuperMimic, mm</sub> | 17.0<br><sub>± 0.7</sub> | 16.0<br><sub>± 0.7</sub> |
| <sub>return after about 0.5 h, SuperTrack</sub> | 0.8938<br><sub>± 0.0016</sub> | 0.8925<br><sub>± 0.0011</sub> |
| <sub>return after about 0.5 h, SuperMimic</sub> | 0.9038<br><sub>± 0.0010</sub> | 0.9055<br><sub>± 0.0011</sub> |
| Human-object scenes, 13 tasks, prediction<br><sub>object error, equal updates, MLP = 1, SuperTrack</sub> | 0.76 | 1 |
| <sub>object error, equal updates, MLP = 1, SuperMimic</sub> | 0.81 | 1 |
| <sub>contact force error, equal updates, MLP = 1, SuperTrack</sub> | 0.74 | 1 |
| <sub>contact force error, equal updates, MLP = 1, SuperMimic</sub> | 0.74 | 1 |
| <sub>robot error, equal updates, MLP = 1, SuperTrack</sub> | 0.90 | 1 |
| <sub>robot error, equal updates, MLP = 1, SuperMimic</sub> | 0.93 | 1 |
| **Muscles** |  |  |
| Muscle-actuated character<br><sub>MPJPE, heading frame, best checkpoint of at most 3 h, SuperTrack, mm</sub> | **35.1**<br><sub>± 0.7</sub> | 38.5<br><sub>± 1.1</sub> |
| <sub>MPJPE, heading frame, best checkpoint of at most 3 h, SuperMimic, mm</sub> | **38.5**<br><sub>± 3.4</sub> | 45.7<br><sub>± 2.5</sub> |
| <sub>share of episodes that end early, SuperTrack</sub> | **0.0004**<br><sub>± 0.0008</sub> | 0.011<br><sub>± 0.005</sub> |
| <sub>share of episodes that end early, SuperMimic</sub> | **0.009**<br><sub>± 0.014</sub> | 0.053<br><sub>± 0.014</sub> |
| **Objects, cloth, soft bodies** |  |  |
| 8 dominoes<br><sub>error after 32 frames, own stop, mm</sub> | **28.517**<br><sub>± 2.150</sub> | 76.989<br><sub>± 3.825</sub> |
| 6 pushed blocks<br><sub>error after 32 frames, own stop, mm</sub> | **50.586**<br><sub>± 7.528</sub> | 118.650<br><sub>± 5.535</sub> |
| 10 blocks, one pushed to a goal by a planner<br><sub>goals reached, %</sub> | **66.67**<br><sub>± 6.12</sub> | 0.33<br><sub>± 0.75</sub> |
| Pile of 8 objects<br><sub>error after 32 frames, own stop, mm</sub> | 59.932<br><sub>± 28.459</sub> | 75.853<br><sub>± 2.027</sub> |
| 6 elastic rods (48 nodes)<br><sub>error after 32 frames, own stop, mm</sub> | **3.78**<br><sub>± 1.25</sub> | 29.03<br><sub>± 1.05</sub> |
| 128 falling cubes, first data set<br><sub>error after 32 frames, own stop, mm</sub> | **39.04**<br><sub>± 0.55</sub> | 71.59<br><sub>± 3.98</sub> |
| 128 falling cubes, second data set<br><sub>error after 32 frames, own stop, mm</sub> | **38.73**<br><sub>± 0.59</sub> | 69.56<br><sub>± 2.88</sub> |
| Robot hand and apple (18 bodies)<br><sub>error after 32 frames, own stop, mm</sub> | **61.94**<br><sub>± 1.12</sub> | 65.55<br><sub>± 0.81</sub> |
| Cloth on a rigid bunny (32 patches)<br><sub>error after 32 frames, own stop, mm</sub> | **37.97**<br><sub>± 0.59</sub> | 66.71<br><sub>± 1.16</sub> |

## When training time is short

The same tasks, with the clock as the limit. On the 128 cubes the MLP is ahead during the first 10-20 s of training, and the Transformer
from 40 s on.

| <sub>task, what is measured</sub> | <sub>Transformer</sub> | <sub>MLP</sub> |
|---|---:|---:|
| **Objects, cloth, soft bodies** |  |  |
| 8 dominoes<br><sub>error at the MLP's training time, mm</sub> | 67.107<br><sub>± 15.288</sub> | 76.989<br><sub>± 3.825</sub> |
| 6 pushed blocks<br><sub>error at the MLP's training time, mm</sub> | **92.026**<br><sub>± 11.640</sub> | 118.650<br><sub>± 5.535</sub> |
| Pile of 8 objects<br><sub>error at the MLP's training time, mm</sub> | 68.770<br><sub>± 21.505</sub> | 75.853<br><sub>± 2.027</sub> |
| 6 elastic rods<br><sub>time to the MLP's best error</sub> | 3.0 s | 4.1 s |
| <sub>error at the MLP's training time, mm</sub> | **7.20**<br><sub>± 1.62</sub> | 29.03<br><sub>± 1.05</sub> |
| 128 falling cubes, first data set<br><sub>time to the MLP's best error</sub> | 30.5 s | 14.2 s |
| <sub>error at the MLP's training time, mm</sub> | 86.87<br><sub>± 8.81</sub> | **71.59**<br><sub>± 3.98</sub> |
| 128 falling cubes, second data set<br><sub>time to the MLP's best error</sub> | 25.4 s | 12.9 s |
| <sub>error at the MLP's training time, mm</sub> | 80.34<br><sub>± 8.57</sub> | 69.56<br><sub>± 2.88</sub> |
| Robot hand and apple<br><sub>time to the MLP's best error</sub> | 2.2 s | 1.3 s |
| <sub>error at the MLP's training time, mm</sub> | **61.71**<br><sub>± 1.36</sub> | 65.55<br><sub>± 0.81</sub> |
| Cloth on a rigid bunny<br><sub>time to the MLP's best error</sub> | 2.8 s | 16.8 s |
| <sub>error at the MLP's training time, mm</sub> | **38.01**<br><sub>± 0.76</sub> | 66.71<br><sub>± 1.16</sub> |

## Size and time per step

Each cell reads Transformer / MLP. The Transformer has 1.4 to 4.3 times fewer parameters where both counts are reported. A training step on
the objects takes 2.4 to 7.9 times as long, an iteration of policy training 1.4 to 2.6 times.

| <sub>task</sub> | <sub>parameters</sub> | <sub>time per training step</sub> |
|---|---:|---:|
| **Humanoids** |  |  |
| One G1, SuperTrack | <sub>not reported</sub> | 244 / 171 ms per iteration |
| One G1, SuperMimic | <sub>not reported</sub> | 412 / 161 ms per iteration |
| Two G1s, SuperTrack | <sub>not reported</sub> | 412 / 192 ms per iteration |
| Two G1s, SuperMimic | <sub>not reported</sub> | 315 / 172 ms per iteration |
| **Objects, cloth, soft bodies** |  |  |
| 8 dominoes | <sub>not reported</sub> | 163.9 / 36.4 ms |
| 6 pushed blocks | <sub>not reported</sub> | 170.2 / 38.6 ms |
| Pile of 8 objects | <sub>not reported</sub> | 173.8 / 39.8 ms |
| 6 elastic rods | 0.62 / 0.85 M | 11.8 / 1.8 ms |
| 128 falling cubes, first data set | 1.41 / 6.04 M | 41.6 / 5.3 ms |
| 128 falling cubes, second data set | 1.41 / 6.10 M | 41.1 / 5.4 ms |
| Robot hand and apple | 0.63 / 1.12 M | 8.7 / 1.8 ms |
| Cloth on a rigid bunny | 0.63 / 1.27 M | 11.3 / 4.7 ms |

### As a simulator

Million robot-steps per second, with 4,096 worlds on one A100 40GB SXM4
([details](../benchmarks/ndm_speed/results.md#both-algorithms-beside-the-simulator)). The simulator is Isaac Lab with MuJoCo Warp.

| <sub>scene</sub> | <sub>Transformer</sub> | <sub>MLP</sub> | <sub>simulator</sub> |
|---|---:|---:|---:|
| Two G1s, SuperTrack | 5.09 | 22.95 | 0.308 |
| Two G1s, SuperMimic | 5.08 | 22.12 | 0.308 |
| G1 and a suitcase, SuperTrack | 1.44 | 6.67 | 0.226 |
| G1 and a suitcase, SuperMimic | 1.43 | 6.77 | 0.226 |
| G1 and a door, SuperTrack | 1.44 | 6.97 | 0.286 |
| G1 and a door, SuperMimic | 1.44 | 6.96 | 0.286 |
| G1 and a stair, SuperTrack | 1.44 | 6.65 | 0.228 |
| G1 and a stair, SuperMimic | 1.43 | 6.75 | 0.228 |

The Transformer makes 5.0 to 16.5 times as many steps as the simulator, the MLP 24.3 to 74.5 times. The MLP is 4.4 to 4.8 times as fast as
the Transformer.

## Does the gain grow with the number of bodies?

- **Within a scene: on the dominoes only.** Both networks were trained at two counts. The Transformer's share of the MLP's error is 0.37 on 8
  dominoes and 0.26 on 14, and 0.43 and 0.41 on 6 and 10 pushed blocks. On piles of 8 and 14 objects it is 0.79 and 0.61, but two of the five
  Transformer runs on 8 objects did not train (94 and 88 mm; the other three 36 to 41 mm). Without them it is 0.52 on 8 objects, so the gain
  is smaller on 14.
- **Across scenes, no.** The Transformer gains more on 8 dominoes than on 128 cubes. The hand with the apple has 18 bodies and gains little.
  Over the 8 object scenes, the rank correlation between the number of tokens and that share is -0.02.
- Large gains appear where many similar parts interact: objects in contact, the nodes of a rod, the patches of a cloth. No test here
  isolates the cause.

![The Transformer's error as a share of the MLP's, over the number of bodies](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/rf/rigidformer_and_mlp.webp)

<p align="center"><sub>Error after 32 frames or steps. Objects, hand, rods and cloth: own stop. One G1: after the same 3 h.<br>
Object moved by a G1: equal updates, median of 13 tasks. Points of one label: two algorithms or two data sets.</sub></p>

## Limits

- **Tuning.** Both networks had equal tuning on dominoes, blocks and the pile. Neither was tuned on rods, cubes, the hand, the cloth or the
  human-object predictions. The Transformer had more tuning on one G1 (21 and 19 runs against 12, then further rounds for both), two G1s (6
  rounds of two runs against 2 rounds) and the muscles (36 runs against 32).
- **Learning rates.** On dominoes, blocks and the pile, both networks tried 1e-3, 2e-3 and 4e-3. The lowest was the MLP's best in all three
  scenes and the Transformer's on the pile; the highest was the Transformer's best on the blocks. Better rates may lie outside this range.
- **Size.** No row compares networks of equal size.
- **Inputs.** On the muscles, only the Transformer reads the muscle force on each body. On dominoes, blocks and the pile, only the MLP reads
  where each object is in the room.
- **Intervals.** Values are 95 % intervals for Transformer minus MLP. Return on the 40 clips: -0.009 [-0.016, -0.002] with SuperTrack and
  -0.009 [-0.014, -0.004] with SuperMimic. Muscles, heading frame: -3.4 [-5.7, -1.1] and -7.2 [-14.2, -0.2] mm.
- **Few runs.** The human-object predictions have one fit per model.
- **Speed.** Only the simulator for the two G1s was engineered for speed. All other times here were not.

## Results pages

[One G1](../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14) ·
[two G1s](../benchmarks/g1_boxing/results.md) · [human-object scenes](../benchmarks/ndm_speed/results.md) ·
[muscles](../benchmarks/musclevae/results.md#the-transformer-against-the-mlp) · [many objects and planning](multibody_contact.md) ·
[rods, cubes, hand and apple, cloth](libuipc.md) · [the Transformer's design](rigidformer_backbone.md)
