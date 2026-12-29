# Multiphysics contact world models (libuipc)

Incremental Potential Contact (IPC) couples rigid affine bodies (ABD), Neo-Hookean tetrahedral finite elements (FEM),
thin cloth shells, and Kirchhoff elastic rods inside one intersection-free contact step.

On multi-body scenes with strong contact or elastic coupling, a flattened MLP mixes all coordinates into one dense
vector. A **Transformer-based network structure** (i.e., RigidFormer,
[Dou et al., 2026](https://arxiv.org/abs/2605.09196)) represents each physical unit (rod vertex, rigid/soft cube, hand
link, or geodesic cloth patch) as a token, using token-level attention with shared pairwise interaction weights.

Here NDM Gym compares both backbones side by side on four randomized [`libuipc`](https://github.com/spiriMirror/libuipc) (`pyuipc==0.0.30`)
scenes (five variants, called arms below; seeds 10–15, 1× A100 40GB PCIe).

| goal | configuration | result |
|---|---|---|
| most accurate | token-level Transformer (`UipcWorldModel` and Patch-NDM `BunnyClothWorldModel`, 0.62–1.41M params) | 32-frame open-loop RMSE at each run's own stop lower on 30 of 30 seed pairs (−5.5% to −87.0% relative to the flattened MLP) with 1.4–4.3× fewer parameters; seeds 10–15, 1× A100 40GB PCIe |
| time to the target, not engineered | both networks, trained with `--no-sync --fused-adamw --amp bf16 --compile --cuda-graph` | training time to the weaker network's best validation error, MLP / Transformer: rods 4.1 / 3.0 s, stack base 14.2 / 30.5 s, stack floor 12.9 / 25.4 s, hand 1.3 / 2.2 s, cloth 16.8 / 2.8 s; seeds 10–15, 1× A100 40GB PCIe |

**In short:** at equal steps the Transformer is lower on all five arms. At equal training time it is lower on the rods, the
hand and the cloth. On the two 128-cube stacks the MLP is ahead during the first 10–20 s of training, and the Transformer
from 40 s on.

| `kirchhoff_rod_bending` (6 elastic rods) | `abd_fem_cube_stack` (64 ABD + 64 FEM cubes) |
|---|---|
| ![Kirchhoff rod bending](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/kirchhoff_rod_bending.webp) | ![ABD-FEM cube stack](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/abd_fem_cube_stack.webp) |
| **`robot_hand_grasp_apple` (17-link hand + free apple)** | **`bunny_cloth` (cloth draping on Stanford Bunny)** |
| ![Robot hand grasping apple](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/robot_hand_grasp_apple.webp) | ![Cloth draping on Stanford Bunny](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/bunny_cloth.webp) |

<p align="center"><sub>Ground-truth <code>libuipc</code> trajectories (<code>pyuipc==0.0.30</code>, Apache-2.0; <code>bunny_cloth</code> depicts the Stanford Bunny for non-commercial illustration only, <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">see NOTICE</a>).</sub></p>

## In one table

Open-loop position RMSE in mm, MLP / Transformer (mean over seeds 10–15, 1× A100 40GB PCIe). Each pair of runs is read at the
step, and at the training time, at which the first of the two stops:

| scene arm | 8 frames, equal steps | 8 frames, equal training time |
| --- | ---: | ---: |
| `kirchhoff_rod_bending` (6 rods) | 5.78 / **0.85** −85.4% | 5.79 / **1.81** −68.7% |
| `abd_fem_cube_stack` base (128 cubes) | 13.46 / **7.05** −47.6% | 13.46 / 14.72 +9.4%, mixed 1:5 |
| `abd_fem_cube_stack` floor† (128 cubes) | 13.49 / **6.90** −48.8% | 13.49 / 14.12 +4.7%, level 2:4 |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 6.31 / 5.57 −11.8% | 6.47 / 5.54 −14.3% |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 16.60 / **14.00** −15.7% | 16.60 / **13.98** −15.8% |

Over 32 frames, and the cost of a step:

| scene arm | 32 frames, equal steps | 32 frames, equal training time | one Transformer step, in MLP steps |
| --- | ---: | ---: | ---: |
| `kirchhoff_rod_bending` (6 rods) | 29.02 / **4.02** −86.2% | 29.03 / **7.20** −75.2% | 6.7 |
| `abd_fem_cube_stack` base (128 cubes) | 71.59 / **43.07** −39.8% | **71.59** / 86.87 +21.4% | 7.9 |
| `abd_fem_cube_stack` floor† (128 cubes) | 69.56 / **41.81** −39.9% | 69.56 / 80.34 +15.5% | 7.6 |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 65.67 / **61.94** −5.7% | 65.55 / **61.71** −5.9% | 4.9 |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 68.46 / **37.97** −44.5% | 66.71 / **38.01** −43.0% | 2.4 |

*Bold: the better value, where the two ranges (mean ± standard deviation over the six seeds) do not overlap. A cell without a word: the
means differ by more than 5%, and the same network is lower in all six pairs. Level: the means are within 5%. Mixed: more than 5% apart, but
the pairs disagree. 1:5: the Transformer is lower in one pair, the MLP in five.*

- **Why the two readings differ:** one Transformer step takes as long as 2.4–7.9 MLP steps. On the stacks the MLP's run ends
  after 9–25 s, when the Transformer has made 230–611 of its 5,750–8,500 steps.
- **One-time work:** compiling and recording the training step takes the Transformer 10–12 s longer
  ([with this added](#equal-training-time)).
- **Equal setup:** same trajectories, rollout windows, AdamW + cosine schedule, plateau stopping and training step. In the
  earlier runs with a plain 32-bit step (seeds 7–9, two budgets) the Transformer is lower on all 15 pairs too
  ([every run](#earlier-runs-with-the-plain-32-bit-step)).
- **Disclosures:** † the base and floor-clearance arms use separately collected datasets (compare only within an arm); ‡ the
  17 driven hand links are teacher-forced, only the apple is stepped; § `K=32, m=6` geodesic patches, encoding floor
  10.42 mm; 32-frame edge strain p99 0.83 (MLP) and 0.50 (Transformer).

## Architecture and code

Incremental Potential Contact (IPC) couples affine rigid bodies (ABD), Neo-Hookean tetrahedral finite elements (FEM),
thin cloth shells, and Kirchhoff elastic rods inside one implicit barrier-potential step, guaranteeing intersection-free
frictional contact.

Learning a neural dynamics model (NDM) of these multi-body scenes poses a structural trade-off. A flattened multilayer
perceptron (MLP) mixes all bodies into one dense vector. The **Transformer-based model** represents each physical unit
(rod node, rigid/soft cube, hand link, or geodesic cloth patch) as a token with pairwise interaction attention. It
updates dynamics through semi-implicit acceleration integration.

NDM Gym wraps [`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc) (`pyuipc==0.0.30`, Apache-2.0) and
[`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) @ `6f53ba00b4` (Apache-2.0) through
`ndm_gym.sim.uipc` and evaluates the flattened MLP and token-level Transformer backbones side by side across four
multiphysics IPC workloads (five benchmark arms, six seeds each, 1× A100-PCIE-40GB;
[earlier runs](#earlier-runs-with-the-plain-32-bit-step) with three seeds each, 1× A100-SXM4-40GB).

## Results

*Four multiphysics IPC scenes randomized over physical stiffness, friction, geometry, and initial conditions: six
cantilevered elastic rods (`kirchhoff_rod_bending`), 128 interleaved rigid ABD and soft FEM cubes dropping onto a floor
(`abd_fem_cube_stack`, tested both with and without a non-affine floor-clearance input channel), a 17-link robot hand
picking, transporting, and placing a free rigid apple (`robot_hand_grasp_apple`, driven hand links teacher-forced), and
a deformable cloth draping over a rigid Stanford Bunny (`bunny_cloth`, encoded via `K=32` geodesic patches with `m=6`
local PCA modes; encoding reconstruction floor 10.42 mm).*

*Both architectures share identical training data, rollout windows, AdamW + cosine schedule, and plateau stopping
(`eval_every=250`, `patience=4`, `min_gain=0.01`) within each budget.*

| goal | configuration | result |
|---|---|---|
| `kirchhoff_rod_bending`: most accurate | `UipcWorldModel` Transformer (`dim=128, layers=3, heads=4`, 0.62M params) | 8f 0.79 ± 0.26 mm, 32f 3.78 ± 1.25 mm (−87.0% relative to MLP 29.03 mm); seeds 10–15, 1× A100-PCIE-40GB |
| `abd_fem_cube_stack` (base): most accurate | `UipcWorldModel` Transformer (`dim=192, layers=3, heads=6`, 1.41M params) | 8f 6.10 ± 0.12 mm, 32f 39.04 ± 0.55 mm (−45.5% relative to MLP 71.59 mm); seeds 10–15, 1× A100-PCIE-40GB |
| `abd_fem_cube_stack` (floor channel): most accurate | `UipcWorldModel` Transformer + `exp_min_y` clearance (1.41M params) | 8f 6.08 ± 0.12 mm, 32f 38.73 ± 0.59 mm (−44.3% relative to MLP 69.56 mm); seeds 10–15, 1× A100-PCIE-40GB |
| `robot_hand_grasp_apple`: most accurate | `UipcWorldModel` Transformer (`dim=128, layers=3, heads=4`, 0.63M params) | 8f 5.57 ± 0.14 mm, 32f 61.94 ± 1.12 mm (−5.5% relative to MLP 65.55 mm); seeds 10–15, 1× A100-PCIE-40GB |
| `bunny_cloth`: most accurate | `BunnyClothWorldModel` Patch-NDM Transformer (`K=32, m=6`, 0.63M params) | 8f 14.00 ± 0.13 mm, 32f 37.97 ± 0.59 mm (−43.1% relative to MLP 66.71 mm); seeds 10–15, 1× A100-PCIE-40GB |
| all five arms: time to the target, not engineered | both networks, trained with `--no-sync --fused-adamw --amp bf16 --compile --cuda-graph` | training time to the weaker network's best validation error, MLP / Transformer: rods 4.1 / 3.0 s, stack (base) 14.2 / 30.5 s, stack (floor) 12.9 / 25.4 s, hand 1.3 / 2.2 s, cloth 16.8 / 2.8 s; seeds 10–15, 1× A100-PCIE-40GB |

**At equal steps the Transformer is lower on all five arms at 8, 16 and 32 frames. At equal training time it is lower on the
rods, the hand and the cloth. On the two 128-cube stacks the MLP is ahead during the first 10–20 s of training, and the
Transformer from 40 s on.**

- **Equal steps:** the Transformer's error is lower in all six pairs of every arm and horizon, with 1.4–4.3× fewer
  parameters: by 11.8–85.4% at 8 frames and by 5.7–86.2% at 32 frames.
- **Equal training time:** one Transformer step takes 6.7 (rods), 7.9 (base stack), 7.6 (floor stack), 4.9 (hand) and 2.4
  (cloth) times an MLP step. On the stacks its error is therefore still 21.4% (base) and 15.5% (floor) higher at 32 frames
  when the MLP's run ends, after 9–25 s.
- **One-time work:** compiling and recording the training step takes the Transformer 10–12 s longer. With this added, it
  has nothing yet on the rods and the hand when the MLP's run ends.

| `kirchhoff_rod_bending` (6 elastic rods) | `abd_fem_cube_stack` (64 ABD + 64 FEM cubes) |
|---|---|
| ![Kirchhoff rod bending](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/kirchhoff_rod_bending.webp) | ![ABD-FEM cube stack](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/abd_fem_cube_stack.webp) |
| **`robot_hand_grasp_apple` (17-link hand + free apple)** | **`bunny_cloth` (cloth draping on Stanford Bunny)** |
| ![Robot hand grasping apple](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/robot_hand_grasp_apple.webp) | ![Cloth draping on Stanford Bunny](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/bunny_cloth.webp) |

*Ground-truth `libuipc` trajectories (`pyuipc==0.0.30`) rendered with `tools/render_libuipc_rollout.py`.*

### Open-loop predictions

| `kirchhoff_rod_bending`, predicted | `abd_fem_cube_stack` (base), predicted | `bunny_cloth`, predicted |
|---|---|---|
| ![Kirchhoff rod bending, predicted by the Transformer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/kirchhoff_rod_bending_rigidformer.webp) | ![ABD-FEM cube stack, predicted by the Transformer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/abd_fem_cube_stack_rigidformer.webp) | ![Cloth draping on Stanford Bunny, predicted by the Transformer](https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/libuipc/bunny_cloth_rigidformer.webp) |

*The Transformer's open-loop predictions (seed 7 of the earlier runs) of each scene's first test episode, from its first
two recorded frames, with no later correction.*

Each clip runs past the 32 frames of the tables below, and its error ends higher. The model learns contact from data and
has no barrier against penetration: small spots of the bunny show through the cloth from about frame 34, cubes overlap
from about frame 45, and the bunny's ears come through the cloth from about frame 76.

`robot_hand_grasp_apple` has no predicted clip, because the predicted apple does not stay in the hand: rolled out from
the grasp (frame 149) to the end of the 8 test episodes, it ends on average 739.7 ± 77.8 mm from its recorded position
with the Transformer and 1,153.0 ± 439.2 mm with the MLP (earlier runs, seeds 7–9, 1× A100-SXM4-40GB).

## Equal steps and equal training time

### How a pair is compared

A pair is an MLP run and a Transformer run with the same seed, data, rollout window, learning rate and stopping rule.
Each run is evaluated every 250 steps, and once more at the times of the tables below.

It keeps the checkpoint with the lowest 32-frame validation error and stops when that error no longer falls
(`patience=4`, `min_gain=0.01`; at most 12,000 steps). All 60 runs stopped by this rule.

- **Training time** is the time of the training steps alone, without any evaluation.
- **One-time work** is compiling a step's kernels and recording the step, once per run, before its training starts. Every
  run here starts from an empty compile cache. Each comparison in time is given twice: for the training time alone, and
  with each run's own one-time work added.
- **A reading** at a step or a time takes each network's best checkpoint on the validation set up to there. A run that has
  stopped keeps its last best. "none yet" means that the network has no evaluated checkpoint at that time.
- **Cells** read MLP / Transformer: open-loop position RMSE on the test episodes in mm, the mean over six seeds. The
  percentage is the Transformer's error relative to the MLP's.
- **Bold**: the better value, where the two ranges (mean ± standard deviation over the six seeds) do not overlap.
- **Lower** (a cell without a word): the means differ by more than 5%, and the same network is lower in all six pairs. **Level**: the
  means differ by at most 5%. **Mixed**: they differ by more than 5%, but the six pairs do not all agree. "1:5" means that
  the Transformer is lower in one pair and the MLP in five.

Short names: **rods** is `kirchhoff_rod_bending`; **stack, base** and **stack, floor** are `abd_fem_cube_stack` (128 cubes)
without and with the floor-clearance channel; **hand and apple** is `robot_hand_grasp_apple`; **cloth** is `bunny_cloth`.

Times are "time to the target, not engineered", each run on its own A100-PCIE-40GB.
[Every seed's numbers](libuipc_seeds.md) are on a page of their own.

### Equal steps

Both runs of a pair are read at the step at which the first of the two stops.

| scene | steps | 8 frames | 16 frames | 32 frames |
|---|---:|---:|---:|---:|
| rods | 1,250–3,250 | 5.78 / **0.85** −85.4% | 15.14 / **2.09** −86.2% | 29.02 / **4.02** −86.2% |
| stack, base | 1,750–4,750 | 13.46 / **7.05** −47.6% | 30.05 / **16.20** −46.1% | 71.59 / **43.07** −39.8% |
| stack, floor | 2,000–4,500 | 13.49 / **6.90** −48.8% | 29.89 / **15.80** −47.1% | 69.56 / **41.81** −39.9% |
| hand and apple | 1,250 | 6.31 / 5.57 −11.8% | 20.38 / **19.02** −6.7% | 65.67 / **61.94** −5.7% |
| cloth | 2,000–2,750 | 16.60 / **14.00** −15.7% | 31.83 / **22.31** −29.9% | 68.46 / **37.97** −44.5% |

**The Transformer is lower on all five arms at all three horizons, in all six pairs each.**

### Equal training time

Both runs of a pair are read at the training time at which the first of the two stops. In all 30 pairs this is the MLP's
run.

| scene | time (s) | 8 frames | 16 frames | 32 frames |
|---|---:|---:|---:|---:|
| rods | 2.1–10.4 | 5.79 / **1.81** −68.7% | 15.15 / **4.07** −73.1% | 29.03 / **7.20** −75.2% |
| stack, base | 9.3–24.9 | 13.46 / 14.72 +9.4%, mixed 1:5 | 30.05 / 33.41 +11.2%, mixed 1:5 | **71.59** / 86.87 +21.4% |
| stack, floor | 11.1–24.4 | 13.49 / 14.12 +4.7%, level 2:4 | 29.89 / 31.55 +5.5%, mixed 1:5 | 69.56 / 80.34 +15.5% |
| hand and apple | 2.2–4.0 | 6.47 / 5.54 −14.3% | 20.51 / 18.95 −7.6% | 65.55 / **61.71** −5.9% |
| cloth | 17.7–20.1 | 16.60 / **13.98** −15.8% | 31.44 / **22.29** −29.1% | 66.71 / **38.01** −43.0% |

- **Rods, hand and cloth:** the Transformer is lower at every horizon.
- **Stacks:** the MLP is lower at 32 frames, in all six pairs. At 8 and 16 frames the Transformer's mean is 4.7–11.2%
  higher, and one or two of the six pairs go the other way.
- **Why the stacks differ:** one Transformer step takes 7.6–7.9 times an MLP step there. When the MLP's run ends after
  1,750–4,750 steps, the Transformer has made 230–611.

With each run's one-time work added:

| scene | time (s) | 8 frames | 16 frames | 32 frames |
|---|---:|---:|---:|---:|
| rods | 13.8–21.2 | 5.79 / none yet | 15.15 / none yet | 29.03 / none yet |
| stack, base | 18.9–35.6 | **13.25** / 18.69 +41.0%¹ | **29.57** / 42.81 +44.8%¹ | **70.08** / 108.25 +54.5%¹ |
| stack, floor | 26.0–39.0 | **13.29** / 19.11 +43.8%¹ | **29.45** / 42.77 +45.2%¹ | **68.53** / 104.50 +52.5%¹ |
| hand and apple | 11.3–14.4 | 6.47 / none yet | 20.51 / none yet | 65.55 / none yet |
| cloth | 34.3–37.0 | 16.60 / **14.16** −14.7% | 31.44 / **22.55** −28.3% | 66.71 / **39.49** −40.8% |

*¹ Means over the five seeds in which the Transformer has an evaluated checkpoint by then. The MLP is lower in all five.*

- **The Transformer's one-time work takes longer**, by 9.9–11.7 s on average (8.5–13.8 s in single pairs).
- **Rods and hand:** the Transformer has nothing yet when the MLP's run ends.
- **Stacks and cloth:** the MLP is lower on the stacks, the Transformer on the cloth.

### Fixed training times

Training time alone, 8 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | 5.78 / **1.25**<br>−78.3% | 5.79 / **0.97**<br>−83.3% | 5.79 / **0.84**<br>−85.5% | 5.79 / **0.80**<br>−86.1% | 5.79 / **0.79**<br>−86.3% | 5.79 / **0.79**<br>−86.3% |
| stack, base | **13.68** / 17.79<br>+30.0% | 13.46 / 14.09<br>+4.7%, level 1:5 | 13.46 / **10.45**<br>−22.3% | 13.46 / **8.08**<br>−40.0% | 13.46 / **6.80**<br>−49.5% | 13.46 / **6.10**<br>−54.6% |
| stack, floor | **13.42** / 17.30<br>+28.9% | 13.49 / 13.66<br>+1.3%, level 2:4 | 13.49 / **10.09**<br>−25.2% | 13.49 / **7.88**<br>−41.6% | 13.49 / **6.63**<br>−50.8% | 13.49 / **6.09**<br>−54.8% |
| hand and apple | 6.47 / 5.59<br>−13.7% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% |
| cloth | 16.58 / **14.03**<br>−15.4% | 16.62 / **13.99**<br>−15.9% | 16.60 / **14.00**<br>−15.7% | 16.60 / **14.00**<br>−15.7% | 16.60 / **14.00**<br>−15.7% | 16.60 / **14.00**<br>−15.7% |

16 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | 15.13 / **2.99**<br>−80.2% | 15.15 / **2.37**<br>−84.4% | 15.15 / **2.08**<br>−86.3% | 15.15 / **1.99**<br>−86.9% | 15.15 / **1.96**<br>−87.0% | 15.15 / **1.96**<br>−87.0% |
| stack, base | **30.68** / 40.37<br>+31.6% | 30.05 / 32.07<br>+6.8%, mixed 1:5 | 30.05 / **23.42**<br>−22.0% | 30.05 / **18.30**<br>−39.1% | 30.05 / **15.70**<br>−47.7% | 30.05 / **14.39**<br>−52.1% |
| stack, floor | **29.92** / 38.86<br>+29.9% | 29.89 / 30.33<br>+1.5%, level 2:4 | 29.89 / **22.18**<br>−25.8% | 29.89 / **17.67**<br>−40.9% | 29.89 / **15.27**<br>−48.9% | 29.89 / **14.35**<br>−52.0% |
| hand and apple | 20.51 / 19.04<br>−7.1% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% |
| cloth | 32.00 / **22.46**<br>−29.8% | 31.48 / **22.32**<br>−29.1% | 31.44 / **22.31**<br>−29.0% | 31.44 / **22.31**<br>−29.0% | 31.44 / **22.31**<br>−29.0% | 31.44 / **22.31**<br>−29.0% |

32 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | 28.98 / **5.68**<br>−80.4% | 29.03 / **4.44**<br>−84.7% | 29.03 / **3.99**<br>−86.2% | 29.03 / **3.85**<br>−86.8% | 29.03 / **3.78**<br>−87.0% | 29.03 / **3.78**<br>−87.0% |
| stack, base | **72.30** / 103.15<br>+42.7% | **71.59** / 83.63<br>+16.8% | 71.59 / **61.32**<br>−14.3% | 71.59 / **48.03**<br>−32.9% | 71.59 / **41.91**<br>−41.5% | 71.59 / **39.06**<br>−45.4% |
| stack, floor | **70.71** / 98.28<br>+39.0% | **69.56** / 77.33<br>+11.2%, mixed 1:5 | 69.56 / **56.69**<br>−18.5% | 69.56 / **45.96**<br>−33.9% | 69.56 / **40.71**<br>−41.5% | 69.56 / **38.81**<br>−44.2% |
| hand and apple | 65.55 / **61.92**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% |
| cloth | 69.05 / **39.57**<br>−42.7% | 66.76 / **38.07**<br>−43.0% | 66.71 / **37.97**<br>−43.1% | 66.71 / **37.97**<br>−43.1% | 66.71 / **37.97**<br>−43.1% | 66.71 / **37.97**<br>−43.1% |

- **Rods, hand and cloth:** the Transformer is lower from 10 s on, the first time in the tables.
- **Stacks, first 10–20 s:** the MLP is ahead. At 8 frames the Transformer's error is 30.0% (base) and 28.9% (floor)
  higher at 10 s and level at 20 s. At 32 frames it is 42.7% and 39.0% higher at 10 s, 16.8% and 11.2% (mixed) at 20 s.
- **Stacks, from 40 s on:** the Transformer is lower at every horizon. The MLP has stopped improving by then: its last run
  ends after 24.9 s.

With each run's one-time work added, 8 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | none yet / none yet | 5.79 / none yet | 5.79 / **0.95**<br>−83.5% | 5.79 / **0.81**<br>−85.9% | 5.79 / **0.79**<br>−86.3% | 5.79 / **0.79**<br>−86.3% |
| stack, base | none yet in 4 of 6 / none yet | 13.95 / none yet in 4 of 6 | 13.46 / 14.68<br>+9.1%, mixed 1:5 | 13.46 / **8.92**<br>−33.7% | 13.46 / **6.98**<br>−48.1% | 13.46 / **6.14**<br>−54.4% |
| stack, floor | none yet / none yet | 14.32 / none yet | **13.49** / 15.31<br>+13.6% | 13.49 / **8.95**<br>−33.6% | 13.49 / **6.87**<br>−49.0% | 13.49 / **6.09**<br>−54.8% |
| hand and apple | none yet in 2 of 6 / none yet | 6.47 / none yet | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% | 6.47 / 5.57<br>−14.0% |
| cloth | none yet / none yet | 17.18 / none yet | 16.60 / **13.97**<br>−15.8% | 16.60 / **14.00**<br>−15.7% | 16.60 / **14.00**<br>−15.7% | 16.60 / **14.00**<br>−15.7% |

16 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | none yet / none yet | 15.16 / none yet | 15.15 / **2.34**<br>−84.5% | 15.15 / **2.01**<br>−86.7% | 15.15 / **1.96**<br>−87.0% | 15.15 / **1.96**<br>−87.0% |
| stack, base | none yet in 4 of 6 / none yet | 31.12 / none yet in 4 of 6 | 30.05 / 33.28<br>+10.8%, mixed 1:5 | 30.05 / **20.01**<br>−33.4% | 30.05 / **16.08**<br>−46.5% | 30.05 / **14.46**<br>−51.9% |
| stack, floor | none yet / none yet | 32.29 / none yet | **29.89** / 34.40<br>+15.1% | 29.89 / **19.68**<br>−34.1% | 29.89 / **15.77**<br>−47.2% | 29.89 / **14.35**<br>−52.0% |
| hand and apple | none yet in 2 of 6 / none yet | 20.51 / none yet | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% | 20.51 / 19.02<br>−7.2% |
| cloth | none yet / none yet | 34.07 / none yet | 31.44 / **22.33**<br>−29.0% | 31.44 / **22.31**<br>−29.0% | 31.44 / **22.31**<br>−29.0% | 31.44 / **22.31**<br>−29.0% |

32 frames:

| scene | 10 s | 20 s | 40 s | 80 s | 160 s | 320 s |
|---|---:|---:|---:|---:|---:|---:|
| rods | none yet / none yet | 29.05 / none yet | 29.03 / **4.44**<br>−84.7% | 29.03 / **3.87**<br>−86.7% | 29.03 / **3.78**<br>−87.0% | 29.03 / **3.78**<br>−87.0% |
| stack, base | none yet in 4 of 6 / none yet | 73.00 / none yet in 4 of 6 | **71.59** / 86.80<br>+21.2% | 71.59 / **52.57**<br>−26.6% | 71.59 / **42.77**<br>−40.3% | 71.59 / **39.25**<br>−45.2% |
| stack, floor | none yet / none yet | 74.82 / none yet | **69.56** / 86.42<br>+24.2% | 69.56 / **50.56**<br>−27.3% | 69.56 / **41.90**<br>−39.8% | 69.56 / **38.83**<br>−44.2% |
| hand and apple | none yet in 2 of 6 / none yet | 65.55 / none yet | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% | 65.55 / **61.94**<br>−5.5% |
| cloth | none yet / none yet | 76.45 / none yet | 66.71 / **38.87**<br>−41.7% | 66.71 / **37.97**<br>−43.1% | 66.71 / **37.97**<br>−43.1% | 66.71 / **37.97**<br>−43.1% |

With the one-time work added, the Transformer is lower on the stacks from 80 s on, and on the other arms from 40 s on.

### Time to the weaker network's best validation error

The error to reach is the weaker network's best 32-frame validation error. This is the MLP's in all 30 pairs. A network's
time is that of its first regular evaluation (every 250 steps) at or below this error. Ranges and means over the six
seeds:

| scene | error to reach (mm) | MLP (s) | Transformer (s) | first |
| --- | ---: | ---: | ---: | --- |
| rods | 25.77–28.41 | 0.4–10.4 (mean 4.1) | 2.9–3.0 (mean 3.0) | Transformer in 4 of 6 |
| stack, base | 58.04–63.08 | 4.0–19.7 (mean 14.2) | 30.4–30.6 (mean 30.5) | MLP in 6 of 6 |
| stack, floor | 58.47–66.38 | 5.6–19.0 (mean 12.9) | 20.1–30.7 (mean 25.4) | MLP in 6 of 6 |
| hand and apple | 63.71–65.06 | 0.4–4.0 (mean 1.3) | 2.2 (mean 2.2) | MLP in 5 of 6 |
| cloth | 65.49–67.00 | 14.3–17.8 (mean 16.8) | 2.8–3.0 (mean 2.8) | Transformer in 6 of 6 |

The same with each run's one-time work added:

| scene | MLP, one-time work added (s) | Transformer, one-time work added (s) | first |
| --- | ---: | ---: | --- |
| rods | 12.1–21.2 (mean 15.9) | 23.9–26.9 (mean 24.6) | MLP in 6 of 6 |
| stack, base | 13.6–30.4 (mean 25.1) | 50.4–57.6 (mean 52.2) | MLP in 6 of 6 |
| stack, floor | 20.5–33.6 (mean 26.0) | 43.0–57.6 (mean 50.1) | MLP in 6 of 6 |
| hand and apple | 9.6–14.4 (mean 10.8) | 22.4–24.9 (mean 23.1) | MLP in 6 of 6 |
| cloth | 30.0–34.7 (mean 33.1) | 29.2–32.0 (mean 30.8) | Transformer in 5 of 6 |

- **Rods, hand and cloth:** the Transformer is there at its first evaluation, after 250 steps, in every seed.
- **Stacks:** the Transformer needs 500 or 750 steps, the MLP 750–3,750. The MLP is there first, because its steps are
  shorter.

### Each run at its own stop

Steps and times are ranges with their means. The ms per step are the six runs' training time divided by their steps, and the
factor beside a Transformer step is its length in MLP steps. Errors are means ± sample standard deviations over the six
seeds, in mm.

| scene | network | steps | training time (s) | one-time work (s) |
| --- | --- | ---: | ---: | ---: |
| rods | MLP | 1,250–6,000 (mean 2,875) | 2.1–10.4 (mean 5.0) | 10.9–12.9 (mean 11.8) |
| rods | Transformer | 2,250–10,250 (mean 4,208) | 26.4–120.8 (mean 49.6) | 21.0–23.8 (mean 21.7) |
| stack, base | MLP | 1,750–4,750 (mean 3,542) | 9.3–24.9 (mean 18.6) | 9.6–14.6 (mean 10.8) |
| stack, base | Transformer | 7,250–8,500 (mean 7,792) | 298.6–354.2 (mean 324.2) | 19.9–27.2 (mean 21.6) |
| stack, floor | MLP | 2,000–4,500 (mean 3,375) | 11.1–24.4 (mean 18.3) | 11.9–14.9 (mean 13.1) |
| stack, floor | Transformer | 5,750–8,000 (mean 6,833) | 235.3–326.6 (mean 281.0) | 22.5–28.7 (mean 24.7) |
| hand and apple | MLP | 1,250–2,250 (mean 1,417) | 2.2–4.0 (mean 2.5) | 9.1–10.4 (mean 9.5) |
| hand and apple | Transformer | 1,250–1,750 (mean 1,333) | 10.8–15.3 (mean 11.6) | 20.2–22.6 (mean 20.9) |
| cloth | MLP | 3,750–4,250 (mean 4,083) | 17.7–20.1 (mean 19.4) | 15.7–17.2 (mean 16.3) |
| cloth | Transformer | 2,000–2,750 (mean 2,458) | 22.3–31.6 (mean 27.7) | 26.4–29.2 (mean 28.0) |

The time a step takes, and the error at the run's own stop:

| scene | network | ms per step | 8 frames | 16 frames | 32 frames |
| --- | --- | ---: | ---: | ---: | ---: |
| rods | MLP | 1.76 | 5.79 ± 0.26 | 15.15 ± 0.56 | 29.03 ± 1.05 |
| rods | Transformer | 11.78 (6.7×) | **0.79 ± 0.26** | **1.96 ± 0.68** | **3.78 ± 1.25** |
| stack, base | MLP | 5.25 | 13.46 ± 0.58 | 30.05 ± 1.33 | 71.59 ± 3.98 |
| stack, base | Transformer | 41.61 (7.9×) | **6.10 ± 0.12** | **14.38 ± 0.21** | **39.04 ± 0.55** |
| stack, floor | MLP | 5.43 | 13.49 ± 0.53 | 29.89 ± 1.29 | 69.56 ± 2.88 |
| stack, floor | Transformer | 41.12 (7.6×) | **6.08 ± 0.12** | **14.32 ± 0.27** | **38.73 ± 0.59** |
| hand and apple | MLP | 1.77 | 6.47 ± 1.06 | 20.51 ± 1.25 | 65.55 ± 0.81 |
| hand and apple | Transformer | 8.72 (4.9×) | 5.57 ± 0.14 | 19.02 ± 0.34 | **61.94 ± 1.12** |
| cloth | MLP | 4.74 | 16.60 ± 0.10 | 31.44 ± 0.39 | 66.71 ± 1.16 |
| cloth | Transformer | 11.25 (2.4×) | **14.00 ± 0.13** | **22.31 ± 0.34** | **37.97 ± 0.59** |

At its own stop the Transformer is lower in all six pairs on every arm and at every horizon. At 32 frames its mean is 87.0%
(rods), 45.5% (stack, base), 44.3% (stack, floor), 5.5% (hand) and 43.1% (cloth) lower.

## Why the training step got faster, for both networks

A training step rolls the model out over 8 or 16 frames, forward and back. Python launches 1,200–2,800 small GPU kernels
for it with the MLP and 4,600–9,700 with the Transformer. At any moment the GPU either computes or waits for the next
launch. Most of the MLP's step was waiting.

On the stacks, nine tenths of the Transformer's step was computing.

| scene | plain 32-bit step (ms) | of it waiting | with the five options (ms) | shorter by |
|---|---:|---:|---:|---:|
| rods | 29.5 / 68.6 | 84% / 28% | 1.73 / 11.79 | 17× / 5.8× |
| stack, base | 37.1 / 215.1 | 66% / 9% | 5.24 / 39.92 | 7.1× / 5.4× |
| stack, floor | 42.1 / 217.5 | 67% / 10% | 5.41 / 40.08 | 7.8× / 5.4× |
| hand and apple | 21.7 / 65.8 | 77% / 51% | 1.73 / 8.71 | 12.5× / 7.6× |
| cloth | 38.9 / 83.5 | 70% / 46% | 4.71 / 11.04 | 8.3× / 7.6× |

*MLP / Transformer, 1× A100-SXM4-40GB. Plain step: one profiled run. With the options: median of three full-length runs.*

Both networks train with the same five options. Each takes something different out of the step, so the gains add up:

| option | what it takes out of the step | why this is faster | what it does to the numbers |
|---|---|---|---|
| `--no-sync` | the places where Python waits for a result from the GPU: 49 per step at a window of 8 frames, 97 at 16, 1 on the cloth | little by itself; `--compile` needs its fixed shapes, `--cuda-graph` its freedom from waits | nothing, the same bits |
| `--fused-adamw` | AdamW's many passes over the parameters: 46 kernels (MLP) or 102–108 (Transformer) become 2 or 3 | [one pass](https://docs.pytorch.org/docs/2.11/generated/torch.optim.AdamW.html) updates all moments and weights: 0.06–0.14 ms instead of 0.29–0.55 ms | equal up to float rounding |
| `--amp bf16` | matrix products and attention in 32 bits | bf16 products run on the A100's tensor cores, with a peak of [312 instead of 19.5 TFLOPS](https://www.nvidia.com/en-us/data-center/a100/) | weights, states, integration and loss stay in 32 bits; the loss of one step changes by 2e-5 to 3e-4 (relative), its gradient by 0.3–3.7% |
| `--compile` | chains of small kernels, each reading its inputs from memory and writing its result back | a chain becomes [one kernel with one pass over the memory](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/torch.compiler_faq.html), with half the launches | loss within 2e-7, gradient within 1.3e-6 (relative) |
| `--cuda-graph` | Python and the driver between the kernels | the whole step is [recorded once and replayed with one launch](https://docs.pytorch.org/docs/2.11/notes/cuda.html) | equal up to float rounding |

What each is worth on the base stack, in ms per training step:

| options | MLP | Transformer |
|---|---:|---:|
| none | 36.5 | 215 |
| `--no-sync` | 35.1 | 201 |
| `--no-sync --amp bf16` | not run | 144 |
| `--no-sync --compile` | 29.3 | 133 |
| `--no-sync --cuda-graph` | 10.7 | 188 |
| all five | 5.2 | 39.8 |

*One run of 500 steps per cell, seed 7, 1× A100-SXM4-40GB.*

- **Where the gain is largest:** for the MLP, which waits, it is the recorded step. For the Transformer, which computes, it
  is the compiled kernels and bf16.
- **Why the ratio rose although both got faster:** the MLP's step had more waiting to lose, so on this GPU one Transformer
  step now takes 2.3–7.6 MLP steps instead of 2.1–5.8, close to the ratio of the two networks' own work.
- **Errors after the same 1,000 steps:** on the rods, the base stack and the cloth, every change of a test error lies inside
  the range of the three seeds. A second check with six seeds shows that bf16 costs the Transformer 0.5% (0.03 mm) on the rods
  at 32 frames, in all six; its error there is 82% below the MLP's.
- **Errors at full length:** with 3 to 12 seeds per scene and network, no effect of the options was shown on any scene.
  Small effects are not excluded: the standard error of a change is up to 3.2%, and 7.0–8.4% for the Transformer on the rods.

## Earlier runs with the plain 32-bit step

These runs use seeds 7–9 and the training step without the five options, in plain 32-bit floats, on 1× A100-SXM4-40GB.
Scenes, data, networks, batch, window, learning rate, schedule and stopping rule are the same as above. No number on this
page averages over both sets of runs.

A repeat of these runs with the test error logged at every evaluation (seeds 7–9, 1× A100 40GB PCIe) was read in the same
two ways: at equal steps the Transformer is lower in every pair. At equal training time (32 frames) it is lower in three of
three pairs on the rods and the cloth, two of three on the hand, and one of three on each stack. The runs above replace
them.

**Across all five benchmark arms and all 15 seed pairs in both training budgets, the token-level Transformer reduces
8-, 16-, and 32-frame open-loop position RMSE below the flattened MLP while using 1.4–4.3× fewer parameters.**

### Converged 12,000-step budget

Every run stopped by itself on the validation plateau criterion (`patience=4`, `min_gain=0.01` every 250 steps;
cosine schedule `T_max=12,000`). Parameter counts are unmatched (neither backbone was tuned; the MLP carries 1.4–4.3×
more parameters). Compare architectures only within the same training budget.

| benchmark arm | params (MLP → Transformer) | 8f RMSE (MLP → Transformer, mm) | 16f RMSE (MLP → Transformer, mm) |
| --- | --- | ---: | ---: |
| `kirchhoff_rod_bending` (6 rods, 48 nodes) | 0.85M → 0.62M | 5.60 → 0.74 | 14.70 → 1.88 |
| `abd_fem_cube_stack` base (128 cubes) | 6.04M → 1.41M | 13.13 → 6.22 | 28.92 → 14.60 |
| `abd_fem_cube_stack` floor† (128 cubes) | 6.10M → 1.41M | 13.32 → 6.18 | 29.58 → 14.46 |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 1.27M → 0.63M | 16.62 → 14.03 | 31.40 → 22.43 |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 1.12M → 0.63M | 6.41 → 5.59 | 20.35 → 19.15 |

Over 32 frames:

| benchmark arm | 32f RMSE (MLP → Transformer, mm) | 32f change |
| --- | ---: | ---: |
| `kirchhoff_rod_bending` (6 rods, 48 nodes) | 28.58 → 3.72 | −87.0% |
| `abd_fem_cube_stack` base (128 cubes) | 68.42 → 39.53 | −42.2% |
| `abd_fem_cube_stack` floor† (128 cubes) | 69.30 → 38.82 | −44.0% |
| `bunny_cloth`§ (cloth on bunny, 32 patches) | 66.37 → 38.70 | −41.7% |
| `robot_hand_grasp_apple`‡ (17 links + apple) | 65.25 → 62.66 | −4.0% |

Full per-backbone metrics, parameter counts, and stopping steps:

| benchmark arm (episodes × frames, window) | backbone | params | stop steps (s7 / s8 / s9) |
| --- | --- | ---: | --- |
| `kirchhoff_rod_bending` (60 × 150, W=8) | MLP | 848,528 | 2,250 / 4,250 / 3,250 |
| `kirchhoff_rod_bending` (60 × 150, W=8) | Transformer | 621,763 | 5,000 / 2,500 / 6,500 |
| `abd_fem_cube_stack` base (60 × 100, W=16) | MLP | 6,037,376 | 3,500 / 3,750 / 3,000 |
| `abd_fem_cube_stack` base (60 × 100, W=16) | Transformer | 1,407,003 | 8,000 / 7,750 / 5,500 |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | MLP | 6,102,912 | 3,750 / 2,250 / 3,000 |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | Transformer | 1,407,195 | 7,000 / 6,500 / 6,750 |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | MLP | 1,118,936 | 1,250 / 1,250 / 1,250 |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | Transformer | 630,604 | 1,250 / 1,250 / 1,500 |
| `bunny_cloth`§ (40 × 200, W=8) | MLP | 1,269,632 | 4,000 / 3,750 / 4,250 |
| `bunny_cloth`§ (40 × 200, W=8) | Transformer | 630,860 | 2,750 / 1,750 / 2,250 |

The errors:

| benchmark arm (episodes × frames, window) | backbone | 8f RMSE (mm) | 16f RMSE (mm) | 32f RMSE (mm) | 32f p95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| `kirchhoff_rod_bending` (60 × 150, W=8) | MLP | 5.60 ± 0.03 | 14.70 ± 0.10 | 28.58 ± 0.55 | 54.23 |
| `kirchhoff_rod_bending` (60 × 150, W=8) | Transformer | **0.74 ± 0.20** | **1.88 ± 0.45** | **3.72 ± 0.73** | 6.42 |
| `abd_fem_cube_stack` base (60 × 100, W=16) | MLP | 13.13 ± 0.30 | 28.92 ± 0.46 | 68.42 ± 1.51 | 102.11 |
| `abd_fem_cube_stack` base (60 × 100, W=16) | Transformer | **6.22 ± 0.19** | **14.60 ± 0.29** | **39.53 ± 0.62** | 59.51 |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | MLP | 13.32 ± 0.44 | 29.58 ± 0.80 | 69.30 ± 1.05 | 105.81 |
| `abd_fem_cube_stack` floor† (60 × 100, W=16) | Transformer | **6.18 ± 0.17** | **14.46 ± 0.32** | **38.82 ± 0.94** | 58.12 |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | MLP | 6.41 ± 0.77 | 20.35 ± 0.79 | 65.25 ± 0.20 | 47.17 |
| `robot_hand_grasp_apple`‡ (50 × 499, W=8) | Transformer | 5.59 ± 0.09 | **19.15 ± 0.24** | **62.66 ± 0.66** | 44.89 |
| `bunny_cloth`§ (40 × 200, W=8) | MLP | 16.62 ± 0.08 | 31.40 ± 0.34 | 66.37 ± 0.79 | 118.24 |
| `bunny_cloth`§ (40 × 200, W=8) | Transformer | **14.03 ± 0.09** | **22.43 ± 0.22** | **38.70 ± 1.01** | 77.34 |

*Mean ± sample standard deviation across seeds 7, 8, 9 on 1× A100-SXM4-40GB. Per-seed 8f / 32f test RMSE (mm):*

- `kirchhoff_rod_bending`: MLP `5.58, 5.58, 5.63` / `29.07, 27.98, 28.68`; Transformer `0.64, 0.98, 0.62` / `3.13, 4.54, 3.48`.
- `abd_fem_cube_stack` base: MLP `13.33, 12.78, 13.28` / `68.00, 67.17, 70.09`; Transformer `6.12, 6.09, 6.43` / `39.87, 38.82, 39.92`.
- `abd_fem_cube_stack` floor: MLP `12.82, 13.64, 13.51` / `68.61, 70.51, 68.77`; Transformer `6.10, 6.38, 6.08` / `37.85, 39.72, 38.88`.
- `robot_hand_grasp_apple`: MLP `5.97, 7.30, 5.95` / `65.45, 65.23, 65.06`; Transformer `5.57, 5.52, 5.70` / `62.43, 62.14, 63.41`.
- `bunny_cloth`: MLP `16.56, 16.59, 16.72` / `66.38, 65.57, 67.16` (edge strain p99 `0.823, 0.861, 0.867`); Transformer
  `14.07, 14.08, 13.93` / `37.99, 39.85, 38.26` (edge strain p99 `0.484, 0.486, 0.503`).

*† `abd_fem_cube_stack` base and floor-clearance arms were generated in separate CUDA `libuipc` sessions; CUDA parallel
reductions are not bitwise identical across sessions (median 19.1 mm test-trajectory difference between the two
datasets).*

*The MLP and the Transformer share identical data within each arm, so cross-arm absolute differences are not compared
directly.*

*‡ On `robot_hand_grasp_apple`, the 17 driven hand links are teacher-forced from the recorded trajectory during open-loop
rollout; only the free apple's 12-DoF affine state is stepped autoregressively.*

*§ On `bunny_cloth`, vertices are encoded into `K=32` geodesic patches with `m=6` local modes (`shell_patches.py`),
giving a test-set encoding floor of 10.42 mm before dynamics prediction.*

### Short-budget comparison (4,000 max steps)

An earlier 30-run sweep with `max_steps=4,000` (`T_max=4,000`) shows the same ordering on every arm; in that shorter
budget all 15 MLP runs stopped early on the plateau rule while 10 of 15 Transformer runs hit the 4,000-step ceiling
while still improving, motivating the converged 12,000-step sweep above.

| benchmark arm | MLP 8f / 16f / 32f (mm) | Transformer 8f / 16f / 32f (mm) |
|---|---|---|
| `kirchhoff_rod_bending` | 5.63 / 14.63 / 28.00 | 0.64 / 1.57 / 2.95 |
| `abd_fem_cube_stack` base | 13.00 / 28.69 / 66.72 | 7.24 / 16.54 / 43.54 |
| `abd_fem_cube_stack` floor† | 13.15 / 29.23 / 68.22 | 7.05 / 15.96 / 42.13 |
| `robot_hand_grasp_apple`‡ | 6.30 / 20.16 / 64.89 | 5.47 / 18.37 / 59.37 |
| `bunny_cloth`§ | 16.74 / 32.23 / 69.29 | 13.99 / 22.32 / 38.03 |

*Mean across seeds 7, 8, 9 on 1× A100-SXM4-40GB. Cosine schedule `T_max` differs between the 4,000-step and 12,000-step
sweeps, so compare backbones only within a single table.*

### Throughput (not engineered)

The table compares single-world `libuipc` stepping against 512-world batched forward stepping of the PyTorch world
models of the earlier runs on the same 1× A100-SXM4-40GB. Neither path is engineered for peak throughput (no
`torch.compile`, no fused Triton kernels, no bf16 inference copy, and `libuipc` steps one world per process).

The five options of the new runs shorten the training step only and are not used here.

| benchmark arm | `libuipc` 1-world (w/s; ms/f) | MLP 512-world (w/s) | Transformer 512-world (w/s) |
|---|---:|---:|---:|
| `kirchhoff_rod_bending` | 383.3 (2.61 ms/f) | 1,628,717 | 90,690 |
| `abd_fem_cube_stack` base | 116.8 (8.56 ms/f) | 699,054 | 19,498 |
| `abd_fem_cube_stack` floor | 116.3 (8.60 ms/f) | 578,509 | 19,835 |
| `robot_hand_grasp_apple` | 107.9 (9.27 ms/f) | 1,603,523 | 187,231 |
| `bunny_cloth` | 159.4 (6.27 ms/f) | — | — |

*Mean throughput across seeds 7–9 from the converged 12,000-step runs (`bunny_cloth` timed `libuipc` data collection
only; batched Patch-NDM rollout throughput was not logged in that script).*

<a name="why-rigidformer-helps-here"></a>

## Why the Transformer helps here

- **Permutation-structured multi-body coupling:** on `kirchhoff_rod_bending` (48 rod vertices, 36 dynamic) and
  `abd_fem_cube_stack` (128 cubes in 8 alternating rigid/soft layers), each token carries the same local state schema
  and interacts through shared attention weights rather than memorizing fixed index-to-index couplings across a wide
  flattened input vector (`128 × 27 = 3,456` state coordinates for the cube stack).
- **Local patch dynamics on thin cloth:** on `bunny_cloth`, compressing the 400-vertex mesh into 32 geodesic patches
  (`shell_patches.py`) gives a 32-frame vertex RMSE of 37.97 mm for the Transformer and 66.71 mm for the flat MLP.
  The 99th percentile of edge strain is 0.50 and 0.83, respectively (seeds 10–15, each run at its own stop).
- **Small gain when only one free body moves:** on `robot_hand_grasp_apple`, 17 of 18 bodies are teacher-forced hand
  links and only one rigid apple is integrated, so the open-loop gap narrows to −14.0% at 8 frames and −5.5% at 32
  frames (seeds 10–15, each run at its own stop).

## Installation and Quickstart

Install this repository (`pip install -e .` in a clone) and `pyuipc` (`0.0.30`) in a CUDA Python environment (see
[`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc)) and clone
[`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) at commit `6f53ba00b4` for the scene
assets (`UIPC_SAMPLES_DIR`). No upstream meshes are redistributed in this repository.

**1. Generate randomized offline trajectories on one GPU:**

```bash
export CUDA_VISIBLE_DEVICES=0  # exactly one GPU; the scripts stop otherwise
export UIPC_SAMPLES_DIR=/path/to/libuipc-samples
python benchmarks/libuipc/step1_data.py \
    --scene kirchhoff_rod_bending \
    --episodes 60 \
    --out-dir logs/libuipc/data/kirchhoff_rod_bending
```

**2. Train an MLP and a Transformer with the same training step:**

```bash
train_flags=(--steps 12000 --batch 128 --window 8 --seed 10
    --no-sync --fused-adamw --amp bf16 --compile --cuda-graph
    --log-test-every-eval --eval-at-seconds 10 20 40 80 160 320)

python benchmarks/libuipc/step1_train.py \
    --data-dir logs/libuipc/data/kirchhoff_rod_bending \
    --out-dir logs/libuipc/equal_time/kirchhoff_rod_bending/mlp_s10 \
    --net mlp --size 512 "${train_flags[@]}"

# The Transformer is also evaluated at the time at which its MLP stopped:
python benchmarks/libuipc/step1_train.py \
    --data-dir logs/libuipc/data/kirchhoff_rod_bending \
    --out-dir logs/libuipc/equal_time/kirchhoff_rod_bending/rf_s10 \
    --net rigidformer --size 128 --layers 3 --heads 4 "${train_flags[@]}" \
    --eval-at-pair logs/libuipc/equal_time/kirchhoff_rod_bending/mlp_s10/summary.json
```

- **The five options** of the training step (second line of `train_flags`) are off by default. Without them the step is the
  plain 32-bit one of the earlier runs.
- **The evaluations** at fixed times (third line) are made on both clocks, with and without the one-time work.
- **One-time work from an empty cache:** set `TORCHINDUCTOR_CACHE_DIR` to a new folder for each run, leave
  `TRITON_CACHE_DIR` unset, and add `--empty-compile-cache`.

The MLP has `--size 512` on every scene. The other flags change with the scene. `bunny_cloth` has its own script,
`step1_bunny_train.py`, in which `--max-steps 12000` takes the place of `--steps 12000`.

| scene | both networks | Transformer |
|---|---|---|
| `kirchhoff_rod_bending` | `--batch 128 --window 8` | `--size 128 --layers 3 --heads 4` |
| `abd_fem_cube_stack`, base | `--batch 64 --window 16` | `--size 192 --layers 3 --heads 6` |
| `abd_fem_cube_stack`, floor | `--batch 64 --window 16 --floor-y -1.0 --floor-delta 0.10 --floor-mode exp_min_y` | `--size 192 --layers 3 --heads 6` |
| `robot_hand_grasp_apple` | `--batch 128 --window 8` | `--size 128 --layers 3 --heads 4 --use-token-id` |
| `bunny_cloth` | `--batch 64 --window 8 --k-patches 32 --n-modes 6` | `--size 128 --layers 3 --heads 4` |

**3. Read a scene's runs at equal steps and at equal training time:**

```bash
python benchmarks/libuipc/step1_equal_budget_read.py \
    --runs logs/libuipc/equal_time/kirchhoff_rod_bending \
    --out-json logs/libuipc/kirchhoff_rod_bending.json
```

The folder holds one run per network and seed, named `mlp_s<seed>` and `rf_s<seed>`. The words "lower", "level" and "mixed"
need six seeds.

**4. Render `.npz` rollouts headlessly with Open3D Filament:**

```bash
python tools/render_libuipc_rollout.py \
    --npz logs/libuipc/kirchhoff_rod_bending_traj.npz \
    --out logs/kirchhoff_rod_bending.webp
```

For asset-backed scenes (`abd_fem_cube_stack`, `robot_hand_grasp_apple`, `bunny_cloth`), pass
`--samples-dir "$UIPC_SAMPLES_DIR"`.

## Provenance

- `pyuipc==0.0.30` ([`spiriMirror/libuipc`](https://github.com/spiriMirror/libuipc), Apache-2.0)
- [`spiriMirror/libuipc-samples`](https://github.com/spiriMirror/libuipc-samples) @
  `6f53ba00b4ffbacc3ce1857be5a6df664bbf9f7d` (Apache-2.0)
- Runs with the five options (seeds 10–15): Python `3.12.14`, PyTorch `2.11.0+cu126`, NumPy `2.5.1`, NVIDIA driver
  `620.70.10`, 1× A100-PCIE-40GB per run
- Earlier runs (seeds 7–9): PyTorch `2.11.0+cu126`, Triton `3.6.0`, NumPy `2.5.1`, NVIDIA driver `580.196.07`, 1×
  A100-SXM4-40GB

## References

- **libuipc:** K. Huang et al. *libuipc: Unified Incremental Potential Contact Library.*
  [code](https://github.com/spiriMirror/libuipc) · [samples](https://github.com/spiriMirror/libuipc-samples)
- **StiffGIPC:** K. Huang, X. Lu, H. Lin, T. Komura, M. Li. *StiffGIPC: Advancing GPU IPC for Stiff Affine-Deformable
  Simulation.* ACM Transactions on Graphics 44(4), 2025. [DOI](https://doi.org/10.1145/3735126) ·
  [arXiv:2411.06224](https://arxiv.org/abs/2411.06224)
- **GIPC:** K. Huang, F. M. Chitalu, H. Lin, T. Komura. *GIPC: Fast and Stable Gauss-Newton Optimization of IPC Barrier
  Energy.* ACM Transactions on Graphics 43(2), 2024. [DOI](https://doi.org/10.1145/3643028)
- **IPC:** M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman. *Incremental
  Potential Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics.* ACM Transactions on Graphics 39(4),
    2020. [DOI](https://doi.org/10.1145/3386569.3392425)
- **RigidFormer:** Z. Dou, M. Guo, H. Wu, D. Roble, T. Stuyck, W. Matusik. *RigidFormer: Learning Rigid Dynamics using
  Transformers.* NeurIPS 2026. [arXiv:2605.09196](https://arxiv.org/abs/2605.09196)
